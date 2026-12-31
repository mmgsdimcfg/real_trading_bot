# -*- coding: utf-8 -*-
"""r044: learned split exits of the Edge AI paper trades (r022). Pure functions, no orders, no r001 import.

A position gets its rule when it is bought: the multiples come from the policy file (g078 picks one of a few policies from the last
60 trading days, every evening), and are scaled by the symbol's own movement at that moment (unit = average 1-minute range of the
last 30 minutes x sqrt(30), 0.6 ~ 3 %). A fast symbol gets wide levels, a quiet one narrow levels.
  loss    -sl1 : sell half, keep the rest while it recovers / -sl2 (at most 5 %) : sell the rest
  profit  +tp1 : sell 40 %, from then on the rest is sold before it turns into a loss / +tp2 : 30 % more
  rise    from +arm : the rest is sold when it falls `give` % from the highest price
  time    after `hold` minutes: sell the rest
The study behind it (g076 / g077, 119 days): no policy had a positive result after costs on days it had not seen; this one only
lost the least. It is for paper trading.

Update log (append only):
- [2026-12-31] type=feat owner=claude
    summary: new (user 2026-12-31 edge-paper-dual-policy-20261231)
    impact: none (paper trading only, r001 EDGE_PAPER_SPLIT_EXIT)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from r008_strategy_v2 import krx_tick_size

POLICY_FILE = "split_policy.json"
MULTIPLES = ("sl1", "sl2", "tp1", "tp2", "arm", "give")
SL1_FRAC, TP1_FRAC, TP2_FRAC = 0.5, 0.4, 0.3
SL2_CAP_PCT = 5.0
UNIT_MIN, UNIT_MAX, UNIT_BARS = 0.6, 3.0, 30
COST_BUY, COST_SELL = 0.00015, 0.00215
DEFAULT_POLICY = {"name": "vol_sl1.2/2.4_tp1.2/2.5_60", "sl1": 1.2, "sl2": 2.4, "tp1": 1.2, "tp2": 2.5, "arm": 1.2, "give": 0.6, "hold": 60.0}


def valid_policy(p) -> dict | None:
    try:
        out = {k: float(p[k]) for k in (*MULTIPLES, "hold")}
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and v > 0 for v in out.values()) or not (out["sl1"] < out["sl2"] and out["tp1"] < out["tp2"]):
        return None
    if out["sl2"] > 10 or out["tp2"] > 20 or out["arm"] > 20 or out["give"] >= 10 or out["hold"] > 400:
        return None
    return {"name": str(p.get("name") or ""), **out}


def load_policy(path: Path) -> tuple[dict, str]:
    """(policy, where it came from: "learned" / why the default is used)"""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return dict(DEFAULT_POLICY), "no_file"
    except (OSError, ValueError) as exc:
        return dict(DEFAULT_POLICY), f"unreadable: {type(exc).__name__}"
    p = valid_policy((doc or {}).get("policy") if isinstance(doc, dict) else None)
    return (p, "learned") if p else (dict(DEFAULT_POLICY), "invalid")


def unit_pct(store: pd.DataFrame | None, now) -> float:
    """the symbol's movement unit from its completed bars (1-minute or tick bars, regrouped by minute; a minute without a bar moved
    nothing, as in g076). Too little data = 0.3 % a minute, the study's own fallback."""
    fallback = float(np.clip(0.3 * math.sqrt(UNIT_BARS), UNIT_MIN, UNIT_MAX))
    if store is None or len(store) < 3:
        return fallback
    end = pd.Timestamp(now).floor("min")
    s = store[store.index > end - pd.Timedelta(UNIT_BARS + 1, "min")]
    if len(s) < 3:
        return fallback
    g = s.groupby(s.index.floor("min"))
    h, l, c = g["high"].max().astype(float), g["low"].min().astype(float), g["close"].last().astype(float)
    pc = c.shift(1).fillna(c.iloc[0])
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs())) / c * 100.0
    minutes = min(UNIT_BARS, max(1, int((end - tr.index[0]).total_seconds() // 60) + 1))
    v = float(tr.iloc[-UNIT_BARS:].sum()) / max(minutes, len(tr.iloc[-UNIT_BARS:]))
    return float(np.clip(v * math.sqrt(UNIT_BARS), UNIT_MIN, UNIT_MAX)) if math.isfinite(v) and v > 0 else fallback


def make_rule(policy: dict, unit: float, source: str = "") -> dict:
    """the levels (%) of one position"""
    r = {k: round(policy[k] * unit, 3) for k in MULTIPLES}
    r["sl2"] = min(r["sl2"], SL2_CAP_PCT)
    r["sl1"] = min(r["sl1"], r["sl2"])
    return {"policy": policy.get("name") or "", "source": source, "unit": round(unit, 3), **r, "hold": policy["hold"]}


def even_price(entry: float) -> float:
    """the sell price that pays both commissions and the tax"""
    return entry * (1 + COST_BUY) / (1 - COST_SELL)


def part_qty(qty: int, rem: int, frac: float, at_least_one: bool) -> int:
    """at_least_one: a stop. A take profit sells at least one of two or more shares left; a single share waits for the trailing."""
    q = int(qty * frac + 0.5) if at_least_one else int(qty * frac + 1e-9)
    return min(rem, max(q, 1 if at_least_one or rem > 1 else 0))


def profit_price(rule: dict, state: dict, entry: float, price: float, qty: int, rem: int) -> float:
    """What a take profit brings: resting sells at their levels (a tick or less above, never over the price seen); both levels in
    one price = the average of the two parts."""
    def level(pct: float) -> float:
        p = entry * (1 + pct / 100.0)
        t = krx_tick_size(p)
        return min(price, math.ceil(p / t - 1e-9) * t)
    first = 0 if state.get("t1") else part_qty(qty, rem, TP1_FRAC, False)
    both = not state.get("t1") and (price / entry - 1.0) * 100.0 >= rule["tp2"]
    second = part_qty(qty, rem - first, TP2_FRAC, False) if (state.get("t1") or both) else 0
    if first + second <= 0:
        return price
    return round((first * level(rule["tp1"]) + second * level(rule["tp2"])) / (first + second), 4)


def next_stop(rule: dict, state: dict, entry: float, tick: float, stop_on: bool = True, last_stop_pct: float = 0.0,
              stop_cap_pct: float = 0.0) -> float:
    """The highest price at which decide() would sell next on the way down (for the status file); 0 = none."""
    cap = stop_cap_pct if stop_cap_pct > 0 else 1e9
    if stop_on:
        out = entry * (1 - min(rule["sl2"] if state.get("s1") else rule["sl1"], cap) / 100.0)
    else:
        out = entry * (1 - last_stop_pct / 100.0) if last_stop_pct > 0 else 0.0
    peak = max(float(state.get("peak") or entry), entry)
    if (peak / entry - 1.0) * 100.0 >= rule["arm"]:
        out = max(out, peak * (1.0 - rule["give"] / 100.0))
    if state.get("t1"):
        out = max(out, even_price(entry) + tick)
    return out


def open_risk_krw(rule: dict, state: dict, entry: float, rem: int) -> float:
    """What an open position still loses at its full stop (0 once the first profit was taken: the rest is sold at break-even)"""
    return 0.0 if state.get("t1") else entry * rem * rule["sl2"] / 100.0


def order_krw(order: float, sl2: float, day_loss: float, used: float = 0.0) -> float:
    """The amount of one buy: `order`, less when its full stop would lose more than half of the book's daily loss limit, or more
    than what is left of the limit after `used` (today's realized loss + what the open positions still risk). Under a tenth of the
    limit left = 0. So the day stays near the limit even when every position is stopped (a price gap can still go past it)."""
    if not (order > 0 and day_loss > 0 and sl2 > 0):
        return order
    room = min(day_loss / 2.0, day_loss - max(0.0, used))
    return min(order, room / (sl2 / 100.0)) if room >= day_loss / 10.0 else 0.0


def decide(rule: dict, state: dict, entry: float, price: float, tick: float, held_min: float, qty: int, rem: int,
           stop_on: bool = True, last_stop_pct: float = 0.0, stop_cap_pct: float = 0.0) -> tuple[str, int, str, dict]:
    """One observed price -> (kind, shares to sell now, reason, state after that sale). kind "" = keep.
    state: s1 / t1 / t2 (steps done), peak. The caller stores the returned state only once the sale is recorded."""
    st = {"s1": bool(state.get("s1")), "t1": bool(state.get("t1")), "t2": bool(state.get("t2")),
          "peak": max(float(state.get("peak") or entry), entry)}
    pnl = (price / entry - 1.0) * 100.0
    if stop_on:
        cap = stop_cap_pct if stop_cap_pct > 0 else 1e9
        sl1, sl2 = min(rule["sl1"], cap), min(rule["sl2"], cap)
        if pnl <= -sl2:
            return "sl", rem, "split_sl2", st
    elif last_stop_pct > 0 and pnl <= -last_stop_pct:
        return "sl", rem, "last_stop", st
    # the levels in force before this price: its own high counts from the next price on
    if (st["peak"] / entry - 1.0) * 100.0 >= rule["arm"] and price <= st["peak"] * (1.0 - rule["give"] / 100.0):
        return "trail", rem, "split_trail", st
    # whatever sells everything goes before the half stop
    if st["t1"] and price <= even_price(entry) + tick:
        return "trail", rem, "split_even", st
    if held_min >= rule["hold"]:
        return "time", rem, "split_time", st
    if stop_on and not st["s1"] and pnl <= -sl1:
        st["s1"] = True
        return "sl", part_qty(qty, rem, SL1_FRAC, True), "split_sl1", st
    st["peak"] = max(st["peak"], price)
    sell, why = 0, ""
    if not st["t1"] and pnl >= rule["tp1"]:
        st["t1"], why = True, "split_tp1"
        sell += part_qty(qty, rem, TP1_FRAC, False)
    if st["t1"] and not st["t2"] and pnl >= rule["tp2"]:
        st["t2"], why = True, "split_tp2"
        sell += part_qty(qty, rem - sell, TP2_FRAC, False)
    if why:
        return "tp", sell, why, st
    return "", 0, "", st
