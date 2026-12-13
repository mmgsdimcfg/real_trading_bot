"""One-minute armed trailing exit. The evaluator has no broker or GUI dependency."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from math import isfinite
from pathlib import Path


DEFAULTS = {
    "enabled": False, "rsi": 70.0, "bollinger": True, "profit": 1.5,
    "mode": "standard", "atr": 1.5, "timing": "confirmed", "seconds": 3,
    "drawdown": 1.2, "cost": 0.25, "rsi_signal": 6,
    "logic": "and", "conditions": ["trend", "momentum"],
}
CONDITIONS = frozenset(("ma5", "tenkan", "macd", "rsi", "bollinger", "trend", "momentum", "atr", "sar"))
RANGES = {"rsi": (1, 100), "profit": (0.01, 50), "atr": (0.1, 20),
          "seconds": (1, 300), "drawdown": (0.01, 30), "cost": (0, 10)}
CHOICES = {"mode": ("standard", "atr", "sar", "custom"), "timing": ("tick", "confirmed", "sustain"),
           "logic": ("and", "or"), "rsi_signal": (6, 9)}


def config_error(raw):
    if not isinstance(raw, dict) or set(raw) - DEFAULTS.keys():
        return "unknown trailing configuration keys"
    for key, value in raw.items():
        if type(value) is not type(DEFAULTS[key]) and not (key in RANGES and type(value) in (int, float)):
            return f"invalid type: {key}"
        if key in RANGES:
            lo, hi = RANGES[key]
            if not lo <= value <= hi or not isfinite(value) or (key == "seconds" and type(value) is not int):
                return f"{key} must be within {lo}–{hi}"
        if key in CHOICES and value not in CHOICES[key]:
            return f"{key} must be one of {CHOICES[key]}"
        if key == "conditions" and (not value or any(not isinstance(v, str) or v not in CONDITIONS for v in value)
                                    or len(set(value)) != len(value)):
            return "conditions must contain distinct, known predicates"
    return None


def load_config(text):
    """Parse RULE_TRAIL_CONFIG JSON using stdlib only (safe for lightweight r016 checks)."""
    try:
        raw = json.loads(text)
    except (TypeError, ValueError):
        return None
    return None if config_error(raw) else {**DEFAULTS, **raw}


def read_status(directory, day):
    """Read rule_trailing_<day>.json using stdlib only."""
    try:
        data = json.loads((Path(directory) / f"rule_trailing_{day}.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and isinstance(data.get("rows"), dict) else None
    except (OSError, ValueError):
        return None


def _wilder(series, period=14):
    import numpy as np
    import pandas as pd

    values = series.dropna()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    if len(values) >= period:
        tail = values.iloc[period - 1:].copy()
        tail.iloc[0] = values.iloc[:period].mean()
        out.loc[tail.index] = tail.ewm(alpha=1 / period, adjust=False).mean()
    return out


def _sar(high, low, close):
    """Initial direction from the first two closes; first available SAR is at index 1."""
    out = [float("nan")] * len(close)
    if len(out) < 2:
        return out
    rising = close[1] >= close[0]
    sar = min(low[:2]) if rising else max(high[:2])
    extreme = max(high[:2]) if rising else min(low[:2])
    af = 0.02
    out[1] = sar
    for i in range(2, len(out)):
        sar += af * (extreme - sar)
        sar = min(sar, low[i - 1], low[i - 2]) if rising else max(sar, high[i - 1], high[i - 2])
        if (rising and low[i] < sar) or (not rising and high[i] > sar):
            rising, sar, af = not rising, extreme, 0.02
            extreme = high[i] if rising else low[i]
        elif (rising and high[i] > extreme) or (not rising and low[i] < extreme):
            extreme = high[i] if rising else low[i]
            af = min(0.2, af + 0.02)
        out[i] = sar
    return out


def indicators(bars, signal_period):
    import pandas as pd

    c, h, l = (bars[k].astype(float) for k in ("close", "high", "low"))
    d = c.diff()
    gain, loss = _wilder(d.clip(lower=0)), _wilder((-d).clip(lower=0))
    denom = gain + loss
    rsi = (100 * gain / denom.where(denom > 0)).mask(denom.eq(0), 50)
    ma20 = c.rolling(20).mean()
    macd = c.ewm(span=12, min_periods=12, adjust=False).mean() - c.ewm(span=26, min_periods=26, adjust=False).mean()
    signal = macd.ewm(span=9, min_periods=9, adjust=False).mean()
    if isinstance(bars.index, pd.DatetimeIndex) and len(bars) > 1:
        # Exclude overnight close-to-open gaps from intrabar 1-minute True Range.
        day_changed = pd.Series(bars.index.normalize(), index=bars.index).diff().dt.days.fillna(0) > 0
        c_prev = c.shift().where(~day_changed)
    else:
        c_prev = c.shift()
    tr = pd.concat([h - l, (h - c_prev).abs(), (l - c_prev).abs()], axis=1).max(axis=1)
    return pd.DataFrame({
        "price": c, "ma5": c.rolling(5).mean(), "ma20": ma20,
        "upper": ma20 + 2 * c.rolling(20).std(ddof=0),
        "tenkan": (h.rolling(9).max() + l.rolling(9).min()) / 2,
        "kijun": (h.rolling(26).max() + l.rolling(26).min()) / 2,
        "rsi": rsi, "rsi_signal": rsi.rolling(signal_period).mean(),
        "macd": macd, "macd_signal": signal, "hist": macd - signal,
        "atr": _wilder(tr), "sar": _sar(h.tolist(), l.tolist(), c.tolist()),
    }, index=bars.index)


def number(value):
    try:
        n = float(value)
        return n if isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _lt(a, b):
    return a is not None and b is not None and a < b


@dataclass
class TrailState:
    phase: str = "HOLDING"
    peak: float = 0.0
    seen: datetime | None = None
    below_since: datetime | None = None
    last_sample: datetime | None = None
    sar_crossed: bool = False
    reason: str = ""
    retry_at: datetime | None = None
    submitted_qty: int = 0


def observe(state, cfg, entry, price, high, row):
    """Arm or update the peak. This method cannot issue a sell."""
    if not (number(entry) and entry > 0 and number(price) and price > 0):
        return
    bb_ceiling = max(price, high) if number(high) is not None else price
    if state.phase == "HOLDING":
        arm = (_lt(row.get("upper"), bb_ceiling) and cfg["bollinger"]
               or row.get("rsi") is not None and row["rsi"] >= cfg["rsi"]
               or price >= entry * (1 + cfg["profit"] / 100) - 1e-9)
        if arm:
            state.phase, state.peak = "ARMED", bb_ceiling
    elif state.phase == "ARMED":
        state.peak = max(state.peak, bb_ceiling)


def stop_line(state, cfg, entry, atr):
    if state.phase == "HOLDING":
        return None
    floor = entry * (1 + cfg["cost"] / 100)
    drawdown = state.peak * (1 - cfg["drawdown"] / 100)
    atr_line = state.peak - cfg["atr"] * atr if atr is not None and atr >= 0 else None
    return max(floor if state.peak >= floor else 0, drawdown,
               atr_line if cfg["mode"] == "atr" and atr_line is not None else 0)


def trigger(state, cfg, entry, market, price, row, prev, now, *, eligible):
    """Risk guards are immediate; selected indicators are gated by the observation policy."""
    if state.phase == "EXIT_TRIGGERED":
        return ""
    if state.phase != "ARMED":
        return ""
    floor = entry * (1 + cfg["cost"] / 100)
    if state.peak >= floor and market <= floor:
        return "COST_FLOOR"
    if market <= state.peak * (1 - cfg["drawdown"] / 100):
        return "DRAWDOWN"
    if not eligible:
        return ""
    below_sar = _lt(price, row.get("sar"))
    if not below_sar:
        state.sar_crossed = False
    elif _lt(prev.get("sar"), prev.get("price")) or (
        prev.get("sar") is not None and prev.get("price") == prev["sar"]
    ):
        state.sar_crossed = True
    atr = row.get("atr")
    checks = {
        "ma5": _lt(price, row.get("ma5")),
        "tenkan": _lt(price, row.get("tenkan")),
        "macd": _lt(row.get("hist"), prev.get("hist")) or _lt(row.get("macd"), row.get("macd_signal")),
        "rsi": (_lt(row.get("rsi"), cfg["rsi"]) and prev.get("rsi") is not None and prev["rsi"] >= cfg["rsi"])
               or _lt(row.get("rsi"), row.get("rsi_signal")),
        "bollinger": prev.get("upper") is not None and prev.get("price") is not None
                     and prev["price"] >= prev["upper"] and _lt(price, row.get("upper")),
        "atr": atr is not None and atr >= 0 and price <= state.peak - cfg["atr"] * atr,
        "sar": below_sar and state.sar_crossed,
    }
    checks["trend"] = checks["ma5"] or checks["tenkan"]
    checks["momentum"] = checks["macd"] or checks["rsi"] or checks["bollinger"]
    mode = cfg["mode"]
    if mode == "custom":
        ok = (all if cfg["logic"] == "and" else any)(checks[c] for c in cfg["conditions"])
    elif mode == "standard":
        ok = checks["trend"] and checks["momentum"]
    else:
        ok = checks[mode]
    if not ok:
        state.below_since = None
    elif cfg["timing"] != "sustain":
        return mode.upper()
    else:
        # Allow normal r003 ~10s poll intervals without resetting sustain timers when seconds < 15.
        max_gap = max(cfg["seconds"] * 2, 30)
        if state.last_sample is None or now <= state.last_sample or now - state.last_sample > timedelta(seconds=max_gap):
            state.below_since = None
        if state.below_since is None:
            state.below_since = now
        if (now - state.below_since).total_seconds() >= cfg["seconds"]:
            return mode.upper()
    state.last_sample = now
    return ""
