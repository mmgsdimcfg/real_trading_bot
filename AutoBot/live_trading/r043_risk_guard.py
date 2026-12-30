"""[2026-12-30] Account-wide limits of new real buys (every method: rule, Edge AI, VWAP, VRM), asked once in r003 place_buy_order
right before an order. User 2026-12-30 ("오늘과 같은 심각한 손실 문제가 발생되는것은 없어야 한다" / "지적사항 전부 수정해줘", three reviews:
Codex, Antigravity, Copilot). On 12-30 eight VWAP symbols were bought within 48 seconds, the day's loss limit counted closed
trades of one method only, and nothing stopped the buys after stops in a row.

Pure functions (no broker, no clock of their own): r003 collects the state. Only NEW buys are refused - exits never pass here.
Every limit is an r001 value; 0 = that limit is off, LIVE_RISK_GUARD False = all off.

# Update log
# - [2026-12-30] type=feat owner=claude
#     summary: 새 파일 - 전 방식 합산 하루 손실 (평가손실 포함) / 동시 보유 / 총 투입 금액 / 짧은 시간 연속 매수 / 연속 손실 / 손절 점검 지연 한도
#     impact: live (r003 재시작 후, 신규 매수 감소 방향)
#     compatibility: backward-compatible (롤백: r016 set LIVE_RISK_GUARD=false)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

LOSS_KEEP_SECONDS = 600.0    # several part sales of one losing position within this time count as one loss


@dataclass(frozen=True)
class Limits:
    on: bool = True
    daily_loss: float = 0.0
    max_cost: float = 0.0
    max_positions: int = 0
    loss_streak: int = 0
    burst_max: int = 0
    burst_seconds: float = 0.0
    exit_late_seconds: float = 0.0


@dataclass
class Holding:
    code: str
    qty: int
    cost: float                # per share, 0 = not known
    price: float | None        # a price just received, None = not known


@dataclass
class State:
    realized: float | None                       # today's closed profit / loss of every method after costs, None = not known
    holdings: list[Holding] = field(default_factory=list)
    open_buys: dict[str, float] = field(default_factory=dict)      # code -> amount still to be filled / unknown / reserved
    buy_times: list[datetime] = field(default_factory=list)
    loss_streak: int = 0
    late_exits: dict[str, float] = field(default_factory=dict)     # code -> seconds since its last exit judgement


def _num(cfg, key: str, default: float) -> float:
    """an unreadable limit falls back to the default, never to "off" """
    try:
        v = getattr(cfg, key, default)
        if isinstance(v, bool):
            return float(default)
        v = float(v)
        return v if math.isfinite(v) and v >= 0 else float(default)
    except (TypeError, ValueError):
        return float(default)


def limits_from(cfg) -> Limits:
    return Limits(
        on=getattr(cfg, "LIVE_RISK_GUARD", True) is not False,
        daily_loss=_num(cfg, "LIVE_TOTAL_DAILY_LOSS_KRW", 100_000),
        max_cost=_num(cfg, "LIVE_TOTAL_MAX_COST_KRW", 3_500_000),
        max_positions=int(_num(cfg, "MAX_OPEN_POSITIONS", 10)),
        loss_streak=int(_num(cfg, "LIVE_LOSS_STREAK_STOP", 3)),
        burst_max=int(_num(cfg, "LIVE_BUY_BURST_MAX", 2)),
        burst_seconds=_num(cfg, "LIVE_BUY_BURST_SECONDS", 300),
        exit_late_seconds=_num(cfg, "LIVE_EXIT_LATE_BLOCK_SECONDS", 60),
    )


def block_reason(st: State, lim: Limits, now: datetime, code: str, amount: float, add_on: bool = False) -> str:
    """"" = the buy may go out, else why not. amount = this order's money; add_on = more shares of a symbol already held (it takes
    no new place, the money and loss limits hold)."""
    if not lim.on:
        return ""
    if lim.loss_streak > 0 and st.loss_streak >= lim.loss_streak:
        return f"LOSS_STREAK_{st.loss_streak}/{lim.loss_streak}"
    if lim.exit_late_seconds > 0:
        late = {c: s for c, s in st.late_exits.items() if s > lim.exit_late_seconds}
        if late:
            c = max(late, key=late.get)
            return f"EXIT_CHECK_LATE_{c}_{late[c]:.0f}s/{lim.exit_late_seconds:.0f}s"
    if not add_on and lim.burst_max > 0 and lim.burst_seconds > 0:
        since = now - timedelta(seconds=lim.burst_seconds)
        n = sum(1 for t in st.buy_times if since < t <= now + timedelta(seconds=5))
        if n >= lim.burst_max:
            return f"BUY_BURST_{n}/{lim.burst_max}_IN_{lim.burst_seconds:.0f}s"
    held = {h.code for h in st.holdings if h.qty > 0}
    others = (held | set(st.open_buys)) - {code}
    if not add_on and lim.max_positions > 0 and len(others) >= lim.max_positions:
        return f"TOTAL_POSITIONS_{len(others)}/{lim.max_positions}"
    if lim.max_cost > 0:
        unknown = next((h.code for h in st.holdings if h.qty > 0 and not h.cost > 0), None)
        if unknown:
            return f"HELD_COST_UNKNOWN_{unknown}"
        used = sum(h.qty * h.cost for h in st.holdings) + sum(st.open_buys.values())
        if used + max(0.0, float(amount)) > lim.max_cost + 1e-6:
            return f"TOTAL_COST_{used + amount:,.0f}/{lim.max_cost:,.0f}"
    if lim.daily_loss > 0:
        if st.realized is None:
            return "REALIZED_PNL_UNKNOWN"
        unrealized = 0.0
        for h in st.holdings:
            if h.qty <= 0:
                continue
            if not (h.cost > 0 and h.price is not None and h.price > 0):
                return f"HELD_PRICE_UNKNOWN_{h.code}"
            unrealized += min(0.0, (h.price - h.cost) * h.qty)   # (re-review P2) a holding in profit makes no room for losses
        total = st.realized + unrealized
        if total <= -lim.daily_loss:
            return f"TOTAL_DAILY_LOSS_{total:,.0f}/-{lim.daily_loss:,.0f}"
    return ""


def note_sell(book: dict, code: str, net_krw: float, now: datetime, entry: str = "") -> int:
    """book = the day's record in r003's live_state ({"n", "code", "at", "entry"}). A losing sale adds one (part sales of one position
    once: the same symbol and entry time; without one, within LOSS_KEEP_SECONDS), a winning one starts again at 0. Returns the losses in a row."""
    n = int(book.get("n", 0) or 0)
    if not math.isfinite(float(net_krw)):
        return n
    if net_krw < 0:
        same = False
        if book.get("code") == code and entry and book.get("entry"):
            same = entry == book["entry"]         # (re-review P2) bought again and lost again within 10 minutes = two losses
        elif book.get("code") == code:
            try:
                same = 0 <= (now - datetime.fromisoformat(str(book.get("at")))).total_seconds() <= LOSS_KEEP_SECONDS
            except (TypeError, ValueError):
                same = False
        if not same:
            n += 1
        book.update(n=n, code=code, at=now.isoformat(timespec="seconds"), entry=str(entry or ""))
    else:
        n = 0
        book.update(n=0, code="", at="", entry="")
    return n


def clean_book(raw) -> dict:
    """the loss record read back from the state file"""
    raw = raw if isinstance(raw, dict) else {}
    try:
        n = max(0, int(raw.get("n", 0) or 0))
    except (TypeError, ValueError):
        n = 0
    return {"n": n, "code": str(raw.get("code") or ""), "at": str(raw.get("at") or ""),
            "entry": str(raw.get("entry") or "")}


def clean_times(raw) -> list[str]:
    out = []
    for t in raw if isinstance(raw, (list, tuple)) else []:
        try:
            out.append(datetime.fromisoformat(str(t)).isoformat(timespec="seconds"))
        except ValueError:
            continue
    return out[-50:]
