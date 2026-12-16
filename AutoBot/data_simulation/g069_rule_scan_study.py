from __future__ import annotations

"""Offline rule scan study. Only the Extended tick gate is replayed, never orders."""
import argparse
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
from r013_tick_trigger import TickReplayFeed
from r036_rule_tick_priority import RuleTickPriority


def schedule(start, end, step):
    while start < end:
        yield start
        start += timedelta(seconds=step)


def read_checks(logdir):
    checks = defaultdict(list)
    targets = set()
    for file in sorted(logdir.glob("r003_trade_live_execute_*_[0-9][0-9][0-9][0-9][0-9][0-9].log")):
        for line in file.read_text(encoding="utf8").splitlines():
            if "rule 대상 종목 " in line and "신규 매수:" in line:
                codes = set(re.findall(r"\b\d{6}\b", line.split("신규 매수:")[1]))
                if targets and targets != codes:
                    raise ValueError("Rule targets changed during the day")
                targets = codes
            match = re.search(r"\[CHECK +\] (\d{6})_", line)
            if match:
                checks[match[1]].append(datetime.fromisoformat(line[:23].replace(",", ".")))
    if not targets:
        raise ValueError("No rule target list")
    return {code: checks[code] for code in sorted(targets)}


def compare(root, day):
    start = datetime.strptime(day, "%Y%m%d").replace(hour=9)
    end = start.replace(hour=15, minute=20)
    checks = read_checks(root / "log" / day)
    feed = TickReplayFeed(root / "data/ticks", (60,), 5, 15, 60, 15,
                          prior_day_warmup=True, warmup_extra_bars=5, density_window_min=3)

    def evaluate(code, ts):
        result = feed.evaluate(code, ts)
        if result.reason.startswith(("TICK_ERROR", "TICK_ABSTAIN_NO_FILE")):
            raise ValueError((code, ts, result.reason))
        return result

    # Approximate sorted turns by the restart of the code sequence in CHECK lines.
    # Keep the actual time budget. This does not reconstruct holdings or broker delays.
    turns = []
    for t, code in sorted((t, code) for code in checks for t in checks[code] if start <= t < end):
        if not turns or code <= turns[-1][-1][1]:
            turns.append([])
        turns[-1].append((t, code))

    if not turns:
        raise ValueError('No recorded checks for the selected targets')

    for mode, step in [('logged', 0), ('priority', 30), ('priority', 15), ('grid', 30), ('grid', 15)]:
        visits = defaultdict(list)
        probes = defaultdict(int)

        def probe(code, ts):
            probes[code] += 1
            return evaluate(code, ts)

        if mode == 'grid':
            for code in checks:
                visits[code] = list(schedule(start, end, step))
        else:
            priority = RuleTickPriority(step)
            for turn in turns:
                queue = deque(code for _, code in turn)
                for ts, _ in turn:
                    priority.promote(queue, ts, checks, lambda code: False, probe)
                    visits[queue.popleft()].append(ts)
        for code in checks:
            seen, confirmed = set(), set()
            for t in visits[code]:
                hit = evaluate(code, t)
                if not hit.ok or hit.cross_time in seen:
                    continue
                seen.add(hit.cross_time)
                later = t + timedelta(seconds=15)
                if later < end and evaluate(code, later).cross_time == hit.cross_time:
                    confirmed.add(hit.cross_time)
            yield code, mode, step, len(visits[code]), probes[code], len(seen), len(confirmed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("date")
    args = parser.parse_args()
    print("code,mode,interval,checks,local_probes,distinct_tick_crosses,same_cross_after_15s")
    for row in compare(args.runtime, args.date):
        print(*row, sep=",", flush=True)

