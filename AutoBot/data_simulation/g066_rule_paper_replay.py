"""Run and save independent Normal and Extended paper ledgers for a collected date."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
SIMULATOR = Path(__file__).with_name("g003_trade_simulate_by_date.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--runtime", required=True, type=Path)
    args = parser.parse_args()
    day = datetime.strptime(args.date, "%Y%m%d").strftime("%Y%m%d")
    if day != args.date:
        parser.error("Expected date in YYYYMMDD format")
    data = args.runtime.resolve() / "data"
    if not (data / day).is_dir():
        parser.error(f"No collected data for {day}")
    ledger_dir = data / "live_runtime"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="rule-paper-", dir=ledger_dir) as work:
        path = Path(work)
        for variant in ("normal", "extended"):
            output = path / f"rule_{variant}_replay_{day}.jsonl"
            env = {k: v for k, v in os.environ.items() if not k.startswith("G003_")}
            env.update(
                AUTO_TRADING_RUNTIME=str(args.runtime.resolve()),
                G003_RULE_VARIANT=variant,
                G003_OUT_DIR=str(path / variant),
                G003_TRADES_JSONL=str(output),
            )
            run_log = path / f"{variant}.log"
            with run_log.open("wb") as log:
                result = subprocess.run(
                    [sys.executable, str(SIMULATOR), "--date", day, "--data-root", str(data), "--summary"],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if result.returncode or not output.is_file():
                with run_log.open("rb") as log:
                    log.seek(max(0, run_log.stat().st_size - 4000))
                    tail = log.read().decode("utf-8", errors="replace")
                raise SystemExit(f"{variant} replay failed for {day}:\n{tail}")
            if not output.stat().st_size:
                output.write_text("\n", encoding="utf-8")
        for ledger in path.glob("rule_*_replay_*.jsonl"):
            ledger.replace(ledger_dir / ledger.name)


if __name__ == "__main__":
    main()
