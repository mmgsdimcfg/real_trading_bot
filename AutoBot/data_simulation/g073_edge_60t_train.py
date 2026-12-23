# -*- coding: utf-8 -*-
"""Edge AI 60-tick model training (user decision 2026-12-23): g014 unchanged, run on <runtime>/edge_ai_60t (g072's dataset).

The trade model is published to <runtime>/edge_ai_60t/trade/current_meta.json (+ models/, reports/) - the Edge AI paper runner
reads it when r001 EDGE_BAR_BASIS = "60t". The 1-minute models under edge_ai/ are not touched.

Run (every g014 option works, e.g. fewer training days - the tick files start 2026-10-30):
  python data_simulation/g073_edge_60t_train.py --role trade --min-train-days 20 --test-days 3

Update log:
- [2026-12-23] type=feat owner=claude
    summary: 신규 - g014 를 edge_ai_60t 폴더로 실행 (60틱 학습 모델, 1분 모델 무변경).
    impact: sim (edge_ai_60t/trade 모델)
    compatibility: backward-compatible
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "live_trading"))
import g014_edge_ai_train as g014  # noqa: E402
import g072_edge_60t_dataset as g072  # noqa: E402

if __name__ == "__main__":
    g014.EDGE_AI_DIR = g072.OUT_ROOT
    g014.main()
