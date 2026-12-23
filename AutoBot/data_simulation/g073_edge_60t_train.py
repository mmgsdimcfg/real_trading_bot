# -*- coding: utf-8 -*-
"""Edge AI 60-tick model training (user decision 2026-12-23): g014 unchanged, run on <runtime>/edge_ai_60t (g072's dataset).

The trade model is published to <runtime>/edge_ai_60t/trade/current_meta.json (+ models/, reports/) - the Edge AI paper runner
reads it when r001 EDGE_BAR_BASIS = "60t". The 1-minute models under edge_ai/ are not touched.

Run (every g014 option works, e.g. fewer training days - the tick files start 2026-10-30):
  python data_simulation/g073_edge_60t_train.py --role trade --min-train-days 20 --test-days 3
Without --tag the dataset of g072's default options is trained ([2026-12-23] no market features - g072 default_tag()).

Update log:
- [2026-12-23] type=change owner=claude
    summary: --tag 없으면 g072 기본 옵션 데이터셋 (시장 피처 없음, g072.default_tag) 을 학습 - 종전엔 g014 라벨 폴더 검색이
             g072 params 를 못 읽어 학습 건너뜀. 손으로 다시 학습해도 사용자 결정 (c) 설정이 그대로 나옴.
    impact: sim (edge_ai_60t/trade 모델)
    compatibility: backward-compatible (--tag 주면 종전과 같음)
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


def with_default_tag(argv: list[str]) -> list[str]:
    """[2026-12-23] argv with --tag <g072 default dataset> added when it has none"""
    if any(a == "--tag" or a.startswith("--tag=") for a in argv[1:]):
        return argv
    return [*argv, "--tag", g072.default_tag()]


if __name__ == "__main__":
    g014.EDGE_AI_DIR = g072.OUT_ROOT
    sys.argv = with_default_tag(sys.argv)
    print(f"dataset tag: {sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else '(given)'}", flush=True)
    g014.main()
