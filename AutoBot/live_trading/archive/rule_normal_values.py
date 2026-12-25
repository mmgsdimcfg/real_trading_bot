# -*- coding: utf-8 -*-
"""[2026-12-25] Archive: the rule trade's "normal" condition values (user dual-basis-swing-20261225 step 1: "Extended 를 기본 로직으로
한다. normal 은 사용하지 않는다 (normal 코드는 분리해서 관리한다)").

Until 1.1.104_003 r001_define_config.py shipped these numbers as its module literals and RULE_TRADE_VARIANT "extended" wrote
RULE_EXTENDED_VALUES over them. From 2026-12-25 the r001 literals ARE the Extended values and the live bot cannot pick "normal"
(r001 TRADE_MODE_LOCK, r016 refuses it). The condition functions and the condition list were always the same for both - only these
values differed - so this file is all that "normal" was.

Nothing on the live path imports this. r001 loads it as plain data (no package import) only for _RULE_NORMAL_VALUES, which the
replay tools read (g003 --variant normal, g065_rule_survival_replay).
"""

RULE_NORMAL_VALUES = {
	"HYBRID_1MIN_TRIGGER_LOOKBACK_BARS": 12,
	"HYBRID_1MIN_TRIGGER_MAX_AGE_SECONDS": 300.0,
	"HYBRID_1MIN_TRIGGER_CROSS_MAX_AGE_SECONDS": 240.0,
	"TICK_TRIGGER_CROSS_MAX_AGE_SECONDS": 300.0,
	"TICK_TRIGGER_FEED_STALE_SECONDS": 120.0,
	"TRIPLE_1MIN_ABOVE_MAX_AGE_SECONDS": 900.0,
	"TICK_TRIGGER_MA_FAST": 5,
	"TICK_TRIGGER_MA_SLOW": 15,
	"TICK_TRIGGER_BAR_SIZES": (60, 120),
	"TICK_MIN_PRINTS_PER_MIN": 15.0,
	"TICK_MIN_PRINTS_WINDOW_MINUTES": 30,
	"TRIPLE_CHASE_FROM_CROSS_MAX_PCT": 0.5,
	"HYBRID_1MIN_TRIGGER_BB_GAP_MAX_PCT": 0.8,
	"HYBRID_1MIN_TRIGGER_BB_GAP_DECAY_PCT_PER_BAR": 0.15,
	"HYBRID_1MIN_TRIGGER_BB_GAP_CEILING_PCT": 1.1,
	"TRIPLE_1MIN_BELOW_TURN_PASS": True,
}
