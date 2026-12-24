# -*- coding: utf-8 -*-
"""Per-method target symbols, composed from the scanner's output (user request 2026-11-27).

    A          = the g002 picks of a scan date (<runtime>/data/D/_D_picks.txt)
    rule       = A + the next symbols of the scan ranking (_D_scan_all.md, score order) up to SIZES["rule"] (30)
    Edge AI    = A + the symbols after those in the ranking up to SIZES["edge"] (50)
    VWAP       = A + the rule extras + the Edge AI extras
    each list  = (composed list + the user's "always include") - the user's "always exclude"   (kept from day to day)
    watchlist  = the union, in this order: A, rule extras + rule includes, VWAP includes, Edge AI extras + Edge AI includes

Pure functions + the config file <runtime>/config/method_targets.json. Nothing here trades or reads a price: it only says which
symbols go into r004 and into r001 RULE_ / EDGE_ / VWAP_TARGET_CODES (r016 `targets apply` writes them; r003 reads them at its
next start). "Edge AI selects" = the scan ranking for now (user decision 2026-11-27: no model-based symbol choice exists yet).

Things the user was told and the app shows:
  - the symbols after A in the ranking are mostly ones the scanner did NOT pick (fail_reasons / eligible=N) - each row keeps its
    rank, score, eligible flag and fail reasons so the choice can be judged before it is applied;
  - ETF / ETN names are skipped when exclude_funds is on (the side strategies do not buy them anyway);
  - the tick collector subscribes at most TICK_CAP (40) codes of the watchlist: the symbols after that have no tick feed, so the
    rule trade and the VWAP trade cannot buy them (no_tick) - the order above puts A and the rule extras first.

[2026-11-30] mode "split" (user 2026-11-30, the default): the three methods watch DIFFERENT symbols, chosen by the scan job
(g002 -> g060_method_selection): Select = the picks, VWAP = _D_vwap_picks.txt, Edge AI = _D_edgeai_picks.txt (up to 50 each, none
in two lists - the tabs of AutoBotHtsH). The target lists take the head of each: rule = Select[:split_sizes.rule] (25), VWAP =
VWAP[:split_sizes.vwap] (15), Edge AI = Edge AI[:split_sizes.edge] (50); the watchlist is rule, VWAP, Edge AI in that order, so
the tick collector's 40 subscriptions go to the two methods that need ticks (the rule trade's tick trigger, the VWAP trade's
60-tick cross); Edge AI judges on 1-minute bars and needs none. Without the two selection files the old mode "ranking" is used.

[2026-12-10] Split mode keeps Select, Edge AI and VWAP in separate target lists. The VWAP codes keep their place
in the union watchlist and the 40 tick slots. Each method uses the same target list for real and paper entry.

[2026-12-24] mode "unified" (user 2026-12-24): the four methods watch the SAME symbols - the data job's selection (g002 picks,
unified_sizes.rule 20) + the Edge AI model's selection (g060 _D_edgeai_picks.txt, unified_sizes.edge 20; it never holds a pick).
A short side is filled with the next scan ranks (like the ranking mode's rule extras); every list = those 40 + its always-includes
- its always-excludes; r004 = the 40 first (the tick collector's 40), no reserves (the 09:30 swap has nothing to take).

Update log:
- [2026-12-24] type=feat owner=claude
    summary: 사용자 요청 "4개 방식 공통 40종목" - 구성 방식 unified: 데이터작업 선별(g002 picks) 20 + Edge AI 모델 선별(g060
      _D_edgeai_picks) 20 = 같은 40 을 규칙 / Edge AI / VWAP / VRM 목록 모두에 (방식별 항상 포함 / 제외는 그대로). 한쪽이 모자라면
      스캔 순위 다음 종목으로 채움 (사용자 결정 ① ②), 예비 없음 (④), 틱 비용 거름 없음 (③ - r003 매수 필터는 그대로). 설정
      unified_sizes {rule, edge} (1..40) 추가. compose_unified().
    impact: live (장 마감 자동 구성 / 구성 적용 뒤 r003 재시작부터 - 설정 mode 가 unified 일 때만)
    compatibility: backward-compatible (mode 없는 옛 설정 = split 그대로, 결과 필드 추가)
- [2026-12-24] type=fix owner=claude
    summary: 사용자 결정 ("상한 필터 + 다음 순위로 채움") - ranking 구성의 VWAP 목록에 호가 비용 필터 (r016 이 r001
      VWAP_SELECT_MAX_TICK_PCT 를 넘김, 0 = 끔): 스캔 종가 1틱 / 가격 >= 값인 자동 구성 종목은 VWAP (따라서 VRM) 목록에서 빠지고, 비는 틱 칸은
      규칙 / Edge AI 추가 종목 다음 순위 중 상한 안 종목으로 채움 (vwap_tick_fill, src "vwap"; 필터가 비운 칸만). 항상 포함 · 종가 없는 종목은 그대로.
      12-23 은 40 중 28 종목이 r003 VWAP_LIVE_MAX_TICK_PCT 로 실매수 거부 (타임라인 판정 없음). split 구성은 g060 이 이미 거름.
    impact: live (구성 적용 / 장 마감 자동 구성과 r003 재시작 뒤 - VWAP · VRM 대상이 실매수 가능한 종목으로)
    compatibility: backward-compatible (vwap_tick_max 기본 0 = 이전과 같음, 구성 결과 필드 추가)
- [2026-12-22] type=feat owner=claude
    summary: 사용자 요청 - VWAP · VRM 대상 최대 40 (틱 수집 한도, 60틱 판정): 두 목록은 감시목록 앞 TICK_CAP(40) 안 종목만
      (_tick_cap, 구성 결과 tick_cut), VRM 전용 종목은 Edge AI 앞 (틱 칸 우선). 앱 구성 적용과 장 마감 자동 구성 (watchlist apply) 공통.
    impact: live (구성 적용 뒤 r003 재시작부터 - ranking 구성의 VWAP / VRM 60 -> 40)
    compatibility: backward-compatible (구성 결과 필드 추가)
- [2026-12-21] type=feat owner=claude
    summary: 사용자 요청 - VWAP 대상 최대 20 (VWAP_LIST_MAX: split_sizes.vwap + 규칙이 남긴 틱 칸, 20 을 넘지 않음), 예비 종목
      (09:30 재평가 r040 이 약한 대상과 바꿈): reserves={rule: g002 _D_reserve, vwap: VWAP 선별에서 목록 밖 다음 순위, edge: g060
      _D_edgeai_reserve} 를 방식별 RESERVE_MAX 까지 감시목록 끝(VRM 뒤, WATCH_MAX 안)에 - 어느 방식의 대상도 아님. 구성 결과 reserve.
    impact: live (구성 적용 뒤 - 감시목록에 예비 종목 추가, 매수 대상은 그대로; VWAP 대상 20 까지)
    compatibility: backward-compatible (reserves 없으면 예비 없음)
- [2026-12-21] type=feat owner=claude
    summary: 사용자 요청 "VRM 대상이 VWAP 대상 목록을 자동으로 따라가게" - 설정 vrm_follow_vwap (기본 켜짐): VRM 목록 = VWAP 목록 +
      VRM 항상 포함 - VRM 항상 제외 (vrm_list(cfg, vwap)). 끄면 VRM 항상 포함만 (이전 동작).
    impact: live (구성 적용 / 장 마감 자동 구성과 r003 재시작 뒤 - VWAP 회복 모멘텀이 VWAP 대상 종목만 신규 매수)
    compatibility: backward-compatible (설정 키 추가, 없는 설정 = 켜짐)
- [2026-12-21] type=feat owner=claude
    summary: 사용자 결정 ("VRM 탭 고정") - VWAP 회복 모멘텀(vrm) 대상 목록: 선별 목록 없이 항상 포함(include.vrm)만, 다른 방식의 종목을
      가져가지 않음(claim 없음), 감시목록 끝(Edge AI 뒤, WATCH_MAX 안)에 VRM 전용 종목 추가, lists.vrm / tabs.vrm. 빈 목록 = r003 이
      지금처럼 감시목록 전체를 판정 (r016 apply 가 빈 VRM 목록을 그대로 저장).
    impact: live (구성 적용 / 장 마감 자동 구성과 r003 재시작 뒤 - VRM 은 목록이 있으면 그 종목만 신규 매수)
    compatibility: backward-compatible (vrm 이 없는 설정 파일 = 빈 목록)
- [2026-12-05] type=feat owner=claude
    summary: 사용자 결정 - split 구성의 규칙 대상에 VWAP 대상 종목을 더한다(SPLIT_RULE_WATCHES_VWAP, 규칙 항상 제외는 빼고). 한 종목은
      먼저 산 방식만 보유((가) - r003 의 기존 보유 / 주문 중 확인 그대로). 감시목록 · 틱 구독은 그대로, 구성 결과에 rule_vwap 추가.
    impact: live (r016 targets apply 와 r003 재시작 뒤 - 규칙매매가 VWAP 종목도 신규 매수 평가)
    compatibility: backward-compatible (구성 결과 필드 추가만)
- [2026-12-01] type=feat owner=claude
    summary: 사용자 결정 - 규칙 목록이 split_sizes.rule 보다 짧으면(g002 s1 최대 20) 남는 틱 칸을 VWAP 에 (vwap_fill, 지금 15 -> 20).
      split_rule_head / include_claims (r016 watchlist_vs_picks 가 항상 제외 / 다른 방식 포함을 반영해 판정).
    impact: live (구성 결과 - targets apply 와 r003 재시작 때만)
    compatibility: backward-compatible
- [2026-12-01] type=fix owner=claude
    summary: Codex 검토 - split 의 항상 포함이 한 종목을 두 방식에 넣지 않게(포함한 방식이 가짐, 두 방식이면 규칙 -> VWAP -> Edge AI),
      틱 40 밖 규칙 / VWAP 대상 tick_short, 선별 파일 머리줄(picks key / status) 읽기(file_key, read_selection - 목록과 머리줄을 한 번에, header_matches).
    impact: live (구성 결과 - r016 targets apply 와 r003 재시작 때만)
    compatibility: backward-compatible (머리줄 없는 선별 파일 허용)
- [2026-11-30] type=feat owner=claude
    summary: 사용자 요청 - 구성 방식 "split"(기본): Select(g002 picks) / VWAP(_D_vwap_picks.txt) / EdgeAI(_D_edgeai_picks.txt) 를 서로
      겹치지 않게 방식별로 운용. 대상 목록 = 각 목록 앞에서 split_sizes(규칙 25, VWAP 15, Edge AI 50), 감시목록 순서 = 규칙, VWAP,
      Edge AI (틱 40 구독이 틱이 필요한 규칙 · VWAP 에 가도록). 선별 파일이 없으면 이전 방식("ranking")으로 구성(fallback 표시).
      설정 mode / split_sizes 추가, 구성 결과에 mode / vwap_extra / tabs(탭용 50개 목록) 추가.
    impact: live (auto=True 인 호스트의 장 마감 작업이 다음 날 감시목록 · 대상 목록을 이 방식으로 만든다, r003 재시작 후 적용)
    compatibility: backward-compatible (구성 결과 필드는 추가만, ranking 방식은 그대로)
- [2026-11-27] type=feat owner=claude
    summary: 신규 - 매매법별 대상 종목 자동 구성(A + 스캔 순위, 규칙 30 / Edge AI 50 / VWAP 합집합) + 방식별 항상 포함 / 항상 제외.
    impact: live (r016 targets apply 를 실행하고 r003 을 재시작했을 때만; 기본 auto=False 라 장 마감 작업은 지금까지와 같음)
    compatibility: backward-compatible (신규 파일, 설정 파일이 없으면 아무것도 하지 않음)
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

METHODS = ("rule", "edge", "vwap")
# [2026-12-21] (user) VWAP 회복 모멘텀: its own list (include only - no selection list behind it), never claims a code from another method
VRM = "vrm"
LIST_METHODS = METHODS + (VRM,)
CONFIG_FILE = "method_targets.json"
DEFAULT_SIZES = {"rule": 30, "edge": 50}
SIZE_RANGE = {"rule": (1, 100), "edge": (1, 100)}
MODES = ("split", "ranking", "unified")
SPLIT_ORDER = ("rule", "vwap", "edge")  # split mode: watchlist order (tick methods first) and the owner of a doubly included code
DEFAULT_SPLIT_SIZES = {"rule": 25, "vwap": 15, "edge": 50}
SPLIT_SIZE_RANGE = {"rule": (1, 100), "vwap": (1, 100), "edge": (1, 100)}
DEFAULT_UNIFIED_SIZES = {"rule": 20, "edge": 20}      # [2026-12-24] (user) data job 20 + Edge AI 20 = the common 40
UNIFIED_SIZE_RANGE = {"rule": (1, 40), "edge": (1, 40)}
SPLIT_FILES = {"vwap": "_{d}_vwap_picks.txt", "edge": "_{d}_edgeai_picks.txt"}
VWAP_LIST_MAX = 20               # [2026-12-21] (user) the VWAP target list never above 20 (the size + the rule's free tick slots)
RESERVE_MAX = {"rule": 10, "vwap": 10, "edge": 10}   # [2026-12-21] reserves per method watched for the 09:30 swap (r040)
TICK_CAP = 40                    # g011 MAX_SUBSCRIPTIONS / r003 _TICK_COLLECTOR_MAX_CODES
TICK_METHODS = ("vwap", VRM)     # [2026-12-22] (user) judged on 60-tick bars (r041): their lists stay inside the TICK_CAP slots
WATCH_MAX = 100                  # r016 WATCHLIST_MAX_CODES
EDIT_MAX = 100                   # codes in one include / exclude list
_CODE = re.compile(r"[0-9A-Z]{6}")


def default_config() -> dict:
    return {"auto": False, "mode": "split", "sizes": dict(DEFAULT_SIZES), "split_sizes": dict(DEFAULT_SPLIT_SIZES),
            "unified_sizes": dict(DEFAULT_UNIFIED_SIZES),
            "exclude_funds": True, "include": {m: [] for m in LIST_METHODS}, "exclude": {m: [] for m in LIST_METHODS},
            # [2026-12-21] (user) the VWAP 회복 모멘텀 list follows the VWAP list (+ its own includes - its own excludes)
            "vrm_follow_vwap": True}


def _codes(value) -> list[str]:
    out: list[str] = []
    for x in value if isinstance(value, (list, tuple)) else []:
        c = str(x).strip().upper()
        if _CODE.fullmatch(c) and c not in out:
            out.append(c)
    return out[:EDIT_MAX]


def normalize_config(raw) -> dict:
    """a config with every field present and valid (unknown fields dropped, bad values replaced by the default)"""
    cfg = default_config()
    if not isinstance(raw, dict):
        return cfg
    cfg["auto"] = raw.get("auto") is True
    cfg["exclude_funds"] = raw.get("exclude_funds") is not False
    cfg["vrm_follow_vwap"] = raw.get("vrm_follow_vwap") is not False
    sizes = raw.get("sizes") if isinstance(raw.get("sizes"), dict) else {}
    for m, (lo, hi) in SIZE_RANGE.items():
        v = sizes.get(m)
        if isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi:
            cfg["sizes"][m] = v
    # [2026-11-30] a config stored before the split mode existed has no "mode": it gets the split mode (the user's new scheme)
    if raw.get("mode") in MODES:
        cfg["mode"] = raw["mode"]
    split = raw.get("split_sizes") if isinstance(raw.get("split_sizes"), dict) else {}
    for m, (lo, hi) in SPLIT_SIZE_RANGE.items():
        v = split.get(m)
        if isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi:
            cfg["split_sizes"][m] = v
    uni = raw.get("unified_sizes") if isinstance(raw.get("unified_sizes"), dict) else {}
    for m, (lo, hi) in UNIFIED_SIZE_RANGE.items():
        v = uni.get(m)
        if isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi:
            cfg["unified_sizes"][m] = v
    if sum(cfg["unified_sizes"].values()) > TICK_CAP:   # (agy P2) the common list must fit the 40 tick slots
        cfg["unified_sizes"] = dict(DEFAULT_UNIFIED_SIZES)
    for kind in ("include", "exclude"):
        src = raw.get(kind) if isinstance(raw.get(kind), dict) else {}
        for m in LIST_METHODS:
            cfg[kind][m] = _codes(src.get(m))
    for m in LIST_METHODS:                           # a code cannot be both: the newer intent is not known, exclude wins
        cfg["include"][m] = [c for c in cfg["include"][m] if c not in cfg["exclude"][m]]
    for k in ("updated_at", "updated_by"):
        if isinstance(raw.get(k), str):
            cfg[k] = raw[k]
    return cfg


def config_path(config_dir: Path) -> Path:
    return Path(config_dir) / CONFIG_FILE


def load_config(config_dir: Path) -> tuple[dict, str]:
    """(config, state): state "missing" (defaults), "ok", or "broken" (defaults with auto off - nothing is composed from a file
    that cannot be read)"""
    p = config_path(config_dir)
    if not p.is_file():
        return default_config(), "missing"
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default_config(), "broken"
    # [2026-12-21] (Codex High) an include / exclude list of the wrong shape ("vrm": "005930", a bad code) would silently become
    # empty: the file is "broken" (nothing composed from it) instead
    if config_error(raw):
        return default_config(), "broken"
    return normalize_config(raw), "ok"


def config_error(raw) -> str | None:
    """why a stored config cannot be used as it is (None = usable): not an object, or an include / exclude entry that is not a
    list of 6-character codes"""
    if not isinstance(raw, dict):
        return "not an object"
    for kind in ("include", "exclude"):
        if kind not in raw:
            continue                                  # a config stored before the key existed
        src = raw.get(kind)
        if not isinstance(src, dict):                 # (Codex P2) an explicit null is not "no constraint"
            return f"{kind} is not an object"
        for m, v in src.items():
            if m not in LIST_METHODS:
                continue
            if not isinstance(v, (list, tuple)):
                return f"{kind}.{m} is not a list"
            for x in v:
                if not isinstance(x, str) or not _CODE.fullmatch(x.strip().upper()):
                    return f"{kind}.{m}: not a symbol code {x!r}"
    return None


def save_config(config_dir: Path, cfg: dict, by: str = "") -> dict:
    out = normalize_config(cfg)
    out["updated_at"] = datetime.now().isoformat(timespec="seconds")
    out["updated_by"] = by
    p = config_path(config_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return out


def merge_config(cfg: dict, patch) -> tuple[dict, str | None]:
    """the config with a partial change applied ({auto, sizes: {rule, edge}, exclude_funds, include: {method: [...]},
    exclude: {...}}); (config, None) or (unchanged config, why not)"""
    if not isinstance(patch, dict):
        return cfg, "expected a JSON object"
    new = json.loads(json.dumps(normalize_config(cfg)))
    edits = ("include_add", "include_remove", "exclude_add", "exclude_remove")
    for k in patch:
        if k not in ("auto", "mode", "sizes", "split_sizes", "unified_sizes", "exclude_funds", "include", "exclude", "vrm_follow_vwap", *edits):
            return cfg, f"unknown field {k!r}"
    if "mode" in patch:
        if patch["mode"] not in MODES:
            return cfg, f"mode must be one of {', '.join(MODES)}"
        new["mode"] = patch["mode"]
    if "split_sizes" in patch:
        if not isinstance(patch["split_sizes"], dict):
            return cfg, "split_sizes must be an object"
        for m, v in patch["split_sizes"].items():
            if m not in SPLIT_SIZE_RANGE:
                return cfg, f"split_sizes: unknown method {m!r}"
            lo, hi = SPLIT_SIZE_RANGE[m]
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                return cfg, f"split_sizes.{m} must be a whole number {lo}..{hi}"
            new["split_sizes"][m] = v
    if "unified_sizes" in patch:                     # [2026-12-24]
        if not isinstance(patch["unified_sizes"], dict):
            return cfg, "unified_sizes must be an object"
        for m, v in patch["unified_sizes"].items():
            if m not in UNIFIED_SIZE_RANGE:
                return cfg, f"unified_sizes: unknown method {m!r}"
            lo, hi = UNIFIED_SIZE_RANGE[m]
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                return cfg, f"unified_sizes.{m} must be a whole number {lo}..{hi}"
            new["unified_sizes"][m] = v
        # (agy P2) data job + Edge AI never above the tick collector's 40: past it the four lists would differ (VWAP / VRM cut)
        if sum(new["unified_sizes"].values()) > TICK_CAP:
            return cfg, f"unified_sizes: rule + edge must be at most {TICK_CAP} (the tick collector's slots)"
    # [Codex review] {"exclude_add": {"vwap": ["005930"]}} etc.: applied to the lists stored NOW (inside r016's lock), so an edit
    # made elsewhere in the meantime is not overwritten by a list the client read earlier
    for k in edits:
        if k not in patch:
            continue
        kind, op = k.split("_")
        if not isinstance(patch[k], dict):
            return cfg, f"{k} must be an object"
        for m, v in patch[k].items():
            if m not in LIST_METHODS:
                return cfg, f"{k}: unknown method {m!r}"
            if not isinstance(v, list) or any(not isinstance(x, str) or not _CODE.fullmatch(x.strip().upper()) for x in v):
                return cfg, f"{k}.{m} must be a list of 6-character codes"
            if len(v) > EDIT_MAX:                 # [Codex review] refused, not cut silently
                return cfg, f"{k}.{m}: too many codes ({len(v)} > {EDIT_MAX})"
            codes = _codes(v)
            other = "exclude" if kind == "include" else "include"
            if op == "add":
                new[kind][m] = new[kind][m] + [c for c in codes if c not in new[kind][m]]   # a code already there keeps its place
                new[other][m] = [c for c in new[other][m] if c not in codes]
                if len(new[kind][m]) > EDIT_MAX:
                    return cfg, f"{kind}.{m}: too many codes (> {EDIT_MAX})"
            else:
                new[kind][m] = [c for c in new[kind][m] if c not in codes]
    if "auto" in patch:
        if not isinstance(patch["auto"], bool):
            return cfg, "auto must be true / false"
        new["auto"] = patch["auto"]
    if "vrm_follow_vwap" in patch:
        if not isinstance(patch["vrm_follow_vwap"], bool):
            return cfg, "vrm_follow_vwap must be true / false"
        new["vrm_follow_vwap"] = patch["vrm_follow_vwap"]
    if "exclude_funds" in patch:
        if not isinstance(patch["exclude_funds"], bool):
            return cfg, "exclude_funds must be true / false"
        new["exclude_funds"] = patch["exclude_funds"]
    if "sizes" in patch:
        if not isinstance(patch["sizes"], dict):
            return cfg, "sizes must be an object"
        for m, v in patch["sizes"].items():
            if m not in SIZE_RANGE:
                return cfg, f"sizes: unknown method {m!r}"
            lo, hi = SIZE_RANGE[m]
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                return cfg, f"sizes.{m} must be a whole number {lo}..{hi}"
            new["sizes"][m] = v
    sent: set[tuple[str, str]] = set()
    for kind in ("include", "exclude"):
        if kind not in patch:
            continue
        if not isinstance(patch[kind], dict):
            return cfg, f"{kind} must be an object"
        for m, v in patch[kind].items():
            if m not in LIST_METHODS:
                return cfg, f"{kind}: unknown method {m!r}"
            if not isinstance(v, list) or any(not isinstance(x, str) or not _CODE.fullmatch(x.strip().upper()) for x in v):
                return cfg, f"{kind}.{m} must be a list of 6-character codes"
            if len(v) > EDIT_MAX:
                return cfg, f"{kind}.{m}: too many codes ({len(v)} > {EDIT_MAX})"
            new[kind][m] = _codes(v)
            sent.add((kind, m))
    # a list sent now is the newer intent: its codes leave the opposite list of that method when that one was not sent too
    for kind, m in sent:
        other = "exclude" if kind == "include" else "include"
        if (other, m) not in sent:
            new[other][m] = [c for c in new[other][m] if c not in new[kind][m]]
    return normalize_config(new), None


def vrm_list(cfg: dict, vwap: list[str] | None = None) -> list[str]:
    """[2026-12-21] the VWAP 회복 모멘텀 target list: (user) the VWAP list when vrm_follow_vwap (default on), then its own
    always-includes, without its own always-excludes. [] = (Codex High, 2026-12-21) VRM buys nothing new (r003)"""
    cfg = normalize_config(cfg)
    ex = set(cfg["exclude"][VRM])
    base = list(vwap or []) if cfg["vrm_follow_vwap"] else []
    out: list[str] = []
    for c in base + cfg["include"][VRM]:
        if c not in ex and c not in out:
            out.append(c)
    return out


def _vrm_only(lists: dict, cfg: dict) -> list[str]:
    """[2026-12-21] lists.vrm (set here); returns its codes no other list has - [2026-12-22] the caller puts them in the watch
    order after the rule / VWAP codes and before the Edge AI-only ones (they need a tick slot), then cuts with _tick_cap"""
    lists[VRM] = vrm_list(cfg, lists.get("vwap"))
    others = {c for m in METHODS for c in lists.get(m, [])}
    return [c for c in lists[VRM] if c not in others]


def _tick_cap(lists: dict, order: list[str]) -> dict[str, list[str]]:
    """[2026-12-22] (user: VWAP / VRM targets at most 40, the tick collector's subscriptions) the methods judged on 60-tick bars
    (TICK_METHODS) keep only their codes inside the first TICK_CAP codes of the watch order (g011 subscribes those; the others
    have no tick file and could never be bought). A cut code no list keeps leaves the order (in place). Changes lists / order;
    returns the cut codes per method."""
    tick = set(order[:TICK_CAP])
    cut: dict[str, list[str]] = {}
    for m in TICK_METHODS:
        v = lists.get(m) or []
        cut[m] = [c for c in v if c not in tick]
        lists[m] = [c for c in v if c in tick][:TICK_CAP]
    kept = {c for v in lists.values() for c in v}
    order[:] = [c for c in order if c in kept]
    return cut


def parse_scan_all(path: Path) -> list[dict]:
    """rows of g002 _<date>_scan_all.md in rank order: {rank, code, name, score, picked, eligible, fail}. [] when unreadable."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    head: list[str] | None = None
    rows: list[dict] = []
    seen: set[str] = set()
    for line in text.splitlines():
        cols = [c.strip() for c in line.strip().strip("|").replace("\\|", "/").split("|")]
        if head is None:
            if cols and cols[0] == "rank":
                head = cols
            continue
        if not cols or not cols[0].isdigit():
            continue
        r = dict(zip(head, cols))
        code = str(r.get("code", "")).upper()
        if not _CODE.fullmatch(code) or code in seen:
            continue
        seen.add(code)
        try:
            score = float(r.get("score", ""))
        except ValueError:
            score = None
        try:   # [2026-12-24] the scan date's close (g002 column price): the VWAP tick cost check of the ranking composition
            price = float(r.get("price", ""))
            price = price if math.isfinite(price) and price > 0 else None
        except ValueError:
            price = None
        rows.append({"rank": int(cols[0]), "code": code, "name": r.get("name") or code, "score": score, "price": price,
                     "picked": bool(str(r.get("picked", "")).strip()), "eligible": str(r.get("eligible", "")).strip().upper() == "Y",
                     # what the scan held against it: the fail reasons and / or why it was skipped [Codex review]
                     "fail": " / ".join(x for x in (str(r.get("fail_reasons", "")).strip(),
                                                    ("skip:" + str(r.get("skip_reason", "")).strip()) if str(r.get("skip_reason", "")).strip() else "") if x)})
    return rows


def tick_pct(price: float) -> float:
    """[2026-12-24] one KRX tick (2023-01-25 table) in % of the price"""
    p = float(price)
    for upper, size in ((2_000, 1), (5_000, 5), (20_000, 10), (50_000, 50), (200_000, 100), (500_000, 500)):
        if p < upper:
            return size / p * 100.0
    return 1_000 / p * 100.0


def compose(picks: list[dict], ranked: list[dict], cfg: dict, is_fund=None, names: dict | None = None, date: str = "",
            vwap_tick_max: float = 0.0) -> dict:
    """The three target lists and the watchlist for one scan. picks = A ([{code, name}] in scanner order), ranked = parse_scan_all.
    is_fund(name) -> bool (ETF / ETN names; None = no filter). names: {code: name} for manual codes the scan does not know.
    vwap_tick_max: [2026-12-24] (user) r001 VWAP_SELECT_MAX_TICK_PCT, 0 = off - the composed VWAP codes (A + rule / Edge AI extras)
    whose scan close has one tick at / over this % leave the VWAP list (r003 refuses their real buy: VWAP_LIVE_MAX_TICK_PCT), and
    the tick slots they would have had go to the next ranked symbols under it (vwap_tick_fill). Always-includes stay; no close = kept.
    Returns {a, rule_extra, edge_extra, lists: {rule, edge, vwap}, watch: [{code, name}], rows: {code: {...}}, no_tick, short,
    dropped (codes that did not fit WATCH_MAX), sizes, vwap_tick_max, vwap_tick_over, vwap_tick_fill}."""
    cfg = normalize_config(cfg)
    info: dict[str, dict] = {r["code"]: r for r in ranked}
    name_of = {**{r["code"]: r["name"] for r in ranked}, **(names or {}), **{p["code"]: p.get("name") or p["code"] for p in picks}}
    a = [p["code"] for p in picks]
    a_set = set(a)
    skip_fund = cfg["exclude_funds"] and is_fund is not None

    def usable(r: dict) -> bool:
        if r["code"] in a_set:
            return False
        return not (skip_fund and is_fund(r.get("name")))

    pool = [r["code"] for r in ranked if usable(r)]
    n_rule = max(0, cfg["sizes"]["rule"] - len(a))
    n_edge = max(0, cfg["sizes"]["edge"] - len(a))
    rule_extra = pool[:n_rule]
    edge_extra = pool[n_rule:n_rule + n_edge]

    auto = {"rule": a + rule_extra, "edge": a + edge_extra, "vwap": a + rule_extra + edge_extra}
    lists: dict[str, list[str]] = {}
    for m in METHODS:
        ex = set(cfg["exclude"][m])
        out = [c for c in auto[m] if c not in ex]
        out += [c for c in cfg["include"][m] if c not in ex and c not in out]
        lists[m] = out

    # [2026-12-24] (user, timeline-eval-skip-20261224: 12-23 VWAP / VRM 40 codes, 28 never buyable) the VWAP tick cost filter
    on = isinstance(vwap_tick_max, (int, float)) and not isinstance(vwap_tick_max, bool) and math.isfinite(vwap_tick_max) \
        and vwap_tick_max > 0

    def _price(c: str) -> float | None:
        """(agy P3) the scan close when it is a positive finite number, else None"""
        p = (info.get(c) or {}).get("price")
        ok = isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and p > 0
        return float(p) if ok else None

    def _over(c: str) -> bool:
        p = _price(c)
        return bool(on and p is not None and tick_pct(p) >= vwap_tick_max)

    def _order(fill: list[str]) -> tuple[list[str], int]:
        """the watch order and how many of its first codes are the tick-needing part (before the Edge AI-only codes)"""
        # [2026-12-22] the VRM-only codes before the Edge AI extras: VRM judges 60-tick bars and needs a tick slot, Edge AI does
        # not. (Codex 60t P1) the Edge AI extras the VWAP list keeps before the ones it excludes: an Edge-only code never takes a
        # tick slot ahead of a VWAP code. [2026-12-24] the VWAP fill codes right after the Edge AI extras VWAP keeps; (agy P2)
        # every VRM code outside the VWAP list (an always-include that is also an Edge AI code too) before them
        vw = set(lists["vwap"])
        vrm = lists.get(VRM) or []
        vrm_set = set(vrm)
        vrm_slot = [c for c in vrm if c not in vw]
        edge_vwap = [c for c in edge_extra if c in vw]
        edge_rest = [c for c in edge_extra if c not in vw]
        out: list[str] = []
        head = 0
        for i, part in enumerate((a, rule_extra, cfg["include"]["rule"], cfg["include"]["vwap"], vrm_slot, edge_vwap, fill,
                                  edge_rest, cfg["include"]["edge"])):
            for c in part:
                if c not in out and (any(c in lists[m] for m in METHODS) or c in vrm_set):
                    out.append(c)
            if i == 6:
                head = len(out)
        return out, head

    _vrm_only(lists, cfg)                       # lists.vrm (follows the VWAP list, r031 vrm_follow_vwap)
    vwap_tick_over: list[str] = []
    vwap_fill: list[str] = []
    if on:
        _, head_before = _order([])
        vwap_inc = set(cfg["include"]["vwap"])
        vwap_tick_over = [c for c in lists["vwap"] if c not in vwap_inc and _over(c)]
        if vwap_tick_over:
            gone = set(vwap_tick_over)
            lists["vwap"] = [c for c in lists["vwap"] if c not in gone]
            _vrm_only(lists, cfg)
            # (agy P2) only the tick slots the filter FREED: the next ranked symbols (after the rule / Edge AI extras) with a known
            # close under the cap - never more than the tick-needing part had before (a short list is not grown)
            _, head = _order([])
            room = max(0, min(TICK_CAP, head_before) - head)
            used = {c for v in lists.values() for c in v}
            ex = set(cfg["exclude"]["vwap"])
            for c in pool[n_rule + n_edge:]:
                if room <= 0:
                    break
                if c in used or c in ex or _price(c) is None or _over(c):
                    continue
                vwap_fill.append(c)
                room -= 1
            if vwap_fill:
                lists["vwap"] += vwap_fill
                _vrm_only(lists, cfg)
    order, _ = _order(vwap_fill)
    tick_cut = _tick_cap(lists, order)
    dropped = order[WATCH_MAX:]
    order = order[:WATCH_MAX]
    if dropped:
        gone = set(dropped)
        lists = {m: [c for c in v if c not in gone] for m, v in lists.items()}

    rows: dict[str, dict] = {}
    for c in order:
        r = info.get(c) or {}
        src = ("A" if c in a_set else "rule" if c in rule_extra else "edge" if c in edge_extra
               else "vwap" if c in vwap_fill else "manual")   # [2026-12-24] vwap = a VWAP fill code (next ranked, tick cost under)
        rows[c] = {"name": name_of.get(c, c), "src": src, "rank": r.get("rank"), "score": r.get("score"),
                   "eligible": r.get("eligible"), "fail": r.get("fail", ""), "in": [m for m in METHODS if c in lists[m]],
                   "included": [m for m in METHODS if c in cfg["include"][m]]}
    return {
        "mode": "ranking", "a": a, "rule_extra": rule_extra, "edge_extra": edge_extra, "lists": lists,
        # [2026-12-24] (user) the VWAP tick cost filter (vwap_tick_max %, 0 = off): codes it took out, codes it filled in
        # (agy P3) vwap_tick_fill, not vwap_fill: the split composition's vwap_fill is a count
        "vwap_tick_max": float(vwap_tick_max) if on else 0.0, "vwap_tick_over": vwap_tick_over,
        "vwap_tick_fill": [c for c in vwap_fill if c in lists["vwap"]],
        "watch": [{"code": c, "name": name_of.get(c, c)} for c in order],
        "rows": rows, "tick_cap": TICK_CAP, "no_tick": order[TICK_CAP:], "dropped": dropped,
        "tick_cut": tick_cut,   # [2026-12-22] VWAP / VRM codes left out: past the 40 tick slots (no 60-tick bars)
        "sizes": dict(cfg["sizes"]),
        # fewer extras than asked for: the ranking ran out (a short / missing scan_all file)
        "short": {"rule": n_rule - len(rule_extra), "edge": n_edge - len(edge_extra)},
        "excluded": {m: [c for c in cfg["exclude"][m] if c in auto[m]] for m in METHODS},
        # what `apply` stores: the scan date (r004 header), each list as a set, the watch order [Codex review]
        "digest": digest({"date": date, "lists": {m: sorted(v) for m, v in lists.items()}, "watch": order}),
    }


def read_list_file(path: Path) -> list[dict] | None:
    """[{code, name}] of a "code,name" selection file (g060 / g002 format); None when the file is not there"""
    return read_selection(path)[0]


def read_selection(path: Path) -> tuple[list[dict] | None, dict[str, str]]:
    """[2026-12-01 Codex review] ([{code, name}] | None, header {k: v}) of a selection file from ONE read - a g060 rewrite between
    two reads could otherwise pair the old list with the new header"""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError:
        return None, {}
    return _parse_list(text), _parse_header(text)


def _parse_header(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            for tok in s[1:].split():
                k, sep, v = tok.partition("=")
                if sep:
                    out[k] = v
    return out


def _parse_list(text: str) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for line in text.splitlines():
        parts = [x.strip() for x in line.split(",", 1)]
        code = parts[0].upper() if parts else ""
        if _CODE.fullmatch(code) and code not in seen:
            seen.add(code)
            out.append({"code": code, "name": parts[1] if len(parts) > 1 and parts[1] else code})
    return out


def file_key(path: Path) -> str | None:
    """[2026-12-01] fingerprint of the picks file a selection was made from (g060 writes it into its lists as `# picks=<key>`)"""
    import hashlib
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def header_matches(header: dict[str, str], picks_key: str | None, *, allow_legacy: bool = True) -> bool:
    """[2026-12-01 Codex review] the selection (its header from read_selection) was made from THIS picks file: a same-day rescan
    that rewrote the picks while g060 failed / still runs leaves lists of the old picks - they must not be mixed with the new
    Select. A file without the header (g060 before 2026-12-01) can still be displayed."""
    k = header.get("picks")
    return allow_legacy if k is None else picks_key is not None and k == picks_key


def split_files(data_dir: Path, date: str) -> dict[str, Path]:
    """{vwap, edge}: the selection files g060 writes next to the picks"""
    return {m: Path(data_dir) / f.format(d=date) for m, f in SPLIT_FILES.items()}


def include_claims(cfg: dict) -> dict[str, str]:
    """{code: method} of the always-includes in split mode: a code included for two methods belongs to the first of rule, VWAP,
    Edge AI (an include that is also excluded for that method does not claim)"""
    cfg = normalize_config(cfg)
    claim: dict[str, str] = {}
    for m in SPLIT_ORDER:
        for c in cfg["include"][m]:
            if c not in set(cfg["exclude"][m]):
                claim.setdefault(c, m)
    return claim


def split_rule_head(codes: list[str], cfg: dict) -> list[str]:
    """[2026-12-01] the picks the split composition puts in the rule list: always-excluded (rule) and codes another method's
    include claims leave first, then the head split_sizes.rule - what r016 watchlist_vs_picks expects in r004"""
    cfg = normalize_config(cfg)
    claim = include_claims(cfg)
    ex = set(cfg["exclude"]["rule"])
    return [c for c in codes if c not in ex and claim.get(c, "rule") == "rule"][: cfg["split_sizes"]["rule"]]


def compose_split(picks: list[dict], vwap: list[dict], edge: list[dict], cfg: dict, names: dict | None = None,
                  date: str = "", reserves: dict | None = None) -> dict:
    """[2026-11-30] mode "split": the target lists from the three selection lists (no symbol in two lists - g060 made them so;
    a code that still is in two is kept by the first: Select, then VWAP), the watchlist in the order rule, VWAP, Edge AI.
    Same shape as compose() plus mode / vwap_extra / tabs (the full lists, for the watchlist tabs)."""
    cfg = normalize_config(cfg)
    sz = cfg["split_sizes"]
    name_of = {**(names or {})}
    for lst in (picks, vwap, edge, *((reserves or {}).values())):
        for p in lst:
            name_of[p["code"]] = p.get("name") or name_of.get(p["code"]) or p["code"]
    a = [p["code"] for p in picks]
    v_all = [p["code"] for p in vwap if p["code"] not in set(a)]
    e_all = [p["code"] for p in edge if p["code"] not in set(a) and p["code"] not in set(v_all)]
    # [2026-11-30] an always-excluded code leaves its list BEFORE the head is cut, so the next candidate takes its place (a symbol
    # removed from the AutoBotHtsH tab is replaced, the list keeps its size)
    full = {"rule": a, "vwap": v_all, "edge": e_all}
    # [2026-12-01 Codex review] one method per symbol also with the always-include: a code included for a method belongs to that
    # method only (it leaves the selection list of another method before the head is cut, so that list is backfilled); a code
    # included for two methods stays with the first (rule, VWAP, Edge AI) - the split mode never buys one symbol by two methods
    claim = include_claims(cfg)
    lists: dict[str, list[str]] = {}
    head = dict(sz)
    vwap_extra_slots: list[str] = []
    for m in SPLIT_ORDER:
        ex = set(cfg["exclude"][m])
        if m == "vwap":
            # [2026-12-01] (user 2026-12-01) tick slots the rule list leaves empty (g002 s1 picks at most 20 < rule 25) go to VWAP:
            # the rule + VWAP tick budget (rule 25 + VWAP 15 = 40) stays used; never past what the rule size had reserved
            free_slots = max(0, min(sz["rule"], TICK_CAP - sz["vwap"]) - len(lists["rule"]))
            head["vwap"] = min(VWAP_LIST_MAX, sz["vwap"] + free_slots)   # [2026-12-21] (user) at most 20
        out = [c for c in full[m] if c not in ex and claim.get(c, m) == m][: head[m]]
        if m == "vwap":
            vwap_extra_slots = out[sz["vwap"]:]
        out += [c for c in cfg["include"][m] if c not in ex and c not in out and claim.get(c) == m]
        lists[m] = out
    lists = {m: lists[m] for m in METHODS}
    vrm_only = _vrm_only(lists, cfg)
    order: list[str] = []
    # [2026-12-22] the tick slots: rule, the user's VWAP includes, the VRM-only codes, then the automatic VWAP codes and Edge AI
    # (1-minute bars, no tick slot needed); then the VWAP / VRM lists are cut to the tick slots
    v_inc = [c for c in lists["vwap"] if c in set(cfg["include"]["vwap"])]
    for part in (lists["rule"], v_inc, vrm_only, lists["vwap"], lists["edge"]):
        for c in part:
            if c not in order:
                order.append(c)
    tick_cut = _tick_cap(lists, order)
    dropped = order[WATCH_MAX:]
    order = order[:WATCH_MAX]
    if dropped:
        gone = set(dropped)
        lists = {m: [c for c in v if c not in gone] for m, v in lists.items()}
    # [2026-12-21] (user: 09:30 re-evaluation swaps weak targets for reserves) reserves are watched after every target (WATCH_MAX
    # room only), no method buys them until r040 moves one into a list; VWAP's own = its next selection ranks
    src_res = {"rule": [p["code"] for p in (reserves or {}).get("rule") or []],
               "vwap": [c for c in v_all if c not in set(lists["vwap"])],
               "edge": [p["code"] for p in (reserves or {}).get("edge") or []]}
    reserve: dict[str, list[str]] = {m: [] for m in METHODS}
    for m in METHODS:
        ex = set(cfg["exclude"][m])
        for c in src_res[m]:
            if len(reserve[m]) >= RESERVE_MAX[m] or len(order) >= WATCH_MAX:
                break
            if c in order or c in ex or c in set(a) or not c.isdigit():
                continue
            reserve[m].append(c)
            order.append(c)
    rows: dict[str, dict] = {}
    rank_in = {**{c: i + 1 for i, c in enumerate(e_all)}, **{c: i + 1 for i, c in enumerate(v_all)}, **{c: i + 1 for i, c in enumerate(a)}}
    for c in order:
        src = ("reserve" if any(c in reserve[m] for m in METHODS)   # [2026-12-21]
               else "A" if c in set(a) else "vwap" if c in set(v_all) else "edge" if c in set(e_all) else "manual")
        rows[c] = {"name": name_of.get(c, c), "src": src, "rank": rank_in.get(c), "score": None, "eligible": None, "fail": "",
                   "in": [m for m in METHODS if c in lists[m]], "included": [m for m in METHODS if c in cfg["include"][m]]}
    return {
        "mode": "split", "a": a, "rule_extra": [], "edge_extra": lists["edge"], "vwap_extra": lists["vwap"], "lists": lists,
        "watch": [{"code": c, "name": name_of.get(c, c)} for c in order],
        "rows": rows, "tick_cap": TICK_CAP, "no_tick": order[TICK_CAP:], "dropped": dropped,
        "tick_cut": tick_cut,   # [2026-12-22] VWAP / VRM codes left out: past the 40 tick slots (no 60-tick bars)
        # [2026-12-01 Codex review] rule / VWAP targets past the tick slots (many always-includes): they get no ticks and cannot buy
        "tick_short": [c for c in order[TICK_CAP:] if c in set(lists["rule"]) or c in set(lists["vwap"])],
        "sizes": dict(cfg["sizes"]), "split_sizes": dict(sz),
        # [2026-12-01] VWAP targets added on the tick slots the rule list left empty
        "vwap_fill": len(set(vwap_extra_slots).intersection(order[:TICK_CAP])),
        "rule_vwap": [],  # legacy preview field, now always empty in split mode
        "reserve": reserve,   # [2026-12-21] watched, no method's target (r040 09:30 swap)
        # fewer than asked for: the selection had fewer symbols
        "short": {"rule": max(0, sz["rule"] - len(a)), "vwap": max(0, sz["vwap"] - len(v_all)), "edge": max(0, sz["edge"] - len(e_all))},
        "excluded": {m: [c for c in cfg["exclude"][m] if c in full[m]] for m in METHODS},
        # the full selection lists (up to 50 each) - AutoBotHtsH shows them as the Select / EdgeAI / VWAP tabs
        "tabs": {"select": [{"code": c, "name": name_of.get(c, c)} for c in a],
                 "vwap": [{"code": c, "name": name_of.get(c, c)} for c in v_all],
                 "edge": [{"code": c, "name": name_of.get(c, c)} for c in e_all],
                 "vrm": [{"code": c, "name": name_of.get(c, c)} for c in lists[VRM]]},
        "digest": digest({"date": date, "mode": "split", "lists": {m: sorted(v) for m, v in lists.items()}, "watch": order}),
    }


def compose_unified(picks: list[dict], edge: list[dict], ranked: list[dict], cfg: dict, is_fund=None, names: dict | None = None,
                    date: str = "") -> dict:
    """[2026-12-24] mode "unified" (user 2026-12-24): ONE list of symbols for the four methods. picks = the g002 picks (the data
    job's selection, scanner order), edge = the g060 Edge AI selection (model order; [] when missing / empty / stale - the caller
    says why), ranked = parse_scan_all. base = picks[:unified_sizes.rule] + edge (not a pick)[:unified_sizes.edge]; a side with
    fewer is filled with the next scan ranks (not in base, ETF / ETN skipped when exclude_funds) - the data side first. Each list =
    base - the method's always-excludes + its always-includes (VRM: r031 vrm_follow_vwap). r004 = base, then the includes (rule,
    VWAP, VRM, Edge AI); VWAP / VRM cut to the 40 tick slots. No reserves. Same shape as compose()."""
    cfg = normalize_config(cfg)
    sz = cfg["unified_sizes"]
    info: dict[str, dict] = {r["code"]: r for r in ranked}
    name_of = {**{r["code"]: r["name"] for r in ranked}, **(names or {})}
    for lst in (edge, picks):
        for p in lst:
            name_of[p["code"]] = p.get("name") or name_of.get(p["code"]) or p["code"]
    skip_fund = cfg["exclude_funds"] and is_fund is not None
    a_all = [p["code"] for p in picks]
    a = a_all[: sz["rule"]]
    a_set = set(a)
    e_ai = [c for c in dict.fromkeys(p["code"] for p in edge) if c not in a_set][: sz["edge"]]
    taken = a_set | set(e_ai) | set(a_all)
    pool = [r["code"] for r in ranked if r["code"] not in taken and not (skip_fund and is_fund(r.get("name")))]
    n_rule = max(0, sz["rule"] - len(a))
    n_edge = max(0, sz["edge"] - len(e_ai))
    rule_fill = pool[:n_rule]
    edge_fill = pool[n_rule:n_rule + n_edge]
    base = a + rule_fill + e_ai + edge_fill
    lists: dict[str, list[str]] = {}
    for m in METHODS:
        ex = set(cfg["exclude"][m])
        out = [c for c in base if c not in ex]
        out += [c for c in cfg["include"][m] if c not in ex and c not in out]
        lists[m] = out
    _vrm_only(lists, cfg)
    # (agy P3) every VRM code outside the VWAP list (also one that is an Edge AI include) before the Edge AI includes: VRM needs a
    # tick slot, Edge AI does not
    vrm_slot = [c for c in lists[VRM] if c not in set(lists["vwap"])]
    order: list[str] = []
    for part in (base, cfg["include"]["rule"], cfg["include"]["vwap"], vrm_slot, cfg["include"]["edge"]):
        for c in part:
            if c not in order and (any(c in lists[m] for m in METHODS) or c in lists[VRM]):
                order.append(c)
    tick_cut = _tick_cap(lists, order)
    dropped = order[WATCH_MAX:]
    order = order[:WATCH_MAX]
    if dropped:
        gone = set(dropped)
        lists = {m: [c for c in v if c not in gone] for m, v in lists.items()}
    rank_in = {**{c: i + 1 for i, c in enumerate(e_ai)}, **{c: i + 1 for i, c in enumerate(a)}}
    rows: dict[str, dict] = {}
    for c in order:
        r = info.get(c) or {}
        # src: A = data job pick, edgeai = Edge AI model pick, rule / edge = a scan-rank fill of that side, manual = an always-include
        src = ("A" if c in a_set else "edgeai" if c in set(e_ai) else "rule" if c in rule_fill else "edge" if c in edge_fill
               else "manual")
        rows[c] = {"name": name_of.get(c, c), "src": src, "rank": rank_in.get(c, r.get("rank")), "score": r.get("score"),
                   "eligible": r.get("eligible"), "fail": r.get("fail", ""), "in": [m for m in METHODS if c in lists[m]],
                   "included": [m for m in METHODS if c in cfg["include"][m]]}
    return {
        "mode": "unified", "a": a, "edge_ai": e_ai, "rule_extra": rule_fill, "edge_extra": edge_fill, "lists": lists,
        "watch": [{"code": c, "name": name_of.get(c, c)} for c in order],
        "rows": rows, "tick_cap": TICK_CAP, "no_tick": order[TICK_CAP:], "dropped": dropped, "tick_cut": tick_cut,
        "tick_short": [c for c in order[TICK_CAP:] if c in set(lists["rule"]) or c in set(lists["vwap"])],
        "sizes": dict(cfg["sizes"]), "unified_sizes": dict(sz),
        "reserve": {m: [] for m in METHODS},       # (user ④) none: the 09:30 re-evaluation swaps nothing
        # fewer than asked for even after the scan-rank fill (a short / missing scan_all file)
        "short": {"rule": n_rule - len(rule_fill), "edge": n_edge - len(edge_fill)},
        "fill": {"rule": len(rule_fill), "edge": len(edge_fill)},
        "excluded": {m: [c for c in cfg["exclude"][m] if c in base] for m in METHODS},
        "digest": digest({"date": date, "mode": "unified", "lists": {m: sorted(v) for m, v in lists.items()}, "watch": order}),
    }


def digest(obj) -> str:
    """a short fingerprint of a composition: `targets apply --expect` refuses when what would be stored is not what was shown"""
    import hashlib
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()[:16]

