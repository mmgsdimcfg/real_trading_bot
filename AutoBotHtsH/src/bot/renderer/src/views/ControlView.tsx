import { TrainingHistory } from './TrainingHistory';
/*
 * Update log
 * - [2026-12-21] type=feat - (user) VRM 카드: 대상 종목 'VWAP 대상 따라가기' 스위치 (r031 vrm_follow_vwap, targets config), 표시 이름 'VRM 매매'
 * - [2026-12-19] type=feat - (user "앱에서 설정할 수 있는 메뉴 추가") VWAP 카드에 매수 방식 (추세 매수 / 저점 반등 매수) 선택 -
 *   server VWAP_REBOUND_ENTRY 를 ctlSet quick 으로 바꾸고 (확인 창), 실행 중 값과 다르면 "r003 재시작 후 적용" 표시
 * - [2026-12-15] type=feat - (user 2026-12-15) 봇 · 주문 알림: 봇 보유분 수익률 도달 (직접 익절 알림) - levels (%) and VWAP only / every bot buy
 * - [2026-12-14] type=fix - (Codex 40th re-review) leaving the view (unmount) drops its other-host reads and the reread after an action
 * - [2026-12-13] type=fix - (Codex 39th re-review) an action that ends after a disconnect / connection or mode change does not read
 *   the other host again (peerEpoch)
 * - [2026-12-13] type=fix - (Codex 38th re-review) an older other-host read leaves the busy flag to the newer one; a disconnect clears
 *   it; a connection / mode change clears the shown status and its connection before the new read
 * - [2026-12-13] type=fix - (Codex 37th re-review) an other-host read answered after a disconnect / mode change is dropped; the role
 *   buttons also need a connection
 * - [2026-12-13] type=fix - (Codex 36th re-review) the other host's role buttons need its status's connection (sid) - cleared with the
 *   status on a failed read
 * - [2026-12-13] type=fix - (Codex 35th re-review) HostPanel: the other host's role buttons send the connection its shown status was
 *   read on (peerStatus sid) - acted on only there
 * - [2026-12-13] type=fix - (Codex 19th re-review) HostPanel: the other host's r003 stop says 정지 확인 / 정지 확인 불가 from peer:stop
 * - [2026-12-13] type=fix - (Codex 18th re-review) 비상 정지 runs shared emergencyLockChanges / runEmergencyStop (tested there); the stop line
 *   says 정지 확인 / 아직 실행 중 / 확인 불가 from the status after the stop
 * - [2026-12-13] type=fix - (Codex 17th re-review) 비상 정지 always sends the stop (the last status may be old: a bot started since
 *   then with a failed status read was left running); the lock result per key (emergencyLockText: locked / refused / failed)
 * - [2026-12-13] type=fix - (Codex 16th re-review) 비상 정지: a live switch not read yet is switched off too (marked 확인 안 됨), a failed
 *   lock no longer skips the stop, the result line says lock / stop each as it happened
 * - [2026-12-13] type=fix - (Codex 15th re-review) 비상 정지 sends the stop unless the bot is known stopped (a status that says
 *   nothing was "현재 정지 상태" and the stop was skipped); the mode cell tooltip says 확인 안 됨 then; serviceButtons gets botRun;
 *   HostPanel: this host's standby button reads botRunningOf, the other host's buttons treat a status without running as not known
 * - [2026-12-13] type=fix - (user A plan, Codex 13th re-review) bot running / stopped / not known from botRunningOf (shared/strategy),
 *   the same reading as the summary: a status without its running field is the running bot's (was: !!status.running = stopped)
 * - [2026-12-12] type=change - (user "가상 or 실전 하나만") rule / VWAP 실행 대상 notes: 실전 중에는 가상 신규 매수 없음
 * - [2026-12-12] type=docs - Edge AI learned-exit tooltip: paper buys use r001 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT (+6 / -3.5), the
 *   trailing rule is switched off
 * - [2026-12-12] type=docs - Edge AI learned-exit tooltip: paper buys use the trailing rule by default (r001 EDGE_PAPER_TRAIL_EXIT)
 * - [2026-12-09] type=feat - (user 2026-12-09) 매매 시간 = 프리 | 정규장 | 애프터 each on / off (top row: all three methods, 일괄;
 *   cards: per method, 개별). 개별 / 일괄, the sessions and 당일 청산 are a draft now: the 적용 button (disabled while nothing changed,
 *   enabled with a red frame otherwise) stores them in one r016 set (confirm dialog lists the changes); 취소 drops the draft
 * - [2026-12-09] type=feat - 규칙 매매 카드 매매 시간에도 "실제 신규 매수는 정규장만" (server r001 RULE_NXT_NEW_ENTRY=False: NXT 세션은
 *   보유분 매도 / 청산만, 규칙 조건 검토 결함 5)
 * - [2026-12-06] type=feat - (user 2026-12-06: 수동 지정 익절 / 손절은 모두 삭제, 학습으로 도출한 값을 쓴다) Edge AI 카드의 청산 방식 입력칸
 *   (PaperExitEdit, server EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN) -> EdgeExitLearned: 모델 라벨(서버 g062 선택 -> g014 학습)을 표시만
 * - [2026-12-05] type=feat - Bot line: "· 한도 밖 N종목" (r016 collector.over_cap - watch codes after the 40th, never subscribed by g011);
 *   구독 누락 counts only the first 40 now
 * - [2026-12-04] type=feat - (user 2026-12-04) 매매 시간 per method: each method card has its own 매매 시간 (server RULE_ / EDGE_ /
 *   VWAP_NXT_TRADING - first values rule = 프리 / 애프터 + 정규장, Edge AI / VWAP = 정규장만), the top row applies one choice to all
 *   three (methods disagree: neither button lit, "방식별 다름"). The three method cards share one order: header -> 실행 대상 (two
 *   boxes; the rule trade's Normal / Extended are boxes too) -> 청산 방식 -> 매수 조건 -> 실제 주문 한도 -> 매매 시간 -> links
 * - [2026-12-02] type=feat - (user 2026-12-02) 매매 방식: the six unit cards become three method cards (components/MethodCards: ON | OFF,
 *   then Normal · Extended / 가상 · 실전, and for Edge AI / VWAP "실전 끄면 보유분" 청산 계속 / 직접 관리). Every method on / off switch
 *   of the tab (the cards and the per-method cards below: on / off, Normal · Extended, 실제 매매, 가상 매수, 규칙 매매 방식으로 전환)
 *   is usable only while r003 is stopped (methodLock) - the exits / limits stay editable
 * - [2026-12-01] type=perf - 매매 시간 / 청산 기준 / 실전 한도 / 전체 되돌리기 store with { quick } too (user 2026-12-01: every save)
 * - [2026-12-01] type=perf - the mode switches (전략 / 규칙 변형 / 자동 매도 / 범위 / 가상 매수) store with ctlSet { quick }: free again once
 *   the mode states are read back, the rest re-read in the background (user 2026-12-01)
 * - [2026-11-29] type=feat - 매매 방식 card (user 2026-11-28): the six units on top (규칙 Normal · Extended, Edge AI 가상 · 실전,
 *   VWAP 가상 · 실전) with the on / off switches that were on the method board (useMethodSwitch.setUnit - same confirmations; of
 *   each pair one is on) and the running bot's state beside the stored switch; 매매 시간 (정규장만 / 프리 · 애프터 + 정규장 =
 *   server ENABLE_NXT_TRADING, switching the monitoring hours on with it when needed). Charts / quotes do not follow it.
 * - [2026-11-28] type=feat - 봇 상태 card: "마지막 실행 종료" line while the bot is stopped and r016 status.last_exit is set (why the
 *   last start ended before trading - closed day, standby, another r003, KIS login, empty watchlist; lastExitText)
 * - [2026-11-05] type=feat - Control tab (guide 2.1): r003 service state (running/PID/start time/restarts/mode/profile), risk
 *   profile + dry-run choice, 실행/정지/재시작 with the guide's enable rules (start = not running and no external r003), a spinner
 *   while the main process waits for the unit to settle, the external-r003 warning, pending-restart items (overrides with
 *   [기본값으로], env, watchlist), override errors, and the last 20 history rows (`history -n 20`). Confirmations (live orders,
 *   market hours) are shown by the main process. Server times are shown as the server's KST strings, unconverted
 * - [2026-11-07] type=fix - Mode label: status.dry_run is null while the bot is stopped (no running snapshot); it was shown as a red
 *   '실주문'. Now '-' when stopped, '확인 불가' when running without a snapshot, dry-run/실주문 only from the snapshot
 * - [2026-11-10] type=feat - Local mode: host line (hostname, systemd / r020 supervisor, host role primary|standby with a switch,
 *   tick collector state + 시작), PeerPanel for the other host (status, its r003 stop, standby/primary, watchlist copy), local
 *   wording for the external-r003 warning and the restart note
 * - [2026-11-11] type=feat - "매매 실행 위치" section on top (HostPanel): this PC and the Raspberry Pi as two rows (role, r003, tick
 *   collector), the selected row is the host [실행] starts r003 on; [여기서 실행] on the other row saves runMode and reconnects
 *   (no trip to 설정/연결). HostLine + PeerPanel merged into it; role / collector / peer stop / watchlist copy moved under "고급".
 *   The start button says where it starts ("이 PC에서 실행" / "라즈베리파이에서 실행")
 * - [2026-11-11] type=fix - Host row: tick collector shows its symbol count and "구독 누락 n종목" (watch codes it does not collect)
 *   with a [수집기 재시작] button on the selected host
 * - [2026-11-11] type=feat - Card layout (reference design): every block is a card with a head row (title, muted subtitle / count,
 *   the actions on the right). 매매 실행 위치 = radio rows (host, role, r003 state, tick collector); 봇 상태 = buttons in the head
 *   ([재시작] [정지] [<host>에서 실행]), a 4-cell stat strip (상태 / 모드 / 시작 / PID · 재시작), then the profile row with the
 *   external-r003 / restart note on the right; 미적용 변경 and 최근 변경 이력 as cards. [정지] is red while r003 runs
 * - [2026-11-11] type=feat - "!" next to the profile select (ProfileInfo): one-line summary of conservative / neutral / aggressive
 *   and a table of the keys each profile changes (server risk_profiles/*.json), plus what stays the same in all of them
 * - [2026-11-18] type=perf - Peer status, change history, override list and Edge AI model: the last answers (dataCache) are shown
 *   at once when the tab is opened again, then refreshed
 * - [2026-11-25] type=feat - layout (user 2026-11-25): dry-run right beside the profile's "!" (the description opens below); 매매 방식 as
 *   a box with one block per feature - 규칙 매매 / Edge AI 매매 (sub-options indented: 가상 매수 (locked on - real orders are a later
 *   server feature), 신호 후보만 기록, 청산 기준) / 반등 알림 - and a separate 매도 설정 group (자동 매도, 자동 매도 대상)
 * - [2026-11-25] type=feat - every trading kind is paired with its exits right under it (user): 규칙 매매 > 청산 방식 (the built-in
 *   exits by 자동 매도, ruleExitDefaultText) + 추가 기준 (RuleExitEdit); Edge AI 매매 > 청산 방식 (PaperExitEdit). Unsaved input
 *   marks the 적용 button red with a "변경됨" note (exits and live limits)
 * - [2026-11-25] type=feat - 청산 기준 has one row per trading kind (user): 규칙 매매 (server RULE_EXIT_*, RuleExitEdit - empty = not
 *   applied) and Edge AI 매매 (EDGE_ONLY_*, PaperExitEdit)
 * - [2026-11-25] type=feat - layout (user): 청산 기준 on top (not under Edge AI), 매매 방식 = 규칙 매매 / Edge AI 매매 with the sub
 *   checkboxes 실제 매매 (EDGE_LIVE_ORDERS) / 가상 매매 (the opposite of EDGE_ONLY_LOG_ONLY; "신호 후보만 기록" is gone - both
 *   unchecked = candidates only), 반등 알림 as its own group
 * - [2026-11-26] type=feat - 매매 방식 tiles follow their own width (user 2026-11-26, design mock): field labels stay on one line, the
 *   Edge AI limits are a 4-column grid that becomes 2 x 2 in a narrow tile with 적용 on the line of the 현황 text (beside the fields
 *   again in a wide tile), the exit row's 적용 drops under the fields and the 실행 대상 cards stack in a narrow tile (container
 *   queries on .tm-card); 1회 금액 / 하루 손실 한도 show thousands separators (sent without them)
 * - [2026-11-25] type=feat - Edge AI 매매 > "가상 매수" can be unchecked (server EDGE_LIVE_ORDERS): Edge AI live orders beside the
 *   rule strategy. Its limits (1회 금액 / 동시 보유 / 하루 횟수 / 하루 손실 한도, EdgeLiveLimitsEdit) and today's edge summary
 *   (r016 status edge_live) appear below; needs 자동 매도 = 전체 (the server refuses the other combinations); an older server
 *   keeps the checkbox locked
 * - [2026-11-25] type=feat - 매매 방식 = checkboxes 규칙 매매 (server RULE_BUY_ENABLED) / Edge AI 가상 매매 (EDGE_ONLY_MODE) / 반등 알림
 *   (AutoBotHtsH only, found through window.api.reboundStatus / reboundEnable) in any combination (user 2026-11-25, Codex review).
 *   The checkboxes never change TRADING_STRATEGY_MODE; a server on edge / basic shows it with a 규칙 매매 방식으로 전환 button
 * - [2026-11-25] type=feat - the exits box is "Edge AI 청산": one place for the paper runner and the edge strategy's real sells
 *   (server r006 reads the same keys), shown in paper and edge mode; empty box = the model (paper) / the server default (edge)
 * - [2026-11-25] type=feat - 가상 청산 익절 / 손절 / 보유 시간 boxes beside 가상 매수 실행 (server r001 EDGE_ONLY_TP_PCT /
 *   EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN, empty = the model's label shown as the placeholder; r003 restart, new paper buys only)
 * - [2026-11-25] type=fix - Edge AI exit boxes (user: Backspace did nothing): the boxes were empty and showed the model's value as
 *   the placeholder. They now hold the value as text (stored value, or the model's value standing for a stored 0), an empty box is
 *   not saved and says so, 0 = the model's / server's value
 * - [2026-11-25] type=feat - design (user mock): 매매 방식 is its own card with one tile per kind (icon, name, Switch, exits as
 *   labelled fields ExitField, the rule engine as chips RULE_EXIT_CHIPS, 실행 대상 as option cards), 반등 알림 / 매도 설정 tiles;
 *   line icons (Ico) in every card head, stat tiles and rounded host rows in the rest of the tab (styles.css)
 * - [2026-11-25] type=fix - the tiles of a row have the same height; 반등 알림 narrow / 매도 설정 wide like the mock (user)
 */

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { AUTO_SELL_KEY, AUTO_SELL_KO, AUTO_SELL_MODES, AUTO_SELL_SCOPE_KEY, AUTO_SELL_SCOPE_KO, AUTO_SELL_SCOPES, autoSellOf, autoSellScopeOf, type AutoSellScope, edgeLabelKo, edgeCutText, VWAP_MODE_KEY, VWAP_STEPS, vwapExitNote, VWAP_LIVE_KEY, VWAP_LIVE_ON_WARNING, parseVwapLiveSummary, VWAP_REBOUND_KEY, VWAP_REBOUND_ON_WARNING, VWAP_ENTRY_KINDS, VWAP_ENTRY_KO, VWAP_ENTRY_SHORT, vwapEntryOf, type VwapEntryKind, RULE_BUY_KEY, RULE_VARIANT_KEY, RULE_VARIANTS, RULE_VARIANT_KO, RULE_VARIANT_NOTE, ruleVariantOf, type RuleVariant, TRADE_MODE_KO, tradeModeChanges, tradeModeOf, PAPER_LOG_ONLY_KEY, type AutoSellMode, type EdgeModelInfo, type TradeMode, PAPER_EXIT_KINDS, paperExitInput, edgeExitLearnedText, type PaperExitKind, type PaperExitState, comboLabel, TRADE_KIND_KO, EDGE_LIVE_KEY, EDGE_LIVE_ON_WARNING, edgeLiveExitNote, COMMON_EXIT_NOTE, EDGE_LIVE_LIMIT_KINDS, EDGE_LIVE_LIMIT_KO, EDGE_LIVE_LIMIT_UNIT, edgeLiveSummaryText, parseEdgeLiveSummary, type EdgeLiveLimitKind, type EdgeLiveLimits, closeTextOf, closeChipOf, DAY_CLOSE_KEY, type ControlStrategy, CONTROL_STRATEGY_KO, ADAPTIVE_EXIT_FIELDS, type AdaptiveExitField, type AdaptiveExitState, adaptiveExitInput, adaptiveExitError, adaptiveExitChanges, strategyExitChanges, strategyExtraExitNote, type StrategyLimitsPair, limitRangeFor, strategyLimitInput, strategyLimitChanges, parseRuleLiveSummary, parsePaperSummary, STRATEGY_SELL_KEYS, type StrategySellState } from '../../../shared/paper';
import { useStore } from '../store';
import { useMethodWriteBusy } from '../components/methodWriteLock';
import { VRM_DEFAULTS, VRM_FIELDS, VRM_KEYS, VRM_LAB, VRM_RANGE, VRM_UNIT, vrmChanges, vrmDetailTag, vrmError, vrmInput, vrmPendingFields, vrmPendingNote, vrmSame, vrmShow, vrmTimeKo, type VrmField, type VrmState } from '../../../shared/vrm';
import { useMethodSwitch } from '../components/useMethodSwitch';
import { unitInfos, type UnitInfo, type UnitKey } from '../../../shared/methodUnits';
import { botRunningOf } from '../../../shared/strategy';
import { MethodCards, MethodOption, methodLock } from '../components/MethodCards';
import { VrmBoardCard, useVrmSwitch } from '../components/VrmBoardCard';
import { peek, put } from '../dataCache';
import { pnlKrw } from '../../../shared/fees';
import {
  BOT_ALERT_KINDS,
  BOT_ALERT_KIND_KO,
  normalizeProfitPcts,
  type BotAlertConfig,
  type BotAlertEvent,
  type BotAlertKind,
} from '../../../shared/botAlerts';
import { fmtInt, fmtKrw, pnlClass } from '../lib';
import type { RunMode } from '../../../shared/types';
import {
  emergencyLockChanges,
  runEmergencyStop,
  collectorReasonKo,
  dailyLossGauge,
  botSummary,
  fmtValue,
  historyText,
  lastExitText,
  methodNxtOn,
  methodSessionsOf,
  methodSessionsRunning,
  sameSessions,
  sessionChanges,
  sessionsKo,
  SESSION_HOURS,
  SESSION_KEYS,
  SESSION_KO,
  type MethodSessions,
  type NxtMethod,
  type TradeSession,
  pctHint,
  pendingCount,
  RISK_PROFILES,
  serviceButtons,
  type DoctorReport,
  type HistoryRow,
  type R016Status,
  type RiskProfile,
  type SchemaKey,
} from '../../../shared/control';

const isoShow = (s: string | null | undefined) => (s ? s.replace('T', ' ').slice(0, 19) : '-');
/** "HH:MM:SS" of a server KST string (the date stays in the tooltip) */
const timeOnly = (s: string | null | undefined) => (s ? isoShow(s).slice(11) || '-' : '-');

export const BOT_LABEL: Record<string, string> = {
  unknown: '상태 모름',
  running: '실행 중',
  starting: '시작 중',
  stopping: '정지 중',
  stopped: '정지',
  failed: '실패(정지)',
  external: '서비스 밖에서 실행 중',
};

const BUSY_LABEL: Record<string, string> = {
  start: '실행 중… 서비스가 올라올 때까지 확인합니다',
  stop: '정지 중… r003이 상태를 저장하고 내려갈 때까지 최대 90초 걸릴 수 있습니다',
  restart: '재시작 중… 정지(최대 90초) 후 다시 시작합니다',
};

const ACTION_LABEL: Record<string, string> = {
  set: '설정',
  unset: '기본값',
  reset: '전체 되돌림',
  env: '실행 환경',
  watchlist: '감시목록',
  'service.start': '실행',
  'service.stop': '정지',
  'service.restart': '재시작',
  role: '호스트 역할',
  'collector.start': '틱 수집기 시작',
  'collector.restart': '틱 수집기 재시작',
};

const roleLabel = (r: string | undefined) => (r === 'standby' ? 'standby (매매 안 함)' : 'primary (매매 호스트)');

/**
 * [2026-11-11] What the three risk profiles change (server live_trading/risk_profiles/<name>.json, applied over r001 when r003
 * starts - only keys the live code reads are listed; TAKE_PROFIT_PERCENT / STOP_LOSS_* in those files are legacy and unused).
 * Hard stop (-3.5% after 4 min), ATR stop (1.5 x ATR, never closer than -3.5%), TP1 (+3.0%, 40%) and profit lock are the same in every profile.
 */
const PROFILE_SUMMARY: Record<RiskProfile, string> = {
  conservative: '보수 - 종목당 30만원, 작은 반납에도 빨리 정리',
  neutral: '중립 - 종목당 50만원, 기본값 (현재 실전 기준)',
  aggressive: '공격 - 종목당 70만원, 되돌림을 더 참고 추세를 길게 탐',
};
const PROFILE_ROWS: { k: string; v: Record<RiskProfile, string>; hint?: string }[] = [
  { k: '종목당 주문 금액 상한', v: { conservative: '30만원', neutral: '50만원', aggressive: '70만원' } },
  { k: '익절 후 트레일 (1차 익절 뒤 잔량, 고점 대비)', v: { conservative: '사용 안 함', neutral: '-1.0%', aggressive: '-0.7%' }, hint: 'ENABLE_TP_EXTENSION_TRAILING / TP_EXTENSION_TRAIL_FROM_PEAK' },
  { k: '트레일링 스탑 (고점 대비 반납)', v: { conservative: '-1.2%', neutral: '-1.5%', aggressive: '-2.8%' }, hint: 'TRAILING_STOP_FROM_PEAK' },
  { k: '매수 직후 급락 가드 (0~4분)', v: { conservative: '-3.5% · 25초', neutral: '-3.5% · 60초', aggressive: '-3.5% · 60초' }, hint: 'POST_BUY_BB_DROP_PCT / POST_BUY_DROP_CONFIRM_SECONDS' },
  { k: '본전 실패 가드 (무장 손익 · 반납 · 확인)', v: { conservative: '+0.6% · 0.45% · 20초', neutral: '+1.0% · 0.8% · 60초', aggressive: '+1.2% · 1.0% · 45초' }, hint: 'BREAKEVEN_FAIL_ARM_PNL / GIVEBACK_PCT / CONFIRM_SECONDS' },
  { k: '무추세 청산 (보유 · 고점 미만 · 손익 이하 · 확인)', v: { conservative: '15분 · +0.2% · -0.35% · 60초', neutral: '20분 · +0.3% · -0.45% · 90초', aggressive: '25분 · +0.5% · -0.8% · 120초' }, hint: 'NO_TREND_EXIT_*' },
];

/** "!" next to the profile select: a toggle that shows what each profile changes */
/** children: what stays right beside the "!" (dry-run, user 2026-11-25) - the description panel opens below them on its own line */
function ProfileInfo({ current, children }: { current: RiskProfile; children?: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className={`mini info${open ? ' on' : ''}`} title="프로파일 3개가 무엇을 바꾸는지 보기" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        !
      </button>
      {children}
      {open && (
        <div className="profile-info">
          <ul className="small">
            {RISK_PROFILES.map((p) => (
              <li key={p} className={p === current ? 'cur' : ''}>
                <b>{p}</b> {PROFILE_SUMMARY[p]}
                {p === current && <span className="pill live">선택됨</span>}
              </li>
            ))}
          </ul>
          <table className="grid compact">
            <thead>
              <tr>
                <th>항목</th>
                {RISK_PROFILES.map((p) => (
                  <th key={p} className={p === current ? 'cur' : ''}>
                    {p}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {PROFILE_ROWS.map((r) => (
                <tr key={r.k} className="nohover" title={r.hint || ''}>
                  <td>{r.k}</td>
                  {RISK_PROFILES.map((p) => (
                    <td key={p} className={p === current ? 'cur' : ''}>
                      {r.v[p]}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            모든 프로파일에서 같은 것: 하드스탑 -3.5% (매수 4분 뒤 활성, 10초 확인), ATR 손절 1.5×ATR·최소 -3.5% (4분 뒤, 20초 확인), 1차 익절 +3.0%에 40% (ATR 연동), 이익 잠금 +1.0% 뒤
            -0.4% 반납 시 전량, 당일 청산은 제어 탭의 매도 설정과 매매 시간을 따름 (정규장만 15:20 / 프리 · 애프터면 NXT 가능 종목 19:59:50). 값은 서버 live_trading/risk_profiles/*.json 기준이며 바꾼 프로파일은 다음 실행/재시작부터
            적용됩니다.
          </p>
        </div>
      )}
    </>
  );
}

const HOST_NAME: Record<RunMode, string> = { local: '이 PC', remote: '라즈베리파이' };

/** [2026-11-25] line icons of the card heads / trading tiles (design mock) */
const ICO: Record<string, string> = {
  mode: 'M4 7h10M18 7h2M4 17h4M12 17h8M14 5v4M8 15v4',
  rules: 'M5 7h14M5 12h10M5 17h6',
  edge: 'M12 4l1.8 4.7 4.7 1.8-4.7 1.8L12 17l-1.8-4.7-4.7-1.8 4.7-1.8zM18.5 15.5l.7 1.8 1.8.7-1.8.7-.7 1.8-.7-1.8-1.8-.7 1.8-.7z',
  bell: 'M6 16v-5a6 6 0 0 1 12 0v5l1.5 2h-15zM10 20a2 2 0 0 0 4 0',
  sell: 'M4 8h13M14 5l3 3-3 3M20 16H7M10 13l-3 3 3 3',
  host: 'M4 5h16v6H4zM4 13h16v6H4zM7.5 8h.01M7.5 16h.01',
  bot: 'M3 12h4l2.5-6 4 12 2.5-6H21',
  pending: 'M12 7v5l3 2M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z',
  hist: 'M5 6h14M5 12h14M5 18h9',
};
function Ico({ n }: { n: string }) {
  return (
    <span className="c-ico" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
        <path d={ICO[n] || ''} />
      </svg>
    </span>
  );
}

/**
 * 매매 실행 위치: both hosts as radio rows (role, r003, tick collector). The checked row is the host the [실행] button starts r003
 * on (= settings.runMode / the open connection); checking the other row saves runMode and reconnects (what 설정/연결 > 실행 위치 >
 * [저장 후 연결] did). Role switches, collector start, the other host's r003 stop and the watchlist copy stay under "고급".
 */
function HostPanel() {
  const control = useStore((s) => s.control);
  const status = useStore((s) => s.status);
  const settings = useStore((s) => s.settings);
  const bumpHistory = useStore((s) => s.bumpHistory);
  const connected = status.conn === 'connected';
  const mode: RunMode = (connected && status.mode) || settings?.runMode || 'remote';
  const peerKind: RunMode = mode === 'local' ? 'remote' : 'local';
  const self = connected ? control.status : null;
  // (Codex 15th re-review) this host's bot as the other screens read it
  const selfRun = connected ? botRunningOf(control) : null;
  // [2026-11-18] last answers (dataCache) shown at once when the tab is opened again, then refreshed
  const [peer, setPeer] = useState<R016Status | null>(() => peek<R016Status>('control:peer') || null);
  // [2026-12-13] (Codex 35th re-review) the other host's connection that status was read on - the role buttons act only there
  const [peerSid, setPeerSid] = useState<string | undefined>(() => peek<string>('control:peerSid') || undefined);
  const [peerErr, setPeerErr] = useState('');
  const [busy, setBusy] = useState(false);
  const [switching, setSwitching] = useState(false);
  const [msg, setMsg] = useState('');
  const ctlBusy = !!control.busy;

  const peerSeq = useRef(0); // [2026-12-13] (Codex 37th re-review) the latest other-host read (a disconnect / mode change drops older)
  const loadPeer = async () => {
    const my = ++peerSeq.current;
    setBusy(true);
    setPeerErr('');
    const r = await window.api.peerStatus();
    if (my !== peerSeq.current) return; // (Codex 38th re-review) a newer read / the disconnect owns the busy flag now
    setBusy(false);
    if (r.ok && r.data) {
      setPeer(put('control:peer', r.data));
      setPeerSid(put('control:peerSid', r.sid || '') || undefined);
    }
    else {
      setPeer(null);
      setPeerSid(put('control:peerSid', '') || undefined); // (Codex 36th re-review) the status and its connection as one pair
      setPeerErr(r.notConfigured ? `설정되지 않음 (${r.error})` : `상태 확인 실패: ${r.error}`);
    }
  };
  // (Codex 38th re-review) the connection / mode the shown other-host status belongs to: on a change the old one is cleared
  // before the new read (not on mount - the cached answer is shown at once there)
  const peerKey = useRef(`${connected}|${mode}`);
  const peerEpoch = useRef(0); // (Codex 39th re-review) +1 on each connection / mode change
  // (Codex 40th re-review) the view closed (another tab): an action / read still running applies nothing and reads nothing again
  useEffect(
    () => () => {
      peerEpoch.current++;
      peerSeq.current++;
    },
    [],
  );
  useEffect(() => {
    const key = `${connected}|${mode}`;
    const changed = key !== peerKey.current;
    peerKey.current = key;
    if (changed) {
      peerEpoch.current++;
      setPeer(null);
      setPeerSid(put('control:peerSid', '') || undefined);
    }
    if (connected) void loadPeer();
    else {
      peerSeq.current++;
      setBusy(false);
      setPeer(null);
      setPeerSid(undefined);
      setPeerErr('');
    }
  }, [connected, mode]); // eslint-disable-line react-hooks/exhaustive-deps

  /** make `kind` the host that [실행] starts r003 on: save runMode, then connect (the view, the control and the scheduler follow) */
  const switchTo = async (kind: RunMode) => {
    if (!settings || switching) return;
    setSwitching(true);
    setMsg(kind === mode ? `${HOST_NAME[kind]}에 연결 중…` : `실행 위치를 ${HOST_NAME[kind]}로 바꾸는 중…`);
    const s = await window.api.saveSettings({ ...settings, runMode: kind });
    if (!s.ok) {
      setMsg(`실패: ${s.error}`);
      setSwitching(false);
      return;
    }
    useStore.setState({ settings: s.settings });
    const r = await window.api.connect();
    setSwitching(false);
    setMsg(r.ok ? `이제 [실행]은 ${HOST_NAME[kind]}에서 r003을 시작합니다.` : `${HOST_NAME[kind]} 연결 실패: ${r.error} - 설정/연결 탭에서 ${HOST_NAME[kind]} 연결 정보를 확인하세요.`);
  };

  const act = async <R extends { ok: boolean; error?: string; cancelled?: boolean }>(fn: () => Promise<R>, okMsg: string | ((r: R) => string), reloadPeer = true) => {
    setBusy(true);
    setMsg('');
    const epoch = peerEpoch.current;
    const r = await fn();
    setBusy(false);
    if (r.cancelled) return;
    setMsg(r.ok ? (typeof okMsg === 'function' ? okMsg(r) : okMsg) : `실패: ${r.error}`);
    bumpHistory();
    // (Codex 39th re-review) the connection / mode changed meanwhile: no other-host read (it could open a link the user closed);
    // the change itself reads it again when connected
    if (reloadPeer && epoch === peerEpoch.current) await loadPeer();
  };
  const restartCollector = async () => {
    setMsg('틱 수집기 재시작 중…');
    const res = await window.api.ctlCollectorRestart();
    const d = res.data || {};
    setMsg(res.ok ? (d.restarted ? `틱 수집기를 현재 감시목록으로 다시 시작했습니다 (pid ${d.pid})` : `틱 수집기를 멈췄습니다${d.window ? ` - 다시 시작 안 함: ${d.window}` : ''}`) : `실패: ${res.error}`);
  };
  const startCollector = async () => {
    setMsg('틱 수집기 시작 중…');
    const res = await window.api.ctlCollectorStart(false);
    const d = res.data as { already_running?: boolean; pid?: number } | undefined;
    setMsg(res.ok ? (d?.already_running ? `이미 실행 중 (pid ${d.pid})` : `시작했습니다 (pid ${d?.pid})`) : `실패: ${collectorReasonKo(res.error)}`);
  };

  const selfRole = self?.host?.role?.role;
  const peerRole = peer?.host?.role?.role;
  const peerName = HOST_NAME[peerKind];
  const anyBusy = busy || switching || ctlBusy;

  const row = (kind: RunMode) => {
    const selected = kind === mode;
    const st = selected ? self : peer;
    const role = st?.host?.role?.role;
    const s = botSummary(st);
    const hostText = st?.host ? st.host.hostname : kind === 'local' ? 'Windows' : 'Linux · SSH';
    const coll = st?.collector;
    return (
      <label key={kind} className={`host-row${selected ? ' sel' : ''}`} title={selected ? '[실행]을 누르면 이 호스트에서 r003이 시작됩니다' : `실행 위치를 ${HOST_NAME[kind]}로 바꿉니다 (설정 저장 후 다시 연결)`}>
        <input type="radio" name="run-host" checked={selected} disabled={anyBusy} onChange={() => void switchTo(kind)} />
        <span className="hn">
          {HOST_NAME[kind]}
          <span>{hostText}</span>
        </span>
        <span className={role === 'standby' ? 'muted' : ''} title={st?.host?.role?.set ? `${st.host.role.by || ''} ${st.host.role.at || ''} ${st.host.role.note || ''}` : st?.host ? '역할 파일 없음 = primary' : ''}>
          {st?.host ? (role === 'standby' ? 'standby' : 'primary') : st ? '이전 버전 (git pull 필요)' : '-'}
        </span>
        <span>
          {st ? (
            <span className={`bot bot-${s}`}>
              <i className="dot" />
              {BOT_LABEL[s]}
            </span>
          ) : (
            <span className="muted small">{selected ? (connected ? '상태 확인 중…' : '연결 안 됨') : peerErr || '확인 안 됨'}</span>
          )}
        </span>
        <span className="muted small">
          {st && (
            <>
              틱 수집기 {coll?.running ? `실행 중${coll.symbols ? ` (${coll.symbols}종목)` : ''}` : '정지'}
              {coll?.running && !!coll.missing?.length && (
                <>
                  {' '}
                  <span className="warn-text" title={`수집기가 시작된 뒤 감시목록에 들어온 종목 - 틱 파일이 없어 1분봉 트리거가 평가되지 않습니다: ${coll.missing.join(', ')}`}>
                    구독 누락 {coll.missing.length}종목
                  </span>{' '}
                  {selected && (
                    <button className="mini" disabled={anyBusy || !connected} onClick={(e) => (e.preventDefault(), void restartCollector())}>
                      수집기 재시작
                    </button>
                  )}
                </>
              )}
              {coll?.running && !!coll.over_cap?.length && (
                <span title={`KIS 웹소켓은 한 세션에 40종목까지 - 감시목록 41번째부터는 틱을 받지 않습니다 (그 종목은 틱 트리거 없이 1분봉 조건으로 판단, Edge AI · VWAP 은 1분봉만 씀): ${coll.over_cap.join(', ')}`}>
                  {' '}· 한도 밖 {coll.over_cap.length}종목
                </span>
              )}
            </>
          )}
        </span>
      </label>
    );
  };

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <Ico n="host" />
          <span className="title">매매 실행 위치</span>
          <span className="sub">r003은 계좌당 한 호스트에서만 실행됩니다</span>
        </div>
        <div className="card-actions">
          {!connected && (
            <button className="primary" disabled={switching} onClick={() => void switchTo(mode)}>
              {HOST_NAME[mode]}에 연결
            </button>
          )}
          <button disabled={anyBusy || !connected} onClick={() => void loadPeer()}>
            {peerName} 상태 확인
          </button>
        </div>
      </div>
      <div className="host-rows">
        {row('local')}
        {row('remote')}
      </div>
      {(msg || busy || switching) && (
        <div className="card-row">
          {(busy || switching) && <i className="spinner" />}
          {msg && <span className={/실패/.test(msg) ? 'err-text small' : 'muted small'}>{msg}</span>}
        </div>
      )}
      <details className="adv card-adv">
        <summary>고급: 역할 바꾸기 · 틱 수집기 · {peerName} r003 정지 · 감시목록 복사</summary>
        <p className="muted small">
          [실행]은 시작 전에 {peerName}를 확인해 r003이 돌고 있으면 거부하고, primary 이면 standby 로 바꾼 뒤 {HOST_NAME[mode]}를 primary 로 해서 시작합니다 (standby 호스트는
          r003 시작을 거부하고 틱 수집기 cron 을 띄우지 않습니다). 아래 버튼은 그 역할을 손으로 바꿀 때만 씁니다.
        </p>
        <div className="actions">
          <span className="muted small">{HOST_NAME[mode]}:</span>
          {selfRole === 'standby' ? (
            <button className="mini" disabled={anyBusy || !connected} onClick={() => void act(() => window.api.ctlRole('primary'), `${HOST_NAME[mode]}를 primary 로 바꿨습니다.`, false)}>
              primary 로
            </button>
          ) : (
            <button
              className="mini"
              disabled={anyBusy || !connected || !self?.host || selfRun === true}
              title={selfRun === true ? 'r003 실행 중에는 standby 로 바꿀 수 없습니다' : ''}
              onClick={() => void act(() => window.api.ctlRole('standby'), `${HOST_NAME[mode]}를 standby 로 바꿨습니다.`, false)}
            >
              standby 로
            </button>
          )}
          {mode === 'local' && !self?.collector?.running && (
            <button className="mini" disabled={anyBusy || !connected || selfRole === 'standby'} onClick={() => void startCollector()}>
              틱 수집기 시작
            </button>
          )}
          <span className="muted small">{peerName}:</span>
          <button className="mini" disabled={anyBusy || !peer || peer.running === false} onClick={() => void act(() => window.api.peerStop(), (r) => (r.stopUnconfirmed ? `${peerName} r003 정지 요청은 보냈지만 상태로 정지를 확인하지 못했습니다 - 상태를 다시 확인하세요.` : `${peerName} r003 을 정지했습니다 (정지 확인).`))}>
            r003 정지
          </button>
          <button className="mini" disabled={anyBusy || !connected || !peer?.host || !peerSid || peerRole === 'standby' || peer.running !== false} onClick={() => void act(() => window.api.peerRole('standby', peerSid), `${peerName}를 standby 로 바꿨습니다.`)}>
            standby 로
          </button>
          <button className="mini" disabled={anyBusy || !connected || !peer?.host || !peerSid || peerRole !== 'standby'} onClick={() => void act(() => window.api.peerRole('primary', peerSid), `${peerName}를 primary 로 바꿨습니다.`)}>
            primary 로
          </button>
          <button className="mini" disabled={anyBusy || !peer} onClick={() => void act(() => window.api.peerSyncWatchlist(), `감시목록을 ${peerName}로 보냈습니다.`)}>
            감시목록 보내기 →
          </button>
        </div>
        <p className="muted small">
          노트북을 못 쓰는 날: 라즈베리파이 줄을 고른 뒤 [라즈베리파이에서 실행]. 노트북이 켜져 있으면 자동으로 standby 가 됩니다. 장 마감 후 자동 작업이 끝나면 새 감시목록이
          라즈베리파이로도 복사됩니다 (설정).
        </p>
      </details>
    </section>
  );
}

interface KisTelemetrySnap {
  mode: string | null;
  env: string;
  rest: {
    env: string;
    calls: number;
    callsByApi: Record<string, number>;
    rateLimitHits: number;
    authReissues: number;
    errors: number;
    lastError: string;
    tokenExpiresAt?: number;
  } | null;
  ws: {
    status: string;
    subs: number;
    maxSubs: number;
    drops: number;
    reconnects: number;
    paused: boolean;
  } | null;
}

interface LossCfg {
  enabled: boolean;
  limitKrw: number;
  includeUnrealized: boolean;
}

interface HtsAlertBridge {
  botAlertConfig?: () => Promise<BotAlertConfig>;
  botAlertSave?: (cfg: BotAlertConfig) => Promise<BotAlertConfig>;
  botAlertHistory?: () => Promise<BotAlertEvent[]>;
  botAlertHistoryClear?: () => Promise<BotAlertEvent[]>;
  botAlertTest?: () => Promise<{ ok: boolean; error?: string }>;
  botAlertLossCfg?: (enabled: boolean, limitKrw: number) => void;
}
const getHtsAlerts = (): HtsAlertBridge | undefined =>
  (window as unknown as { hts?: HtsAlertBridge }).hts;

export function ControlView() {
  const control = useStore((s) => s.control);
  const busy = !!control.busy;
  const snap = useStore((s) => s.snapshot);
  const quotes = useStore((s) => s.quotes);
  const feesIncluded = useStore((s) => s.feesIncluded);
  const openResults = useStore((s) => s.openResults);
  const openMethod = useStore((s) => s.openMethod);
  const connected = useStore((s) => s.status.conn === 'connected');
  const isLocal = useStore((s) => s.status.mode === 'local');
  const historyRev = useStore((s) => s.historyRev);
  const bumpHistory = useStore((s) => s.bumpHistory);
  // [2026-11-27] rule-trade card "세부 설정": its own window (window event 'rule-settings' - a dialog here, an MDI window in AutoBotHtsH)
  const condDoc = useStore((s) => s.conditions);
  const st = control.status;
  // [2026-12-13] (Codex 14th re-review) one reading of the bot for the whole tab (the cards, the locks, the notes, the buttons):
  // botRunningOf - a status without its running field beside reported running values is the running bot's
  const botRun = botRunningOf(control);
  const [mode, setMode] = useState<{ dryRun: boolean; profile: RiskProfile } | null>(null);
  const [history, setHistory] = useState<HistoryRow[]>(() => peek<HistoryRow[]>('control:history') || []);
  const [histErr, setHistErr] = useState('');
  const [overrides, setOverrides] = useState<SchemaKey[]>(() => peek<SchemaKey[]>('control:overrides') || []);
  const [lossCfg, setLossCfg] = useState<LossCfg | null>(() => peek<LossCfg>('control:lossCfg') || null);
  const [doctor, setDoctor] = useState<{ ok: boolean; data?: DoctorReport | null; error?: string } | null>(null);
  const [docBusy, setDocBusy] = useState(false);
  const [kisTel, setKisTel] = useState<KisTelemetrySnap | null>(null);
  const [alertCfg, setAlertCfg] = useState<BotAlertConfig | null>(null);
  const [alertHist, setAlertHist] = useState<BotAlertEvent[]>([]);
  const [alertNote, setAlertNote] = useState('');
  const [alertBusy, setAlertBusy] = useState(false);
  const [msg, setMsg] = useState('');

  // form follows the server until the user changes it
  const dryRun = mode?.dryRun ?? st?.dry_run ?? false;
  const paper = control.paper;
  const strategy = control.strategy;
  const tradeMode = tradeModeOf(strategy?.effective, paper?.effective);
  const runningMode = tradeModeOf(strategy?.running ?? strategy?.effective, paper?.running ?? paper?.effective);
  const modePending = !!strategy && strategy.running !== null && (strategy.pending || !!paper?.pending || runningMode !== tradeMode);
  const [modeBusy, setModeBusy] = useState(false);
  // (Codex VRM live review 52) a VRM / VWAP switch write (shared lock): the method switches wait for it
  const methodWriting = useMethodWriteBusy();
  const setTradeMode = async (next: TradeMode) => {
    const changes = tradeModeChanges(next);
    if (!changes || next === tradeMode) return;
    if (
      next === 'edge' &&
      !window.confirm(
        'Edge AI 방식은 모델 신호만으로 실제 주문을 냅니다.\n\n' +
          '과거 검증(2026-08-14~11-11, 58일)에서는 모든 확률 기준에서 거래당 -0.43 ~ -0.58% 손실이었습니다.\n' +
          '매도는 +2.0% 익절 / -1.7% 손절 / 60분 경과로 고정됩니다. 일일 손실 한도와 동시 보유 상한은 그대로 적용됩니다.\n\n' +
          'r003 재시작 후부터 적용됩니다. 바꿀까요?',
      )
    )
      return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet(changes, { quick: true });
      if (!r.ok) window.alert(`매매 방식을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setModeBusy(false);
    }
  };
  // [2026-11-25] 매매 방식 = any combination of 규칙 매매 (server RULE_BUY_ENABLED) / Edge AI 가상 매매 (EDGE_ONLY_MODE paper) /
  // 반등 알림 (AutoBotHtsH app setting; AutoBotH has no rebound watcher). TRADING_STRATEGY_MODE is not touched by the checkboxes
  const ruleBuy = control.ruleBuy;
  const rulePaperMode = control.rulePaperMode;
  const normalMode = !strategy || tradeMode === 'rules' || tradeMode === 'rules+paper'; // not read yet: the (disabled) checkboxes
  const rulesOn = ruleBuy ? ruleBuy.effective === 'true' : true;
  const rulePaperOn = rulePaperMode?.effective === 'paper';
  const rulePaperRunning = rulePaperMode ? (rulePaperMode.running ?? rulePaperMode.effective) === 'paper' : false;
  const rulePaperPending = !!rulePaperMode && rulePaperMode.running !== null && (rulePaperMode.pending || rulePaperRunning !== rulePaperOn);
  const ruleAnyOn = rulesOn || rulePaperOn;
  // [2026-11-27] VWAP trade (server VWAP_TRADE_MODE off / paper, r029) - the fourth kind beside rules / Edge AI / rebound
  const vwapMode = control.vwapMode;
  const vwapOn = vwapMode?.effective === 'paper';
  const vwapPending = !!vwapMode && vwapMode.running !== null && (vwapMode.pending || vwapMode.running !== vwapMode.effective);
  // [2026-11-27] VWAP trade live orders (server VWAP_TRADE_LIVE_ORDERS; off with the VWAP trade itself)
  const vwapLive = control.vwapLive;
  const vwapLiveOn = vwapOn && vwapLive?.effective === 'true';
  const vwapLiveRunning = (vwapLive?.running ?? vwapLive?.effective) === 'true';
  const vwapLivePending = !!vwapLive && vwapLive.running !== null && (vwapLive.pending || vwapLive.running !== vwapLive.effective);
  const vwapLimits = control.vwapLiveLimits;
  const vwapSummary = parseVwapLiveSummary(st);
  // [2026-12-19] (user "앱에서 설정할 수 있는 메뉴") VWAP 매수 방식: 추세 / 저점 반등 (server VWAP_REBOUND_ENTRY, r003 재시작 후 적용)
  const vwapRebound = control.vwapRebound;
  const vwapEntryNow = vwapEntryOf(vwapRebound?.effective);
  const vwapEntryPending = !!vwapRebound && vwapRebound.running !== null && (vwapRebound.pending || vwapEntryOf(vwapRebound.running) !== vwapEntryNow);
  const setVwapEntry = async (next: VwapEntryKind) => {
    if (next === vwapEntryNow || !vwapRebound) return;
    if (next === 'rebound' && !window.confirm(VWAP_REBOUND_ON_WARNING)) return;
    if (next === 'trend' && !window.confirm('VWAP 매매의 매수 방식을 추세 매수 (VWAP 위)로 되돌립니다. r003 재시작 후 적용됩니다. 바꿀까요?')) return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [VWAP_REBOUND_KEY]: next === 'rebound' }, { quick: true });
      const rej = r.data?.rejected?.[VWAP_REBOUND_KEY];
      if (!r.ok || rej) window.alert(`VWAP 매수 방식을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
      else bumpHistory();
    } finally {
      setModeBusy(false);
    }
  };
  // [2026-11-27] rule strategy variant: normal / extended (server RULE_TRADE_VARIANT, applied after an r003 restart)
  const ruleVariant = control.ruleVariant;
  const variantNow = ruleVariantOf(ruleVariant?.effective);
  const variantPending = !!ruleVariant && ruleVariant.running !== null && (ruleVariant.pending || ruleVariantOf(ruleVariant.running) !== variantNow);
  const setVariant = async (next: RuleVariant) => {
    if (next === variantNow || !ruleVariant) return;
    if (next === 'extended' && !window.confirm(`규칙 매매를 Extended 로 바꿉니다.\n\n${RULE_VARIANT_NOTE.extended}.\n\n백테스트 초기값이며 수익성이 검증된 값이 아닙니다. r003 재시작 후 적용됩니다. 바꿀까요?`)) return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [RULE_VARIANT_KEY]: next }, { quick: true });
      const rej = r.data?.rejected?.[RULE_VARIANT_KEY];
      if (!r.ok || rej) window.alert(`규칙 매매 변형을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
      else bumpHistory();
    } finally {
      setModeBusy(false);
    }
  };
  const rulesRunning = ruleBuy ? (ruleBuy.running ?? ruleBuy.effective) === 'true' : true;
  const rulesPending = !!ruleBuy && ruleBuy.running !== null && (ruleBuy.pending || rulesRunning !== rulesOn);
  const paperOn = tradeMode === 'rules+paper';
  const paperRunning = runningMode === 'rules+paper';
  const kinds: ('rules' | 'paper')[] = ['rules', 'paper'];
  const comboNow = { rules: rulesOn, paper: paperOn };
  const comboRunning = { rules: rulesRunning, paper: paperRunning };
  /** the server runs another strategy (edge = Edge AI real orders, basic): back to the rule-based strategy */
  const toNormal = async () => {
    if (
      !window.confirm(
        `서버 매매 방식(${strategy?.effective || '-'})을 규칙 매매 방식(normal)으로 바꿉니다.\n\n` +
          '이미 보유한 종목의 매도 규칙도 규칙 매매 방식으로 바뀝니다. Edge AI 가상 매매는 꺼진 상태로 시작합니다.\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?',
      )
    )
      return;
    await setTradeMode('rules');
  };
  // [2026-11-12] the Edge AI model in use (current_meta.json of the connected host), re-read every minute like the bot does
  const [edgeModel, setEdgeModel] = useState<EdgeModelInfo | null | undefined>(() => peek<EdgeModelInfo | null>('control:edge'));
  useEffect(() => {
    if (!connected) return setEdgeModel(undefined);
    let alive = true;
    const load = () =>
      void window.api.getEdgeModel().then((r) => {
        if (r.ok) put('control:edge', r.model);
        if (alive) setEdgeModel(r.ok ? r.model : peek<EdgeModelInfo | null>('control:edge'));
      });
    load();
    const id = window.setInterval(load, 60000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [connected, isLocal]);
  // [2026-11-27] the method on / off handlers live in useMethodSwitch (shared with the method board, MethodView)
  const { has, setRuleMode, setUnit } = useMethodSwitch({ setBusy: setModeBusy, edgeModel });
  // [2026-11-29] the six units: what is stored (the switch) and what the running bot does (the state line)
  const units = useMemo(() => unitInfos(control, botRunningOf(control), { dryRun: !!st?.dry_run }), [control, st]);
  // [2026-12-02] (user 2026-12-02) every method on / off switch of this tab is usable only while r003 is stopped
  const methodLocked = !!methodLock(botRun);
  // [2026-11-29] 매매 시간: orders in the NXT sessions too (ENABLE_NXT_TRADING, needs the monitoring hours ENABLE_NXT_SESSION)
  // [2026-12-04] (user 2026-12-04) per method (RULE_ / EDGE_ / VWAP_NXT_TRADING) - the top row applies one choice to all three
  const nxt = control.nxt;
  const hoursOf = (m: NxtMethod) => methodNxtOn(nxt, m); // the stored 애프터 (the close texts of the exit dialogs)
  // [2026-12-09] (user 2026-12-09) 매매 시간 = 프리 | 정규장 | 애프터 each, per method. 개별 / 일괄, the sessions and 당일 청산 are edited
  // as a draft; 적용 (enabled with a red frame only while the draft differs from what is stored) stores them in one r016 set
  const storedSessions = useMemo(
    () => Object.fromEntries(HOURS_METHODS.map((m) => [m, methodSessionsOf(nxt, m)])) as Record<NxtMethod, MethodSessions>,
    [nxt],
  );
  const sessionsSame = (all: Record<NxtMethod, MethodSessions>) => HOURS_METHODS.every((m) => sameSessions(all[m], all[HOURS_METHODS[0]]));
  const hoursRunningOf = (m: NxtMethod) => (nxt && botRun === true ? methodSessionsRunning(nxt, m) : null);
  const hoursPendingOf = (m: NxtMethod) => {
    const r = hoursRunningOf(m);
    return r !== null && !sameSessions(r, storedSessions[m]);
  };
  const hoursPending = HOURS_METHODS.some(hoursPendingOf);
  // [2026-12-04] (user 2026-12-04) 매매 시간 개별 / 일괄: 일괄 = the top row sets all three (card rows off), 개별 = each card (top row off).
  // A view choice only (kept in localStorage); with no choice yet it follows the stored values (they differ -> 개별)
  const [hoursModePick, setHoursModePick] = useState<'bulk' | 'each' | null>(() => {
    const v = localStorage.getItem('ctl.hoursMode');
    return v === 'bulk' || v === 'each' ? v : null;
  });
  const storedMode: 'bulk' | 'each' = hoursModePick ?? (sessionsSame(storedSessions) ? 'bulk' : 'each');
  // [2026-12-03] (user 2026-12-03) 당일 청산 (server DAY_CLOSE_ENABLED): with 매매 시간 it decides when / whether holdings close for the day
  const dayCloseSt = control.dayClose;
  const dayCloseOn = dayCloseSt ? dayCloseSt.effective !== 'false' : true;
  const [hoursDraft, setHoursDraft] = useState<HoursDraft | null>(null);
  const view: HoursDraft = hoursDraft ?? { mode: storedMode, sessions: storedSessions };
  const hoursMode = view.mode;
  const sessChanged = !!hoursDraft && HOURS_METHODS.some((m) => !sameSessions(hoursDraft.sessions[m], storedSessions[m]));
  const modeChanged = !!hoursDraft && hoursDraft.mode !== storedMode;
  const hoursDirty = sessChanged || modeChanged;
  const editHours = (fn: (d: HoursDraft) => HoursDraft) => setHoursDraft(fn(view));
  const viewSame = sessionsSame(view.sessions);
  // [2026-12-04 Codex] the methods differ: each one's close time
  const closeTextWith = (sessions: Record<NxtMethod, MethodSessions>, dayOn: boolean) =>
    sessionsSame(sessions) || !dayOn
      ? closeTextOf(HOURS_METHODS.some((m) => sessions[m].after), dayOn)
      : `당일 청산 - ${HOURS_METHODS.map((m) => `${METHOD_HOURS_KO[m]} ${closeChipOf(sessions[m].after, true)}`).join(' · ')}`;
  /** a server without the 프리 / 정규장 keys (older code): those buttons are off */
  const sessKnown = (k: TradeSession) => (k === 'after' ? !!nxt : k === 'pre' ? !!nxt?.pre : !!nxt?.regular);
  const toggleBulk = (k: TradeSession) =>
    editHours((d) => {
      const allOn = HOURS_METHODS.every((m) => d.sessions[m][k]);
      return { ...d, sessions: Object.fromEntries(HOURS_METHODS.map((m) => [m, { ...d.sessions[m], [k]: !allOn }])) as Record<NxtMethod, MethodSessions> };
    });
  const toggleMethod = (m: NxtMethod, k: TradeSession) => editHours((d) => ({ ...d, sessions: { ...d.sessions, [m]: { ...d.sessions[m], [k]: !d.sessions[m][k] } } }));
  /** the top row: true = every method on, false = none, null = the methods differ */
  const bulkValue = (k: TradeSession): boolean | null => {
    const vals = HOURS_METHODS.map((m) => view.sessions[m][k]);
    return vals.every(Boolean) ? true : vals.some(Boolean) ? null : false;
  };
  const sessionButtons = (value: (k: TradeSession) => boolean | null, disabled: boolean, onToggle: (k: TradeSession) => void, cls: string, scope: string) => (
    <span className={`seg tm-sess-seg${cls}`}>
      {SESSION_KEYS.map((k) => {
        const v = value(k);
        return (
          <button
            key={k}
            type="button"
            className={v === true ? 'on' : v === null ? 'mixed' : ''}
            aria-pressed={v === null ? 'mixed' : v}
            disabled={disabled || !sessKnown(k)}
            title={
              !sessKnown(k)
                ? '서버가 이 설정(프리 / 정규장 따로)을 모릅니다 - 서버 코드 갱신 후 바꿀 수 있습니다'
                : `${scope} ${SESSION_KO[k]} ${SESSION_HOURS[k]} ${v === null ? '(방식마다 다름) ' : ''}- 누르면 ${v === true ? '끄기' : '켜기'}. ${SESSION_NOTE[k]}`
            }
            onClick={() => onToggle(k)}
          >
            {SESSION_KO[k]}
          </button>
        );
      })}
    </span>
  );
  const applyHours = async () => {
    if (!hoursDraft || !hoursDirty) return;
    if (sessChanged && (!nxt || !nxt.methods)) {
      return void window.alert('서버가 방식별 매매 시간 설정(RULE_ / EDGE_ / VWAP_NXT_TRADING)을 모릅니다. 서버 코드 갱신 후 바꿀 수 있습니다.');
    }
    const lines: string[] = [];
    if (modeChanged) lines.push(`보기: ${HOURS_MODE_KO[storedMode]} -> ${HOURS_MODE_KO[hoursDraft.mode]} (화면 선택 - 서버 설정은 그대로)`);
    for (const m of HOURS_METHODS) {
      if (!sameSessions(hoursDraft.sessions[m], storedSessions[m])) lines.push(`${METHOD_HOURS_KO[m]}: ${sessionsKo(storedSessions[m])} -> ${sessionsKo(hoursDraft.sessions[m])}`);
    }
    const notes: string[] = [];
    if (sessChanged) {
      if (HOURS_METHODS.some((m) => !hoursDraft.sessions[m].regular)) notes.push('정규장을 끈 방식은 정규장에 새로 사지 않습니다 (실제 · 가상). 보유분의 손절 · 익절 · 시간 청산과 당일 청산은 계속합니다.');
      if (HOURS_METHODS.some((m) => !hoursDraft.sessions[m].pre && !hoursDraft.sessions[m].after)) notes.push('프리 · 애프터를 모두 끈 방식은 NXT 시간에 주문하지 않습니다 (정규장 밖에서는 손절도 나가지 않음).');
      if (HOURS_METHODS.some((m) => hoursDraft.sessions[m].pre || hoursDraft.sessions[m].after)) notes.push('규칙 매매와 Edge AI 의 실제 신규 매수는 정규장에서만 합니다 (NXT 시간은 보유분 매도 · 청산, Edge AI 는 가상 판정).');
      if (nxt && !nxt.effective && HOURS_METHODS.some((m) => hoursDraft.sessions[m].pre || hoursDraft.sessions[m].after)) notes.push('모니터링 시간도 08:00~20:00 으로 함께 바뀝니다 (틱 수집기 · 장 마감 작업 시각이 따라갑니다).');
    }
    const server = sessChanged;
    if (!window.confirm(`매매 시간 적용\n\n${lines.join('\n')}${notes.length ? `\n\n${notes.join('\n')}` : ''}${server ? '\n\nr003 재시작 후부터 적용됩니다.' : ''}\n\n적용할까요?`)) return;
    if (server) {
      const changes: Record<string, boolean> = {};
      if (sessChanged && nxt) Object.assign(changes, sessionChanges(nxt, hoursDraft.sessions));
      setModeBusy(true);
      try {
        const r = await window.api.ctlSet(changes, { quick: true }); // [2026-12-01] NXT is in the quick re-read
        const rej = Object.values(r.data?.rejected || {})[0];
        if (!r.ok || rej) return void window.alert(`매매 시간을 적용하지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
        bumpHistory();
      } finally {
        setModeBusy(false);
      }
    }
    if (modeChanged || hoursModePick === null) {
      setHoursModePick(hoursDraft.mode);
      localStorage.setItem('ctl.hoursMode', hoursDraft.mode);
    }
    setHoursDraft(null);
  };
  const ruleLimits = control.strategyLimits?.rule;
  const edgeLimitPair = control.strategyLimits?.edge ?? (control.edgeLiveLimits ? { live: control.edgeLiveLimits, paper: null } : undefined);
  const vwapLimitPair = control.strategyLimits?.vwap ?? (vwapLimits ? { live: vwapLimits, paper: null } : undefined);
  const ruleLiveSummary = parseRuleLiveSummary(st);
  const rulePaperSummary = parsePaperSummary(st, 'rule');
  const edgePaperSummary = parsePaperSummary(st, 'edge');
  const vwapPaperSummary = parsePaperSummary(st, 'vwap');
  const sellStateOf = (s: ControlStrategy): StrategySellState => {
    const ss = control.strategySell?.[s];
    return { mode: ss?.mode ?? control.autoSell ?? null, scope: ss?.scope ?? control.autoSellScope ?? null, dayClose: ss?.dayClose ?? control.dayClose ?? null };
  };
  const sellModeVal = (s: ControlStrategy): AutoSellMode => autoSellOf(sellStateOf(s).mode?.effective);
  const dayCloseVal = (s: ControlStrategy): boolean => {
    const dc = sellStateOf(s).dayClose;
    return dc ? dc.effective !== 'false' : true;
  };
  const hasPerStrategySell = !!control.strategySell?.edge?.mode && !!control.strategySell?.vwap?.mode;
  const hoursRow = (m: NxtMethod) => {
    const s = view.sessions[m];
    const dcOn = dayCloseVal(m);
    const chip = closeChipOf(s.after, dcOn);
    const run = hoursRunningOf(m);
    const off = busy || !connected || modeBusy || !nxt || hoursMode === 'bulk';
    const changed = !!hoursDraft && !sameSessions(s, storedSessions[m]);
    const hours = SESSION_KEYS.filter((k) => s[k]).map((k) => SESSION_HOURS[k]).join(' · ') || '매매 안 함';
    return (
      <div className={`tm-sec${hoursMode === 'bulk' ? ' tm-hours-bulk' : ''}`}>
        <div className="tm-lab">
          매매 시간{' '}
          <i>
            {hours} · {chip === '안 함' ? '당일 청산 안 함' : `당일 청산 ${chip}`}
            {(m === 'edge' || m === 'rule') && (s.pre || s.after) ? ' · 실제 신규 매수는 정규장만' : ''}
            {!s.regular ? ' · 정규장 신규 매수 안 함 (보유분 청산은 계속)' : ''}
            {hoursMode === 'bulk' ? ' · 일괄 설정 중 (위 매매 시간에서 "개별" 을 고르면 바꿀 수 있습니다)' : ''}
          </i>
        </div>
        <div className="tm-hours-line">
          {sessionButtons((k) => s[k], off, (k) => toggleMethod(m, k), ' tm-hours-seg', METHOD_HOURS_KO[m])}
          {changed && <span className="badge-warn">위 "적용" 을 눌러야 저장됩니다</span>}
          {run !== null && !sameSessions(run, storedSessions[m]) && <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {sessionsKo(run)})</span>}
        </div>
      </div>
    );
  };
  // [2026-11-23] EDGE_ONLY_LOG_ONLY (user 2026-11-23: paper trading that is on should paper-buy): the checkbox beside 매매 방식
  // switches the new paper buys on / off; off = candidates are recorded only (the server default since 2026-11-20)
  const logOnly = control.paperLogOnly;
  const paperBuys = logOnly ? logOnly.effective !== 'true' : false;
  const paperBuysRunning = logOnly ? (logOnly.running ?? logOnly.effective) !== 'true' : false;
  const paperBuysPending = !!logOnly && logOnly.running !== null && (logOnly.pending || paperBuysRunning !== paperBuys);
  const setPaperBuys = async (on: boolean) => {
    const text = on
      ? 'Edge AI 신호가 뜨면 가상 매수 / 가상 청산을 기록합니다 (실제 주문 없음).'
      : '신규 가상 매수를 하지 않고, 신호가 뜬 봉을 후보로만 기록합니다. 이미 있는 가상 보유는 그대로 청산됩니다.';
    if (!window.confirm(`가상 매수 실행: ${on ? '켬' : '끔'}\n\n${text}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [PAPER_LOG_ONLY_KEY]: !on }, { quick: true });
      if (!r.ok) window.alert(`가상 매수 설정을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setModeBusy(false);
    }
  };
  // [2026-11-25] EDGE_LIVE_ORDERS: "가상 매수" unchecked = Edge AI live orders beside the rule strategy (real orders, small limits).
  // A server without the key keeps the checkbox locked on 가상 매수
  const edgeLive = control.edgeLive;
  const liveOn = edgeLive ? edgeLive.effective === 'true' : false;
  const liveRunning = edgeLive?.running === 'true'; // the running r003's value only (stopped / unknown: not running)
  const livePending = !!edgeLive && edgeLive.running !== null && (edgeLive.pending || liveRunning !== liveOn);
  const liveLimits = control.edgeLiveLimits;
  const liveSummary = parseEdgeLiveSummary(st);
  const liveHeld = !!liveSummary && (liveSummary.held.length > 0 || liveSummary.openBuys.length > 0);
  // [2026-11-27] real Edge AI orders only from a model that passed the promotion check (server r001 EDGE_LIVE_REQUIRE_PROMOTED:
  // r016 refuses to switch it on, r003 refuses each signal). undefined = model info not loaded yet - the server decides
  const modelNotPromoted = edgeModel !== undefined && !edgeModel?.promoted;
  const modeLock = (unit: UnitInfo): string => {
    if (unit.locked) return unit.locked;
    if (unit.mode !== 'live' || unit.method === 'rule' || unit.switchOn !== false) return '';
    if (unit.method === 'edge' && modelNotPromoted) return '승격된 Edge AI 모델이 필요합니다';
    return sellModeVal(unit.method) === 'all' ? '' : `${CONTROL_STRATEGY_KO[unit.method]} 자동 매도를 전체 자동으로 설정해야 합니다`;
  };
  const methodControlsDisabled = busy || !connected || modeBusy || methodWriting || methodLocked;
  const modeOption = (key: UnitKey) => {
    const unit = units.find((u) => u.key === key);
    const reason = unit ? modeLock(unit) : '';
    const disabled = methodControlsDisabled || !unit || unit.switchOn === null || !!reason;
    return {
      checked: unit?.switchOn === true,
      disabled,
      title: methodLock(botRun) || reason || undefined,
      onSelect: () => {
        if (unit && unit.switchOn === false && !disabled) setUnit(unit, true);
      },
    };
  };
  const profile = mode?.profile ?? ((st?.risk_profile as RiskProfile) || 'neutral');
  const btn = serviceButtons(st, busy || !connected, botRun);
  const summary = botSummary(st, botRun);
  const svc = st?.service;
  const nPending = pendingCount(st);
  const hostName = isLocal ? '이 PC' : '라즈베리파이';

  useEffect(() => {
    if (!connected) return;
    void window.api.ctlStatus();
  }, [connected]);

  useEffect(() => {
    if (!connected) return;
    let alive = true;
    void window.api.ctlHistory(20).then((r) => {
      if (!alive) return;
      if (r.ok && r.data) {
        setHistory(put('control:history', [...r.data.rows].reverse()));
        setHistErr('');
      } else setHistErr(r.error || '이력 조회 실패');
    });
    void window.api.ctlSchema(false).then((r) => {
      if (r.ok && r.data) put('control:overrides', r.data.keys.filter((k) => k.has_override));
      if (alive && r.ok && r.data) setOverrides(r.data.keys.filter((k) => k.has_override));
    });
    void window.api.ctlSchema(true).then((r) => {
      if (!alive || !r.ok || !r.data) return;
      const byKey = new Map(r.data.keys.map((k) => [k.key, k]));
      const cfg: LossCfg = {
        enabled: byKey.get('ENABLE_DAILY_LOSS_LIMIT_GATE')?.effective !== false,
        limitKrw: Number(byKey.get('DAILY_LOSS_LIMIT_KRW')?.effective ?? 150_000) || 150_000,
        includeUnrealized: byKey.get('DAILY_LOSS_LIMIT_INCLUDE_UNREALIZED')?.effective !== false,
      };
      setLossCfg(put('control:lossCfg', cfg));
      getHtsAlerts()?.botAlertLossCfg?.(cfg.enabled, cfg.limitKrw);
    });
    return () => {
      alive = false;
    };
  }, [connected, historyRev, st?.override_count, st?.pending_restart, st?.service?.started_at]);

  useEffect(() => {
    const fn = (window as unknown as { hts?: { kisTelemetry?: () => Promise<KisTelemetrySnap> } }).hts?.kisTelemetry;
    if (!fn) return;
    let alive = true;
    const poll = () => void fn().then((r) => alive && setKisTel(r)).catch(() => undefined);
    poll();
    const id = window.setInterval(poll, 15_000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, []);

  useEffect(() => {
    const bridge = getHtsAlerts();
    if (!bridge?.botAlertConfig) return;
    let alive = true;
    void bridge.botAlertConfig().then((c) => alive && setAlertCfg(c)).catch(() => undefined);
    // [2026-12-22] (user: 알림 히스토리) the stored history, read again every 5 s (it was read once - later alerts showed 0)
    const readHist = () => void bridge.botAlertHistory?.().then((h) => alive && setAlertHist(h)).catch(() => undefined);
    readHist();
    const id = window.setInterval(readHist, 5000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, []);

  const clearAlertHist = async () => {
    const bridge = getHtsAlerts();
    if (!bridge?.botAlertHistoryClear || !window.confirm(`봇 · 주문 알림 기록 ${alertHist.length}건을 모두 지울까요?`)) return;
    try {
      setAlertHist(await bridge.botAlertHistoryClear());
    } catch (e) {
      setAlertNote(`기록 지우기 실패: ${(e as Error).message}`);
    }
  };

  const saveAlertCfg = async (next: BotAlertConfig) => {
    const bridge = getHtsAlerts();
    if (!bridge?.botAlertSave) return;
    setAlertBusy(true);
    setAlertNote('');
    try {
      const saved = await bridge.botAlertSave(next);
      setAlertCfg(saved);
    } catch (e) {
      setAlertNote(`저장 실패: ${(e as Error).message}`);
    } finally {
      setAlertBusy(false);
    }
  };

  const runAlertTest = async () => {
    const bridge = getHtsAlerts();
    if (!bridge?.botAlertTest) return;
    setAlertBusy(true);
    setAlertNote('');
    try {
      const r = await bridge.botAlertTest();
      const hist = await bridge.botAlertHistory?.();
      if (hist) setAlertHist(hist);
      setAlertNote(r.ok ? '테스트 알림을 보냈습니다.' : `테스트 일부 실패: ${r.error || '카카오톡 오류'}`);
    } finally {
      setAlertBusy(false);
    }
  };

  const runDoctorCheck = async () => {
    setDocBusy(true);
    try {
      const r = await window.api.ctlDoctor();
      setDoctor({ ok: r.ok, data: r.data, error: r.error });
      const fn = (window as unknown as { hts?: { kisTelemetry?: () => Promise<KisTelemetrySnap> } }).hts?.kisTelemetry;
      if (fn) void fn().then(setKisTel).catch(() => undefined);
    } finally {
      setDocBusy(false);
    }
  };

  const emergencyStop = async () => {
    // (Codex 16th re-review) a live switch not read yet (no value from the server) is switched off too - writing off only locks new
    // live buys; a failed lock does not skip the stop, and the result says what really happened to each part
    const { changes: liveChanges, names: changeNames } = emergencyLockChanges([
      { key: RULE_BUY_KEY, on: rulesOn, read: !!ruleBuy },
      { key: EDGE_LIVE_KEY, on: liveOn, read: !!edgeLive },
      { key: VWAP_LIVE_KEY, on: vwapLiveOn, read: !!vwapLive },
    ]);
    if (
      !window.confirm(
        '비상 정지를 실행합니다.\n\n' +
          `- 신규 실전 매수 잠금: ${changeNames.length ? changeNames.join(', ') : '이미 모두 꺼짐'}\n` +
          `- r003 봇: 정지 요청 (마지막 상태: ${botRun === true ? '실행 중' : botRun === null ? '확인 안 됨' : '정지'})\n` +
          '- 기존 보유 종목의 자동 시장가 청산은 수행하지 않습니다 (미체결/보유는 주문 창에서 직접 정리).\n\n' +
          '계속할까요?',
      )
    )
      return;
    if (!window.confirm('한 번 더 확인합니다.\n\n지금 비상 정지를 실행할까요?')) return;
    setMsg('');
    // (Codex 17th / 18th re-review) runEmergencyStop: the lock (a failure does not skip the stop), then always the stop - the last
    // status may be old; the main process reads it again and judges the stop by the status after it
    setMsg(
      await runEmergencyStop(
        {
          set: async (c) => {
            setModeBusy(true);
            try {
              return await window.api.ctlSet(c, { quick: true });
            } finally {
              setModeBusy(false);
            }
          },
          stop: () => window.api.ctlService('stop', {}),
        },
        liveChanges,
      ),
    );
    bumpHistory();
  };

  const run = async (verb: 'start' | 'stop' | 'restart') => {
    setMsg('');
    const r = await window.api.ctlService(verb, verb === 'stop' ? {} : { dryRun, profile });
    if (r.cancelled) return;
    setMsg(r.ok ? '' : `실패: ${r.error}`);
    if (r.ok) setMode(null);
    bumpHistory();
  };

  const unset = async (key: string) => {
    // [2026-12-01] quick: the override list here re-reads on bumpHistory; the condition JSON etc. follow in the background
    const r = await window.api.ctlUnset([key], { quick: true });
    setMsg(r.ok ? `${key} 기본값으로 되돌림 - 재시작 후 반영` : `실패: ${r.error}`);
    bumpHistory();
  };

  const reset = async () => {
    const r = await window.api.ctlReset({ quick: true });
    if (r.cancelled) return;
    setMsg(r.ok ? '모든 오버라이드를 지웠습니다 - 재시작 후 반영' : `실패: ${r.error}`);
    bumpHistory();
  };

  const pendingRows = useMemo(() => {
    const rows: { k: string; text: string; key?: string; pending?: boolean }[] = [];
    for (const o of overrides) {
      const h = pctHint(o.key, o.override);
      rows.push({
        k: o.key,
        key: o.key,
        pending: o.pending,
        text: `${o.key} = ${fmtValue(o.override)}${h ? ` (${h.slice(2)})` : ''}  (기본 ${fmtValue(o.base)})`,
      });
    }
    if (st?.pending?.env?.changed_since_start) rows.push({ k: 'env', pending: true, text: `실행 환경(r003.env) 변경 ${isoShow(st.pending.env.mtime)}` });
    if (st?.pending?.watchlist?.changed_since_start) rows.push({ k: 'wl', pending: true, text: `감시목록 변경 ${isoShow(st.pending.watchlist.mtime)}` });
    return rows;
  }, [overrides, st]);

  const lossGauge = useMemo(() => {
    let realizedKrw = 0;
    for (const t of snap?.trades || []) {
      if (t.paper || t.side !== 'SELL') continue;
      if (feesIncluded && t.buyPrice && t.buyPrice > 0 && t.price > 0 && t.qty > 0) {
        realizedKrw += pnlKrw(t.buyPrice, t.price, t.qty, true);
      } else if (Number.isFinite(t.pnlKrw as number)) {
        realizedKrw += t.pnlKrw as number;
      }
    }
    let unrealizedKrw = 0;
    for (const sym of snap?.symbols || []) {
      const pos = sym.position;
      const px = quotes[sym.code]?.price;
      if (!pos || !(pos.qty > 0) || !(pos.buyPrice > 0) || !(px && px > 0)) continue;
      unrealizedKrw += feesIncluded ? pnlKrw(pos.buyPrice, px, pos.qty, true) : (px - pos.buyPrice) * pos.qty;
    }
    return dailyLossGauge({
      realizedKrw,
      unrealizedKrw,
      includeUnrealized: lossCfg?.includeUnrealized ?? true,
      limitKrw: lossCfg?.limitKrw ?? 0,
      enabled: lossCfg?.enabled ?? false,
    });
  }, [snap, quotes, feesIncluded, lossCfg]);

  if (!connected && !st) {
    return (
      <div className="control cards">
        <HostPanel />
        <div className="empty">연결되어 있지 않습니다 - 위에서 실행 위치를 고르고 [연결]을 누르세요 (연결 정보는 설정/연결 탭).</div>
      </div>
    );
  }

  // mode cell: dry_run is null while the bot is stopped (no running snapshot) - never show that as 실주문
  const modeCell =
    st?.dry_run === true ? (
      <span>dry-run</span>
    ) : st?.dry_run === false ? (
      <span className="live-mode">실주문</span>
    ) : (
      <span className="muted" title={botRun === true ? '실행 스냅샷이 없어 실행 모드를 확인할 수 없습니다 (재시작 후 정확)' : botRun === null ? '봇 실행 상태를 아직 확인하지 못했습니다' : '정지 중 - 다음 실행 모드는 아래 dry-run 체크'}>
        {botRun === true ? '확인 불가' : '-'}
      </span>
    );
  const noteRight = [
    st?.external_r003?.length ? `외부 r003 ${st.external_r003.length}개 감지` : '외부 r003 없음',
    isLocal ? '크래시 시 60초 후 재시작 (10분 3회까지)' : '서버 재부팅 후에는 여기서 [실행]',
  ].join(' · ');

  return (
    <div className="control cards">
      <HostPanel />

      <section className="card">
        <div className="card-head">
          <div>
            <Ico n="bot" />
            <span className="title">봇 상태</span>
            <span className="sub">r003 · {svc?.unit || 'autobot-r003.service'}</span>
          </div>
          <div className="card-actions">
            {busy && (
              <span className="busy small">
                <i className="spinner" />
                {BUSY_LABEL[control.busy!] || `${control.busy} 진행 중…`}
              </span>
            )}
            <button disabled={!btn.restart} onClick={() => void run('restart')}>
              재시작
            </button>
            <button className={botRun === true ? 'danger-text' : ''} disabled={!btn.stop} onClick={() => void run('stop')}>
              정지
            </button>
            <button type="button" className="danger-text" disabled={busy || !connected || modeBusy} title="신규 실전 매수 스위치를 모두 끄고 r003 정지를 요청합니다 (자동 시장가 청산 없음)" onClick={() => void emergencyStop()}>
              비상 정지
            </button>
            <button className="primary" disabled={!btn.start} title={btn.startReason || ''} onClick={() => void run('start')}>
              {hostName}에서 실행
            </button>
          </div>
        </div>
        <div className="stats">
          <div>
            <span className="k">상태</span>
            <span className={`v bot bot-${summary}`}>
              <i className="dot" />
              {BOT_LABEL[summary]}
            </span>
          </div>
          <div>
            <span className="k">모드</span>
            <span className="v">{modeCell}</span>
          </div>
          <div>
            <span className="k">시작</span>
            <span className="v" title={isoShow(svc?.started_at)}>
              {timeOnly(svc?.started_at)}
            </span>
          </div>
          <div>
            <span className="k">PID · 재시작</span>
            <span className="v">
              {svc?.main_pid ?? '-'} · {svc?.restarts ?? 0}회
            </span>
          </div>
        </div>
        {lossCfg && (
          <div className={`card-row loss-gauge lg-${lossGauge.level}`}>
            <span className="lg-title" title="r001 DAILY_LOSS_LIMIT_KRW 기준 당일 실현+평가 손익 게이지 (실행 차단 기준은 서버 r003 스냅샷 기준)">
              일일 손실 한도
              {!lossGauge.enabled ? ' (꺼짐)' : lossGauge.level === 'breached' ? ' (한도 도달)' : ''}
            </span>
            {lossGauge.enabled && (
              <div className="loss-bar" aria-label={`일일 손실 한도 사용률 ${lossGauge.pct.toFixed(0)}%`}>
                <div className="loss-fill" style={{ width: `${Math.min(100, Math.round(lossGauge.ratio * 100))}%` }} />
              </div>
            )}
            <span className="lg-nums mono">
              <b className={pnlClass(lossGauge.effectivePnlKrw)}>{fmtKrw(lossGauge.effectivePnlKrw)}</b>
              {lossGauge.enabled ? ` / -${fmtInt(lossGauge.limitKrw)}원 (${lossGauge.pct.toFixed(0)}%)` : ''}
            </span>
            <span className="muted small">
              실현 {fmtKrw(lossGauge.realizedKrw)} · 평가 {fmtKrw(lossGauge.unrealizedKrw)}
              {liveLimits && liveOn ? ` · Edge 한도 -${fmtInt(Number(liveLimits.loss.running ?? liveLimits.loss.effective) || 0)}원` : ''}
              {vwapLimits && vwapLiveOn ? ` · VWAP 한도 -${fmtInt(Number(vwapLimits.loss.running ?? vwapLimits.loss.effective) || 0)}원` : ''}
            </span>
          </div>
        )}
        <div className="card-row">
          <label>
            프로파일{' '}
            <select value={profile} disabled={busy} onChange={(e) => setMode({ dryRun, profile: e.target.value as RiskProfile })}>
              {RISK_PROFILES.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </label>
          <ProfileInfo current={profile}>
            {/* [2026-11-25] dry-run right beside the "!" whether the description is open or not (user 2026-11-25) */}
            <label className="check">
              <input type="checkbox" checked={dryRun} disabled={busy} onChange={(e) => setMode({ dryRun: e.target.checked, profile })} /> dry-run
            </label>
            {mode && (mode.dryRun !== st?.dry_run || mode.profile !== st?.risk_profile) && <span className="muted small">다음 실행/재시작부터 적용 (r003.env에 저장)</span>}
          </ProfileInfo>
        </div>
        <div className="card-row">
          {connected && <TrainingHistory key={String(isLocal)} />}
          {edgeModel !== undefined && <EdgeModelLine m={edgeModel} tradeMode={tradeMode} filterOn={!condDoc || condDoc.buy.some((c) => c.func === '_020_edge_ai_meta_filter')} />}
          {nPending > 0 && botRun === true && (
            <span className="badge-warn" title="서비스 시작 이후 바뀐 파일이 있습니다">
              ⚠ 미적용 변경 {nPending}건 → 재시작 필요
            </span>
          )}
          <span className="push-right muted small" title={`상태 기준 시각 ${isoShow(st?.generated_at)} (KST)`}>
            {noteRight}
          </span>
        </div>
        {(msg || (control.lastAction && !busy) || control.error || st?.external_r003?.length || (botRun === false && st && (st.override_count > 0 || st.last_exit))) && (
          <div className="card-body notes">
            {msg && <p className="err-text">{msg}</p>}
            {control.lastAction && !busy && <p className={control.lastAction.ok ? 'muted small' : 'err-text small'}>마지막 동작: {control.lastAction.message}</p>}
            {botRun === false && st && st.last_exit && !busy && (
              <div className="callout">
                <b>마지막 실행 종료</b> ({isoShow(st.last_exit.at)}) - {lastExitText(st.last_exit)}
              </div>
            )}
            {control.error && <p className="err-text small">상태 조회 오류: {control.error}</p>}
            {!!st?.external_r003?.length && (
              <div className="callout danger">
                <b>외부 r003 감지</b> -{' '}
                {isLocal ? '감시 프로세스 밖에서 실행된 r003입니다 (콘솔 등). [정지]를 누르면 상태를 저장하고 끝내도록 요청합니다.' : '서버의 screen 세션에서 r003을 종료한 뒤 앱에서 실행하세요.'}
                <ul>
                  {st.external_r003.map((p) => (
                    <li key={p.pid} className="mono">
                      PID {p.pid} · {p.cmdline}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {botRun === false && st && st.override_count > 0 && <p className="callout small">봇이 꺼져 있습니다. 저장된 오버라이드 {st.override_count}건은 다음 실행 때 적용됩니다.</p>}
            {svc?.sub_state === 'auto-restart' && <p className="warn-text small">크래시 후 재시작 대기 중</p>}
            {svc?.active_state === 'failed' && <p className="warn-text small">마지막 실행 실패 (result={svc.result})</p>}
          </div>
        )}
      </section>

      {/* [2026-11-25] 매매 방식 (user 2026-11-25, design mock): its own card - one tile per trading kind (icon, name, switch) with its
          exits inside (rule: engine chips + 추가 기준 fields; Edge AI: exit fields + 실행 대상 option cards), then 매도 설정 */}
      <section className="card tm">
        <div className="card-head">
          <div>
            <Ico n="mode" />
            <div className="ch-txt">
              <div className="tm-heading-line">
                <span className="title">매매 방식</span>
                <span className="sub">각 방식에 청산 규칙이 한 쌍으로 묶입니다</span>
              </div>
              {/* [2026-12-04] (user 2026-12-04) the lock line moved from under the cards to under the title */}
              {methodLock(botRun) && <p className="muted small mc-lock">매매 방식 설정: {methodLock(botRun)}</p>}
            </div>
          </div>
          <div className="card-actions">
            {strategy && normalMode && (rulesPending || modePending || comboLabel(comboNow, kinds) === '모두 꺼짐') && (
              <span className="badge-warn">
                {rulesPending || modePending
                  ? `→ r003 재시작 후 적용 (실행 중: ${
                      strategy.running && strategy.running !== 'normal' ? `서버 설정 ${strategy.running}` : comboLabel(comboRunning, kinds)
                    })`
                  : '모두 꺼짐 - 신규 매수 없음 (보유 매도는 자동 매도 설정대로)'}
              </span>
            )}
            {!normalMode && (
              <>
                <span className="badge-warn">
                  서버 설정: {tradeMode === 'edge' ? 'Edge AI 실주문 (edge)' : strategy?.effective || '-'}
                  {modePending && ` → r003 재시작 후 적용 (실행 중: ${strategy?.running || '-'})`}
                </span>
                <button className="mini" disabled={busy || !connected || modeBusy || methodLocked} onClick={() => void toNormal()}>
                  규칙 매매 방식으로 전환
                </button>
              </>
            )}
          </div>
        </div>
        <div className="tm-hours">
          <div className="tm-hours-controls">
            <b>매매 시간</b>
            <span className="seg" role="group" aria-label="매매 시간 설정 범위">
              <button type="button" className={hoursMode === 'each' ? 'on' : ''} aria-pressed={hoursMode === 'each'} title="아래 카드에서 방식별로 설정" onClick={() => editHours((d) => ({ ...d, mode: 'each' }))}>
                개별
              </button>
              <button type="button" className={hoursMode === 'bulk' ? 'on' : ''} aria-pressed={hoursMode === 'bulk'} title="규칙 · Edge AI · VWAP에 한 번에 설정" onClick={() => editHours((d) => ({ ...d, mode: 'bulk' }))}>
                일괄
              </button>
            </span>
            {sessionButtons(bulkValue, busy || !connected || modeBusy || !nxt || hoursMode === 'each', toggleBulk, hoursMode === 'each' ? ' dis' : '', '세 방식 모두')}
          </div>
          <div className="muted small tm-hours-note">
            <p>
              {viewSame ? `${sessionsKo(view.sessions.rule)} 매매` : HOURS_METHODS.map((m) => `${METHOD_HOURS_KO[m]} ${sessionsKo(view.sessions[m])}`).join(' · ')} ·{' '}
              {HOURS_METHODS.some((m) => dayCloseVal(m) !== dayCloseVal('rule')) ? '당일 청산은 방식별 매도 설정 적용' : closeTextWith(view.sessions, dayCloseOn)}
            </p>
            <p>매매 방식은 r003 정지 중에 변경할 수 있으며, 다음 시작부터 적용됩니다.</p>
            <p>방식별 분리 대상은 규칙 = Select, Edge AI = EdgeAI, VWAP = VWAP입니다. 실전과 가상은 장 마감 선별에서 구성한 방식별 대상을 사용합니다.</p>
            {hoursPending && <span className="badge-warn">→ r003 재시작 후 적용 (방식별 매매 시간)</span>}
          </div>
          <span className="tm-apply-box">
            {hoursDirty && (
              <button type="button" className="mini" disabled={modeBusy} onClick={() => setHoursDraft(null)} title="바꾼 내용을 버리고 저장된 값으로 되돌립니다">
                취소
              </button>
            )}
            <button type="button" className={`tm-apply${hoursDirty ? ' dirty' : ''}`} disabled={!hoursDirty || busy || !connected || modeBusy} onClick={() => void applyHours()} title={hoursDirty ? '바꾼 매매 시간 · 개별 / 일괄을 저장합니다' : '바꾼 내용이 없습니다'}>
              적용
            </button>
          </span>
        </div>
        <MethodCards
          units={units}
          botRunning={botRunningOf(control)}
          disabled={busy || !connected || modeBusy || methodWriting}
          modeLock={modeLock}
          setUnit={setUnit}
          extra={control.vrm && <VrmBoardCard st={control.vrm} botRunning={botRunningOf(control)} disabled={busy || !connected || modeBusy} onChanged={bumpHistory} />}
        />
        {(normalMode || tradeMode === 'edge') && (
          <div className={normalMode ? 'tm-grid tm-details' : 'tm-grid'}>
            {normalMode && (
              <div className={`tm-card tm-detail${ruleAnyOn ? ' on' : ''}`}>
                <div className="tm-detail-body">
                  <div className="tm-top">
                    <Ico n="rules" />
                    <div className="tm-name">
                      <b>{TRADE_KIND_KO.rules}</b>
                      <span>{has.rulePaper ? '규칙 매수 조건으로 실전 또는 가상 매수 / 매도' : '규칙 매수 조건으로 실제 매수 주문'}</span>
                    </div>
                  </div>
                  <div className="tm-rule-choices">
                    {ruleAnyOn && rulePaperMode && (
                      <div className="tm-sec">
                        <div className="tm-lab">
                          실행 대상 <i>둘 중 하나만 · 실제 매매 중에는 가상 신규 매수 없음</i>
                        </div>
                        <div className="opt-grid" role="radiogroup" aria-label="규칙 매매 실행 대상">
                          <MethodOption name="rule-exec-mode" checked={rulesOn} disabled={methodControlsDisabled} onSelect={() => void setRuleMode(variantNow, 'live')}>
                            <b>실제 매매 <span className="tag live">LIVE</span></b>
                            <span>실제 계좌로 주문 · 가상 장부는 열린 보유만 청산</span>
                          </MethodOption>
                          <MethodOption name="rule-exec-mode" checked={!rulesOn && rulePaperOn} disabled={methodControlsDisabled} onSelect={() => void setRuleMode(variantNow, 'paper')}>
                            <b>가상 매매</b>
                            <span>실제 주문 없이 가상 매매 탭에 기록</span>
                          </MethodOption>
                        </div>
                        {(rulesPending || rulePaperPending) && (
                          <div className="tm-notes">
                            <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {rulesRunning ? '실제 매매' : rulePaperRunning ? '가상 매매' : '꺼짐'})</span>
                          </div>
                        )}
                      </div>
                    )}
                    {ruleVariant && (
                      <div className="tm-sec">
                        <div className="tm-lab">
                          조건값 <i>매수 조건값 둘 중 하나 · r003 재시작 후 적용</i>
                        </div>
                        <div className="opt-grid" role="radiogroup" aria-label="규칙 매매 조건값">
                          {RULE_VARIANTS.map((v) => (
                            <MethodOption key={v} name="rule-variant" checked={variantNow === v} disabled={methodControlsDisabled} title={RULE_VARIANT_NOTE[v]} onSelect={() => void setVariant(v)}>
                              <b>{RULE_VARIANT_KO[v]}</b>
                              <span>{RULE_VARIANT_SHORT[v]}</span>
                            </MethodOption>
                          ))}
                        </div>
                        {variantPending && (
                          <div className="tm-notes">
                            <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {RULE_VARIANT_KO[ruleVariantOf(ruleVariant.running)]})</span>
                          </div>
                        )}
                      </div>
                    )}
                    {ruleVariant && variantNow === 'extended' && <div className="muted small rule-variant-note">{RULE_VARIANT_NOTE.extended}</div>}
                  </div>
                  <div className="tm-sec tm-engine">
                    <div className="tm-lab">
                      청산 방식 <i>기본 엔진 · 규칙 매매 매도 설정에 따름</i>
                    </div>
                    <AdaptiveExitBox
                      strategy="rule"
                      st={control.adaptiveExit?.rule}
                      sellMode={sellModeVal('rule')}
                      hoursAll={hoursOf('rule')}
                      dayCloseOn={dayCloseVal('rule')}
                      disabled={busy || !connected || modeBusy}
                    />
                  </div>
                  {control.ruleExit && (
                    <div className="tm-sec tm-extra">
                      <div className="tm-lab">
                        추가 기준 <i>빈칸 = 미적용 · 기본 청산보다 먼저 닿으면 전량 매도</i>
                      </div>
                      <RuleExitEdit strategy="rule" st={control.ruleExit} disabled={busy || !connected || modeBusy} />
                    </div>
                  )}
                  <OrderLimitsBox
                    strategy="rule"
                    liveMode={rulesOn || (!rulePaperOn && rulesRunning)}
                    pair={ruleLimits}
                    statusSummary={rulesOn || (!rulePaperOn && rulesRunning) ? ruleLiveSummary : rulePaperSummary}
                    disabled={busy || !connected || modeBusy}
                  />
                  <StrategySellBox
                    strategy="rule"
                    sell={sellStateOf('rule')}
                    hoursAll={hoursOf('rule')}
                    edgeLiveOn={liveOn}
                    vwapLiveOn={vwapLiveOn}
                    hasPerStrategySell={hasPerStrategySell}
                    edgeSellNote={control.edgeLive ? edgeLiveExitNote(closeTextOf(hoursOf('edge'), dayCloseVal('edge'))) : undefined}
                    disabled={busy || !connected || modeBusy || !strategy}
                    onChanged={bumpHistory}
                  />
                </div>
                <div className="tm-detail-footer">
                  {hoursRow('rule')}
                  {/* [2026-11-27] like the rebound card's "세부 설정": opens the rule settings window (conditions, thresholds, on / off per condition) */}
                  <div className="chips">
                    {condDoc?.buy?.length ? <span className="chip">매수 조건 {condDoc.buy.length}개</span> : null}
                    {condDoc?.sell?.length ? <span className="chip">매도 조건 {condDoc.sell.length}개</span> : null}
                    <button type="button" className="chip link" title="규칙 매매 세부 설정 창 열기 (매수 / 매도 조건 · 기준값 · 조건별 켜기 / 끄기)" onClick={() => window.dispatchEvent(new Event('rule-settings'))}>
                      세부 설정 →
                    </button>
                    <button type="button" className="chip link" title="규칙 매매의 감시 · 기록 종목, 종목별 지금 상태, 오늘 결과를 한 화면에서 봅니다" onClick={() => openMethod('rule')}>
                      대상 종목 · 현황 →
                    </button>
                    <button type="button" className="chip link" title="매매 결과 탭에서 규칙 매매의 내역을 봅니다" onClick={() => openResults('rule', !rulesOn && rulePaperOn ? 'paper' : 'live')}>
                      매매 결과 →
                    </button>
                    <button type="button" className="chip link" title="가상 매매 탭의 규칙 매매 장부를 봅니다" onClick={() => openResults('rule', 'paper')}>
                      가상 결과 →
                    </button>
                  </div>
                </div>
              </div>
            )}
            {normalMode && (
              <div className={`tm-card tm-detail${paperOn ? ' on' : ''}`}>
                <div className="tm-detail-body">
                  <div className="tm-top">
                    <Ico n="edge" />
                    <div className="tm-name">
                      <b>
                        Edge AI 매매
                        {edgeModel && (
                          <span className="chip mono" title="배포된 Edge AI 모델">
                            {edgeModel.modelId}
                          </span>
                        )}
                      </b>
                      <span>{paper ? '모델 신호로 매수 / 청산' : '서버 코드 갱신 후 선택할 수 있습니다'}</span>
                    </div>
                  </div>
                  <div className="tm-method-options">
                    {!paperOn && (liveHeld || liveRunning) && (
                      <div className="tm-sec">
                        <span className="badge-warn" title="Edge AI 매매는 꺼져 있지만 Edge 가 산 수량은 Edge 규칙으로 청산됩니다">
                          {liveRunning ? '실행 중인 r003 은 재시작 전까지 Edge AI 실제 매매 설정으로 동작합니다. ' : ''}
                          {liveSummary ? `실제 매매 현황: ${edgeLiveSummaryText(liveSummary, null)}` : '실제 매매 현황을 읽을 수 없습니다 (체결 장부 없음)'}
                        </span>
                      </div>
                    )}
                    {paperOn && (
                      <div className="tm-sec">
                        <div className="tm-lab">
                          실행 대상 <i>실제 매매 중에는 가상 매수 없이 신호 후보만 기록</i>
                        </div>
                        <div className="opt-grid" role="radiogroup" aria-label="Edge AI 매매 실행 대상">
                          <MethodOption name="edge-mode" {...modeOption('edge_live')}>
                            <b>실제 매매 <span className="tag live">LIVE</span></b>
                            <span className={edgeLive && modelNotPromoted ? 'warn-text' : undefined}>
                              {!edgeLive
                                ? '서버 코드 갱신 후 쓸 수 있습니다'
                                : modelNotPromoted
                                  ? liveOn
                                    ? '모델 미승격 · 실제 주문 제한'
                                    : '모델 미승격 · 승격된 모델에서만 선택 가능'
                                  : '실제 계좌로 주문 · 작은 한도 · 자동 매도가 전체일 때만'}
                            </span>
                          </MethodOption>
                          <MethodOption name="edge-mode" {...modeOption('edge_paper')}>
                            <b>가상 매매</b>
                            <span>{logOnly?.effective === 'true' ? '신호 후보만 기록' : '실제 주문 없이 가상 매매 탭에 기록'}</span>
                          </MethodOption>
                        </div>
                        {!liveOn && logOnly && (
                          <label className="check">
                            <input type="checkbox" checked={!paperBuys} disabled={methodControlsDisabled} onChange={(e) => void setPaperBuys(!e.currentTarget.checked)} />
                            신호 후보만 기록
                          </label>
                        )}
                        {(livePending || (!liveOn && paperBuysPending)) && (
                          <div className="tm-notes">
                            {livePending && (
                              <span className="badge-warn">
                                → r003 재시작 후 적용 (실행 중: {liveRunning ? '실제 매매 - 가상은 후보만 기록' : '실제 매매 꺼짐'})
                              </span>
                            )}
                            {!liveOn && paperBuysPending && <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {paperBuysRunning ? '가상 매매' : '후보만'})</span>}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                  <div className="tm-sec tm-engine">
                    <div className="tm-lab">
                      청산 방식 <i>기본 엔진 · Edge AI 매도 설정에 따름</i>
                    </div>
                    <AdaptiveExitBox
                      strategy="edge"
                      st={control.adaptiveExit?.edge}
                      sellMode={sellModeVal('edge')}
                      hoursAll={hoursOf('edge')}
                      dayCloseOn={dayCloseVal('edge')}
                      disabled={busy || !connected || modeBusy}
                      fallbackNode={<EdgeExitLearned model={edgeModel} />}
                    />
                    {control.adaptiveExit?.edge && <EdgeExitLearned model={edgeModel} />}
                  </div>
                  {control.edgeExit && (
                    <div className="tm-sec tm-extra">
                      <div className="tm-lab">
                        추가 기준 <i>빈칸 = 미적용 · 기본 청산보다 먼저 닿으면 전량 매도</i>
                      </div>
                      <RuleExitEdit strategy="edge" st={control.edgeExit} disabled={busy || !connected || modeBusy} />
                    </div>
                  )}
                  <OrderLimitsBox
                    strategy="edge"
                    liveMode={liveOn || liveRunning}
                    pair={edgeLimitPair}
                    statusSummary={liveOn || liveRunning ? liveSummary : edgePaperSummary}
                    disabled={busy || !connected || modeBusy}
                  />
                  <div className="tm-limit-notices">
                    {liveSummary && !(liveOn || liveRunning) && (liveSummary.held.length > 0 || liveSummary.openBuys.length > 0) && (
                      <div className="tm-notes">
                        <span className={liveSummary.unpricedSells > 0 ? 'badge-warn' : 'muted small'} title="Edge AI 실제 매매의 남아 있는 오늘 현황 (서버 체결 장부 기준)">
                          실제 매매 현황: {edgeLiveSummaryText(liveSummary, liveLimits ? liveLimits.entries.running ?? liveLimits.entries.effective : null)}
                        </span>
                      </div>
                    )}
                  </div>
                  <StrategySellBox
                    strategy="edge"
                    sell={sellStateOf('edge')}
                    hoursAll={hoursOf('edge')}
                    edgeLiveOn={liveOn}
                    vwapLiveOn={vwapLiveOn}
                    hasPerStrategySell={hasPerStrategySell}
                    disabled={busy || !connected || modeBusy || !strategy}
                    onChanged={bumpHistory}
                  />
                </div>
                <div className="tm-detail-footer">
                  {hoursRow('edge')}
                  <div className="chips">
                    <button
                      type="button"
                      className="chip link"
                      title="Edge AI 매매 세부 설정 창 열기 (신호 · 한도 · 청산 등 설정값)"
                      onClick={() => window.dispatchEvent(new CustomEvent('strategy-settings', { detail: 'edge' }))}
                    >
                      세부 설정 →
                    </button>
                    <button type="button" className="chip link" title="Edge AI 매매의 감시 · 기록 종목, 종목별 지금 상태, 오늘 결과를 한 화면에서 봅니다" onClick={() => openMethod('edge')}>
                      대상 종목 · 현황 →
                    </button>
                    <button type="button" className="chip link" title="가상 매매 탭의 Edge AI 장부 (주문 없는 가상 매수 / 매도)" onClick={() => openResults('edge', 'paper')}>
                      가상 결과 →
                    </button>
                    <button type="button" className="chip link" title="매매 결과 탭에서 Edge AI 매매의 실제 주문 내역만 봅니다" onClick={() => openResults('edge', 'live')}>
                      실제 결과 →
                    </button>
                  </div>
                </div>
              </div>
            )}
            {normalMode && vwapMode && (
              <div className={`tm-card tm-detail${vwapOn ? ' on' : ''}`}>
                <div className="tm-detail-body">
                  <div className="tm-top">
                    <Ico n="rules" />
                    <div className="tm-name">
                      <b>VWAP 매매</b>
                      <span>{vwapEntryNow === 'rebound' ? 'VWAP 아래 저점 반등으로 매수 / 청산' : 'VWAP 위 추세로 매수 / 청산'}</span>
                    </div>
                  </div>
                  <div className="tm-method-options">
                    {vwapOn && (
                      <div className="tm-sec">
                        <div className="tm-lab">
                          실행 대상 <i>둘 중 하나만 · 실제 매매 중에는 가상 신규 매수 없음</i>
                        </div>
                        <div className="opt-grid" role="radiogroup" aria-label="VWAP 매매 실행 대상">
                          <MethodOption name="vwap-mode" {...modeOption('vwap_live')}>
                            <b>실제 매매 <span className="tag live">LIVE</span></b>
                            <span>{vwapLive ? '실제 계좌로 주문 · 작은 한도 · 자동 매도가 전체일 때만' : '서버 코드 갱신 후 쓸 수 있습니다'}</span>
                          </MethodOption>
                          <MethodOption name="vwap-mode" {...modeOption('vwap_paper')}>
                            <b>가상 매매</b>
                            <span>실제 주문 없이 가상 매매 탭에 기록</span>
                          </MethodOption>
                        </div>
                        {vwapLivePending && (
                          <div className="tm-notes">
                            <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {vwapLiveRunning ? '실제 매매' : '실제 매매 꺼짐'})</span>
                          </div>
                        )}
                      </div>
                    )}
                    {vwapRebound && (
                      <div className="tm-sec">
                        <div className="tm-lab">
                          매수 방식 <i>둘 중 하나 · 가상 · 실전 공통 · r003 재시작 후 적용 · 기준값은 세부 설정</i>
                        </div>
                        <div className="opt-grid" role="radiogroup" aria-label="VWAP 매매 매수 방식">
                          {VWAP_ENTRY_KINDS.map((k) => (
                            <MethodOption key={k} name="vwap-entry" checked={vwapEntryNow === k} disabled={busy || !connected || modeBusy} title={VWAP_ENTRY_SHORT[k]} onSelect={() => void setVwapEntry(k)}>
                              <b>{VWAP_ENTRY_KO[k]}</b>
                              <span>{VWAP_ENTRY_SHORT[k]}</span>
                            </MethodOption>
                          ))}
                        </div>
                        {vwapEntryPending && (
                          <div className="tm-notes">
                            <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {VWAP_ENTRY_KO[vwapEntryOf(vwapRebound.running)]})</span>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                  <div className="tm-sec tm-engine">
                    <div className="tm-lab">
                      청산 방식 <i>{control.adaptiveExit?.vwap ? '기본 엔진 · VWAP 매도 설정에 따름' : `먼저 닿는 것 · 남으면 ${closeChipOf(hoursOf('vwap'), dayCloseVal('vwap')) === '안 함' ? '다음 날에도 관리' : `당일 청산 ${closeChipOf(hoursOf('vwap'), dayCloseVal('vwap'))}`}`}</i>
                    </div>
                    {control.adaptiveExit?.vwap && (
                      <AdaptiveExitBox
                        strategy="vwap"
                        st={control.adaptiveExit.vwap}
                        sellMode={sellModeVal('vwap')}
                        hoursAll={hoursOf('vwap')}
                        dayCloseOn={dayCloseVal('vwap')}
                        disabled={busy || !connected || modeBusy}
                      />
                    )}
                    {!control.adaptiveExit?.vwap && control.vwapExit && (
                      <RuleExitEdit strategy="vwap" st={control.vwapExit} allowZero={false} disabled={busy || !connected || modeBusy} />
                    )}
                  </div>
                  {control.adaptiveExit?.vwap && control.vwapExit && (
                    <div className="tm-sec tm-extra">
                      <div className="tm-lab">
                        추가 기준 <i>빈칸 = 미적용 · 기본 청산보다 먼저 닿으면 전량 매도</i>
                      </div>
                      <RuleExitEdit strategy="vwap" st={control.vwapExit} allowZero disabled={busy || !connected || modeBusy} />
                    </div>
                  )}
                  <OrderLimitsBox
                    strategy="vwap"
                    liveMode={vwapLiveOn || vwapLiveRunning}
                    pair={vwapLimitPair}
                    statusSummary={vwapLiveOn || vwapLiveRunning ? vwapSummary : vwapPaperSummary}
                    disabled={busy || !connected || modeBusy}
                  />
                  <div className="tm-limit-notices">
                    {vwapPending && (
                      <div className="tm-notes">
                        <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {vwapMode.running === 'paper' ? '켜짐' : '꺼짐'})</span>
                      </div>
                    )}
                    {vwapSummary && !(vwapLiveOn || vwapLiveRunning) && (vwapSummary.held.length > 0 || vwapSummary.openBuys.length > 0) && (
                      <div className="tm-notes">
                        <span className={vwapSummary.unpricedSells > 0 ? 'badge-warn' : 'muted small'} title="VWAP 매매 실제 매매의 남아 있는 오늘 현황 (서버 체결 장부 기준)">
                          실제 매매 현황: {edgeLiveSummaryText(vwapSummary, vwapLimits ? vwapLimits.entries.running ?? vwapLimits.entries.effective : null)}
                        </span>
                      </div>
                    )}
                  </div>
                  <StrategySellBox
                    strategy="vwap"
                    sell={sellStateOf('vwap')}
                    hoursAll={hoursOf('vwap')}
                    edgeLiveOn={liveOn}
                    vwapLiveOn={vwapLiveOn}
                    hasPerStrategySell={hasPerStrategySell}
                    disabled={busy || !connected || modeBusy || !strategy}
                    onChanged={bumpHistory}
                  />
                </div>
                <div className="tm-detail-footer">
                  {hoursRow('vwap')}
                  <div className="chips">
                    <button
                      type="button"
                      className="chip link"
                      title="VWAP 매매 세부 설정 창 열기 (신호 · 한도 · 청산 등 설정값)"
                      onClick={() => window.dispatchEvent(new CustomEvent('strategy-settings', { detail: 'vwap' }))}
                    >
                      세부 설정 →
                    </button>
                    <button type="button" className="chip link" title="VWAP 매매의 감시 · 기록 종목, 종목별 지금 상태, 오늘 결과를 한 화면에서 봅니다" onClick={() => openMethod('vwap')}>
                      대상 종목 · 현황 →
                    </button>
                    <button type="button" className="chip link" title="가상 매매 탭의 VWAP 장부 (주문 없는 가상 매수 / 매도)" onClick={() => openResults('vwap', 'paper')}>
                      가상 결과 →
                    </button>
                    <button type="button" className="chip link" title="매매 결과 탭에서 VWAP 매매의 실제 주문 내역만 봅니다" onClick={() => openResults('vwap', 'live')}>
                      실제 결과 →
                    </button>
                  </div>
                  <div className="tm-sec">
                    <div className="tm-lab">
                      매수 조건 <i>네 단계 모두 충족 시</i>
                    </div>
                    <div className="tm-inset">
                      {VWAP_STEPS.map(([a, b], i) => (
                        <div key={a} className="vwap-step">
                          <span className="mono">{i + 1}</span>
                          <b>{a}</b>
                          <span>{b}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}
            {/* [2026-12-20] VWAP 회복 모멘텀 (r038, paper only) - shown once the server has its keys */}
            {normalMode && control.vrm && (
              <VrmCard
                st={control.vrm}
                botRunning={botRunningOf(control)}
                disabled={busy || !connected || modeBusy || !!control.vrm.stale}
                onChanged={bumpHistory}
                // (user 2026-12-21, decision: 공유 값 표시) r038 uses the VWAP trade's exits / limits / sell settings: the same
                // sections as the other cards, showing (and editing) those shared VWAP values
                shared={{
                  engine: (
                    <div className="tm-sec tm-engine">
                      <div className="tm-lab">
                        청산 방식 <i>{VRM_SHARED_NOTE} · {control.adaptiveExit?.vwap ? '기본 엔진 · VWAP 매도 설정에 따름' : '먼저 닿는 것 · 가상 보유분은 당일 청산'}</i>
                      </div>
                      {control.adaptiveExit?.vwap && (
                        <AdaptiveExitBox
                          strategy="vwap"
                          st={control.adaptiveExit.vwap}
                          sellMode={sellModeVal('vwap')}
                          hoursAll={hoursOf('vwap')}
                          dayCloseOn={dayCloseVal('vwap')}
                          disabled={busy || !connected || modeBusy}
                        />
                      )}
                      {!control.adaptiveExit?.vwap && control.vwapExit && (
                        <RuleExitEdit strategy="vwap" st={control.vwapExit} allowZero={false} disabled={busy || !connected || modeBusy} />
                      )}
                    </div>
                  ),
                  extra: control.adaptiveExit?.vwap && control.vwapExit && (
                    <div className="tm-sec tm-extra">
                      <div className="tm-lab">
                        추가 기준 <i>{VRM_SHARED_NOTE} · 빈칸 = 미적용 · 기본 청산보다 먼저 닿으면 전량 매도</i>
                      </div>
                      <RuleExitEdit strategy="vwap" st={control.vwapExit} allowZero disabled={busy || !connected || modeBusy} />
                    </div>
                  ),
                  limits: (liveMode: boolean) => (
                    <OrderLimitsBox
                      strategy="vwap"
                      liveMode={liveMode}
                      pair={vwapLimitPair}
                      statusSummary={liveMode ? vwapSummary : null}
                      disabled={busy || !connected || modeBusy}
                      sharedNote={liveMode ? 'VWAP 매매 실전 한도 공유 (두 방식 합산)' : 'VWAP 매매 가상 한도 값 사용 (VRM 가상 장부는 따로 셈)'}
                    />
                  ),
                  sell: (
                    <StrategySellBox
                      strategy="vwap"
                      sell={sellStateOf('vwap')}
                      hoursAll={hoursOf('vwap')}
                      edgeLiveOn={liveOn}
                      vwapLiveOn={vwapLiveOn}
                      hasPerStrategySell={hasPerStrategySell}
                      disabled={busy || !connected || modeBusy || !strategy}
                      onChanged={bumpHistory}
                      sharedNote={VRM_SHARED_NOTE}
                    />
                  ),
                  hoursSeg: sessionButtons((k) => k === 'regular', true, () => {}, ' tm-hours-seg', 'VRM 매매'),
                  chips: (
                    <div className="chips">
                      <button
                        type="button"
                        className="chip link"
                        title="공유하는 VWAP 매매 세부 설정 창 열기 (한도 · 청산 등)"
                        onClick={() => window.dispatchEvent(new CustomEvent('strategy-settings', { detail: 'vwap' }))}
                      >
                        VWAP 세부 설정 →
                      </button>
                      <button type="button" className="chip link" title="매매 결과 탭에서 VWAP 실전 장부의 실제 주문 내역 (VRM 실전 매수 포함)" onClick={() => openResults('vwap', 'live')}>
                        실제 결과 →
                      </button>
                    </div>
                  ),
                }}
              />
            )}
            {tradeMode === 'edge' && (
              <div className="tm-card on">
                <div className="tm-top">
                  <Ico n="edge" />
                  <div className="tm-name">
                    <b>Edge AI 실주문 (edge)</b>
                    <span>서버 설정으로 Edge AI 단독 실주문</span>
                  </div>
                </div>
                <div className="tm-sec">
                  <div className="tm-lab">청산 방식</div>
                  <AdaptiveExitBox
                    strategy="edge"
                    st={control.adaptiveExit?.edge}
                    sellMode={sellModeVal('edge')}
                    hoursAll={hoursOf('edge')}
                    dayCloseOn={dayCloseVal('edge')}
                    disabled={busy || !connected || modeBusy}
                    fallbackNode={<EdgeExitLearned model={edgeModel} />}
                  />
                  {control.adaptiveExit?.edge && <EdgeExitLearned model={edgeModel} />}
                </div>
                {control.edgeExit && (
                  <div className="tm-sec">
                    <div className="tm-lab">추가 기준</div>
                    <RuleExitEdit strategy="edge" st={control.edgeExit} disabled={busy || !connected || modeBusy} />
                  </div>
                )}
                <StrategySellBox
                  strategy="edge"
                  sell={sellStateOf('edge')}
                  hoursAll={hoursOf('edge')}
                  edgeLiveOn
                  vwapLiveOn={vwapLiveOn}
                  hasPerStrategySell={hasPerStrategySell}
                  disabled={busy || !connected || modeBusy || !strategy}
                  onChanged={bumpHistory}
                />
              </div>
            )}
          </div>
        )}
        {!normalMode && tradeMode !== 'edge' && (
          <div className="tm-grid tm-grid-low">
            <div className="tm-card">
              <StrategySellBox
                strategy="rule"
                sell={sellStateOf('rule')}
                hoursAll={hoursOf('rule')}
                edgeLiveOn={liveOn}
                vwapLiveOn={vwapLiveOn}
                hasPerStrategySell={hasPerStrategySell}
                disabled={busy || !connected || modeBusy || !strategy}
                onChanged={bumpHistory}
              />
            </div>
          </div>
        )}
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <Ico n="pending" />
            <span className="title">미적용 변경</span>
            <span className="count">{pendingRows.length}건</span>
          </div>
          <div className="card-actions">
            <button disabled={busy || !connected || !overrides.length} onClick={() => void reset()}>
              기본값으로 되돌리기
            </button>
          </div>
        </div>
        <div className="card-body">
          {(st?.override_errors?.length || 0) > 0 && (
            <div className="callout warn small">
              서버(r001)가 거부한 오버라이드 항목:
              <ul>
                {st!.override_errors.map((e) => (
                  <li key={e}>{e}</li>
                ))}
              </ul>
            </div>
          )}
          {pendingRows.length ? (
            <table className="grid compact">
              <tbody>
                {pendingRows.map((r) => (
                  <tr key={r.k} className="nohover">
                    <td>{r.pending ? <i className="pend-dot">미적용</i> : <i className="ovr-mark">{botRun === true ? '◆ 적용 중' : '◆ 저장됨'}</i>}</td>
                    <td className="mono wrap">{r.text}</td>
                    <td>
                      {r.key && (
                        <button className="mini" disabled={busy || !connected} onClick={() => void unset(r.key!)}>
                          기본값으로
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="muted">재시작을 기다리는 변경이 없습니다.</p>
          )}
          <p className="muted small">설정값은 파이프라인 탭에서 노드를 눌러 바꾸거나, 설정/연결 탭의 "고급: 전체 설정값"에서 바꿉니다.</p>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <Ico n="hist" />
            <span className="title">API · 연결 진단</span>
            <span className="sub">KIS REST/WS 호출 · 토큰 · r016 doctor</span>
          </div>
          <div className="card-actions">
            <button type="button" disabled={docBusy || !connected} onClick={() => void runDoctorCheck()}>
              {docBusy ? '진단 중…' : '진단 실행'}
            </button>
          </div>
        </div>
        <div className="card-body">
          {kisTel?.rest ? (
            <div className="diag-grid">
              <span>REST ({kisTel.rest.env}) <b>{fmtInt(kisTel.rest.calls)}회</b></span>
              <span>EGW00201 <b className={kisTel.rest.rateLimitHits > 0 ? 'warn-text' : ''}>{fmtInt(kisTel.rest.rateLimitHits)}회</b></span>
              <span>오류 <b className={kisTel.rest.errors > 0 ? 'warn-text' : ''}>{fmtInt(kisTel.rest.errors)}회</b></span>
              <span>토큰 만료 <b>{kisTel.rest.tokenExpiresAt ? new Date(kisTel.rest.tokenExpiresAt).toLocaleTimeString('ko-KR', { hour12: false }) : '-'}</b></span>
              {kisTel.ws && <span>WS 구독 <b>{kisTel.ws.subs}/{kisTel.ws.maxSubs}</b> · 끊김 {kisTel.ws.drops} · 재연결 {kisTel.ws.reconnects}</span>}
              {kisTel.rest.lastError && <span className="muted small">최근 오류: {kisTel.rest.lastError}</span>}
            </div>
          ) : (
            <p className="muted small">상단 KIS 세션 텔레메트리가 없거나 AutoBot 단독 모드입니다.</p>
          )}
          {doctor && (
            <div className="diag-doc">
              {doctor.error && <p className="err-text small">진단 실패: {doctor.error}</p>}
              {doctor.data && (
                <p className={doctor.data.ok ? 'muted small' : 'warn-text small'}>
                  {doctor.data.ok ? 'r016 doctor: 정상' : `r016 doctor 문제 ${doctor.data.problems.length}건`} · Python {doctor.data.python || '-'} · 코드 {doctor.data.code?.commit?.slice(0, 7) || '-'} · KIS 토큰(오늘) {doctor.data.kis_config?.token_today ? '있음' : '없음'}
                  {doctor.data.problems.length ? ` — ${doctor.data.problems.join(' / ')}` : ''}
                </p>
              )}
            </div>
          )}
        </div>
      </section>

      {getHtsAlerts()?.botAlertConfig && alertCfg && (
        <section className="card">
          <div className="card-head">
            <div>
              <Ico n="hist" />
              <span className="title">봇 · 주문 알림</span>
              <span className="sub">r003 중지 · 체결 · 손실 한도 · 주문 실패 (기본 꺼짐)</span>
            </div>
            <div className="card-actions">
              <button type="button" disabled={alertBusy} onClick={() => void runAlertTest()}>
                알림 테스트
              </button>
            </div>
          </div>
          <div className="card-body">
            <div className="diag-grid">
              <label className="check">
                <input
                  type="checkbox"
                  checked={alertCfg.enabled}
                  disabled={alertBusy}
                  onChange={(e) => void saveAlertCfg({ ...alertCfg, enabled: e.target.checked })}
                />
                실시간 알림 사용
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  checked={alertCfg.popup}
                  disabled={alertBusy || !alertCfg.enabled}
                  onChange={(e) => void saveAlertCfg({ ...alertCfg, popup: e.target.checked })}
                />
                화면 팝업
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  checked={alertCfg.sound}
                  disabled={alertBusy || !alertCfg.enabled}
                  onChange={(e) => void saveAlertCfg({ ...alertCfg, sound: e.target.checked })}
                />
                알림음
              </label>
              <label className="check" title="바닥 반등 설정에서 등록한 카카오톡 나에게 보내기 토큰을 사용합니다 (계좌번호/키 마스킹)">
                <input
                  type="checkbox"
                  checked={alertCfg.kakao}
                  disabled={alertBusy || !alertCfg.enabled}
                  onChange={(e) => void saveAlertCfg({ ...alertCfg, kakao: e.target.checked })}
                />
                카카오톡 나에게 보내기
              </label>
            </div>
            <div className="diag-grid" style={{ marginTop: 8 }}>
              {BOT_ALERT_KINDS.map((k: BotAlertKind) => (
                <label key={k} className="check">
                  <input
                    type="checkbox"
                    checked={alertCfg.kinds[k]}
                    disabled={alertBusy || !alertCfg.enabled}
                    onChange={(e) =>
                      void saveAlertCfg({
                        ...alertCfg,
                        kinds: { ...alertCfg.kinds, [k]: e.target.checked },
                      })
                    }
                  />
                  {BOT_ALERT_KIND_KO[k]}
                </label>
              ))}
            </div>
            {alertCfg.kinds.profitReach && (
              <ProfitAlertFields cfg={alertCfg} disabled={alertBusy || !alertCfg.enabled} onSave={(c) => void saveAlertCfg(c)} />
            )}
            {alertNote && <p className="muted small" style={{ marginTop: 8 }}>{alertNote}</p>}
            <BotAlertHistoryList items={alertHist} onClear={getHtsAlerts()?.botAlertHistoryClear ? () => void clearAlertHist() : undefined} />
          </div>
        </section>
      )}

      <section className="card">
        <div className="card-head">
          <div>
            <Ico n="hist" />
            <span className="title">최근 변경 이력</span>
            <span className="count">{history.length}건</span>
          </div>
        </div>
        {histErr && <p className="err-text small card-body">{histErr}</p>}
        <div className="table-wrap short">
          <table className="hist">
            <tbody>
              {history.map((h, i) => (
                <tr key={`${h.ts}-${i}`}>
                  <td className="t" title={isoShow(h.ts)}>
                    {timeOnly(h.ts)}
                  </td>
                  <td className="a">{ACTION_LABEL[h.action] || h.action}</td>
                  <td className="b muted">{h.by}</td>
                  <td className="c mono wrap">{historyText(h)}</td>
                </tr>
              ))}
              {!history.length && (
                <tr>
                  <td colSpan={4} className="muted center">
                    이력 없음
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

const pct1 = (v: number) => `${(v * 100).toFixed(1)}%`;

const kstDay = (t: number) => new Date(t + 9 * 3600_000).toISOString().slice(0, 10);
const two = (n: number) => String(n).padStart(2, '0');
/** "12-22 09:31:05" (local time) */
const alertTime = (t: number) => {
  const d = new Date(t);
  return `${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
};

/** [2026-12-22] (user: 매수 알림이 계속 왔는데 히스토리가 없다) the stored bot / order alerts (30 days, kept over a restart): kind and
 *  day filters, newest first */
export function BotAlertHistoryList({ items, onClear }: { items: BotAlertEvent[]; onClear?: () => void }) {
  const [kind, setKind] = useState<'' | BotAlertKind>('');
  const [today, setToday] = useState(true);
  const day = kstDay(Date.now());
  const shown = items.filter((e) => (!kind || e.kind === kind) && (!today || kstDay(e.at) === day));
  const todayCount = items.filter((e) => kstDay(e.at) === day).length;
  return (
    <div className="bot-alert-hist" style={{ marginTop: 10 }}>
      <div className="row" style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <b className="small">알림 기록</b>
        <span className="muted small">
          오늘 {todayCount}건 · 전체 {items.length}건 (최근 30일, 앱을 다시 켜도 남음)
        </span>
        <span className="seg">
          <button type="button" className={today ? 'on' : ''} onClick={() => setToday(true)}>오늘</button>
          <button type="button" className={!today ? 'on' : ''} onClick={() => setToday(false)}>전체</button>
        </span>
        <select value={kind} onChange={(e) => setKind(e.target.value as '' | BotAlertKind)} aria-label="알림 종류">
          <option value="">모든 종류</option>
          {BOT_ALERT_KINDS.map((k) => (
            <option key={k} value={k}>{BOT_ALERT_KIND_KO[k]}</option>
          ))}
        </select>
        {onClear && (
          <button type="button" className="ghost small" disabled={!items.length} onClick={onClear} style={{ marginLeft: 'auto' }}>
            기록 지우기
          </button>
        )}
      </div>
      <div style={{ maxHeight: 280, overflow: 'auto', marginTop: 6 }}>
        <table className="hist">
          <tbody>
            {shown.map((e) => (
              <tr key={e.id}>
                <td className="t mono" title={new Date(e.at).toLocaleString('ko-KR', { hour12: false })}>{alertTime(e.at)}</td>
                <td className={`a ${e.severity === 'error' ? 'err-text' : e.severity === 'warn' ? 'warn-text' : ''}`}>{BOT_ALERT_KIND_KO[e.kind] || e.kind}</td>
                <td className="c wrap">
                  <b>{e.title}</b>
                  {e.detail ? <span className="muted"> · {e.detail}</span> : null}
                </td>
              </tr>
            ))}
            {!shown.length && (
              <tr>
                <td colSpan={3} className="muted center">
                  {items.length ? '조건에 맞는 알림 없음' : '알림 기록 없음'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** [2026-11-12] one line: which Edge AI model the bot uses now, what it was trained on and how it did out of sample */
/** [2026-12-15] (user 2026-12-15) the profit alert's levels and scope - a bot holding of today that reached +N% over its buy price
 *  gives one alert per level (to take the profit by hand; the app never orders) */
function ProfitAlertFields({ cfg, disabled, onSave }: { cfg: BotAlertConfig; disabled: boolean; onSave: (c: BotAlertConfig) => void }) {
  const shown = cfg.profitPcts.join(', ');
  const [text, setText] = useState(shown);
  useEffect(() => setText(shown), [shown]);
  const apply = () => {
    const pcts = normalizeProfitPcts(text);
    setText(pcts.join(', '));
    if (pcts.join(',') !== cfg.profitPcts.join(',')) onSave({ ...cfg, profitPcts: pcts });
  };
  return (
    <div className="diag-grid" style={{ marginTop: 8 }}>
      <label title="오늘 봇이 산 보유분의 현재가가 매수가보다 이 비율 이상 오르면 알립니다 (비율마다 한 번, 쉼표로 여러 개, 0.1~30%)">
        익절 알림 기준 +
        <input
          type="text"
          inputMode="decimal"
          value={text}
          disabled={disabled}
          style={{ width: 90, margin: '0 4px' }}
          onChange={(e) => setText(e.target.value)}
          onBlur={apply}
          onKeyDown={(e) => e.key === 'Enter' && apply()}
        />
        %
      </label>
      <label title="알림을 받을 봇 보유분">
        대상{' '}
        <select value={cfg.profitScope} disabled={disabled} onChange={(e) => onSave({ ...cfg, profitScope: e.target.value === 'bot' ? 'bot' : 'vwap' })}>
          <option value="vwap">VWAP 매수분만</option>
          <option value="bot">봇 매수분 전체</option>
        </select>
      </label>
      <span className="muted small">매수가(오늘 산 봇 보유분의 평균) 대비 등락률 (수수료 · 세금 전) · 20초마다 확인 · 알림만, 자동 주문 없음</span>
    </div>
  );
}

function EdgeModelLine({ m, tradeMode, filterOn = true }: { m: EdgeModelInfo | null; tradeMode: TradeMode; filterOn?: boolean }) {
  if (!m) return <span className="muted small">Edge AI 모델: 배포된 모델 없음 (runtime/edge_ai/current_meta.json)</span>;
  const use =
    m.role === 'trade'
      ? tradeMode === 'edge' ? '매수 신호로 사용 중' : tradeMode === 'rules+paper' ? '가상 매매에 사용 중' : 'Edge AI 매매용 (지금은 사용 안 함)'
      : tradeMode === 'edge' ? '매수 신호로 사용 중'
      // [2026-11-27] filterOn = the server's buy list still has the Edge AI filter (_020); it was left out of the check on 2026-11-27
      : filterOn ? (tradeMode === 'rules+paper' ? '매수 필터(_020) + 가상 매매에 사용 중' : '매수 필터(_020)에 사용 중')
      : tradeMode === 'rules+paper' ? '가상 매매에 사용 중 (규칙 매매 필터 _020 은 제외됨)' : '사용 안 함 (규칙 매매 필터 _020 은 제외됨)';
  const detail = [
    `모델 ${m.modelId} (생성 ${m.created.replace('T', ' ')})`,
    `학습 대상: ${edgeLabelKo(m)}${m.horizon && m.target === 'y_tp' ? ` · 당일 장 마감까지 관찰` : ''}`,
    `데이터셋 ${m.dataset || '-'} · ${m.nDays ?? '?'}일 · 최종 학습 구간 ${m.trainRange || '-'}`,
    `매수 기준 ${edgeCutText(m.threshold, m.noTrade)} · 검증 AUC ${m.aucOos === null ? '-' : m.aucOos.toFixed(3)}`,
    m.noTrade ? '매수 기준 없음: 검증 구간에서 기대 순손익이 0보다 큰 기준이 없어 Edge AI 실매매는 매수하지 않습니다. 매일 재학습 때 다시 판단합니다.' : '',
    m.noTrade && m.role === 'trade' ? '가상 매매는 r001 EDGE_PAPER_EXPLORE_TOP_PCT 가 0보다 크면 확률 상위 N% 로 탐색 매수합니다 (성능 확인용, 실주문 없음).' : '',
    m.oosTop.length
      ? `검증 구간 확률 상위 N%: ${m.oosTop.map((r) => `${r.topPct === 100 ? '전체' : `상위 ${r.topPct}%`} ${r.meanNet.toFixed(3)}% (${r.n.toLocaleString()}건)`).join(' · ')}`
      : '',
    m.role === 'trade' ? 'Edge AI 매매 전용 모델입니다 (runtime/edge_ai/trade). 규칙 매매의 매수 필터(_020)는 예전 모델(runtime/edge_ai/current_meta.json)을 그대로 씁니다.' : '',
    m.kept && m.base ? `검증 구간 순손익: 통과 ${m.kept.n.toLocaleString()}건 ${m.kept.meanNet.toFixed(3)}% / 전체 ${m.base.n.toLocaleString()}건 ${m.base.meanNet.toFixed(3)}%` : '',
    m.runKept && m.runBase
      ? `손절 전 도달률(통과 / 전체): +2% ${pct1(m.runKept.tp2)} / ${pct1(m.runBase.tp2)} · +3% ${pct1(m.runKept.tp3)} / ${pct1(m.runBase.tp3)} · +5% ${pct1(m.runKept.tp5)} / ${pct1(m.runBase.tp5)} · 손절 ${pct1(m.runKept.stopped)} / ${pct1(m.runBase.stopped)}`
      : '',
    m.promoted ? '승격됨: 검증 구간에서 통과 진입의 순손익이 0보다 컸습니다.' : '승격 안 됨: 검증 구간에서 통과 진입의 순손익이 0보다 크지 않았습니다.',
    '봇은 이 파일이 바뀌면 1분 안에 새 모델을 읽습니다 (재시작 불필요).',
  ]
    .filter(Boolean)
    .join('\n');
  return (
    <span className="muted small edge-model" title={detail}>
      Edge AI 모델 <b className="mono">{m.modelId}</b> · {edgeLabelKo(m)} · 매수 기준 {edgeCutText(m.threshold, m.noTrade)}
      {m.runKept ? ` · +2% 도달 ${pct1(m.runKept.tp2)}` : ''} · <span className={m.promoted ? '' : 'warn-text'}>{m.promoted ? '승격됨' : '승격 안 됨'}</span> · {use}
    </span>
  );
}

const EXIT_KO: Record<PaperExitKind, string> = { tp: '익절', sl: '손절', horizon: '보유 시간' };
/** [2026-11-25] one labelled field of the exit editors: label on top, sign + input + unit below (design mock) */
function ExitField({ kind, label, sign, unit, bad, has, wide, children }: { kind: string; label: string; sign?: string; unit: string; bad: boolean; has: boolean; wide?: boolean; children: ReactNode }) {
  return (
    <label className={`xf xf-${kind}${has ? ' has' : ''}${bad ? ' bad' : ''}${wide ? ' wide' : ''}`}>
      <span className="xf-lab">
        <i />
        {label}
      </span>
      <span className="xf-row">
        {sign && <em>{sign}</em>}
        {children}
        <u>{unit}</u>
      </span>
    </label>
  );
}
const EXIT_SIGN: Record<PaperExitKind, string> = { tp: '+', sl: '−', horizon: '' };
const EXIT_UNIT: Record<PaperExitKind, string> = { tp: '%', sl: '%', horizon: '분' };
const EXIT_LAB: Record<PaperExitKind, string> = { tp: '익절', sl: '손절', horizon: '보유' };
/** "+2%" / "-1.77%" / "400분" */
const exitText = (k: PaperExitKind, v: number | null | undefined): string =>
  v === null || v === undefined ? '?' : k === 'tp' ? `+${v}%` : k === 'sl' ? `-${v}%` : `${v}분`;

/** [2026-12-04] 매매 시간 per method (user 2026-12-04) */
const HOURS_METHODS: NxtMethod[] = ['rule', 'edge', 'vwap'];
const METHOD_HOURS_KO: Record<NxtMethod, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매' };
/** [2026-12-09] (user 2026-12-09) the 매매 시간 row is a draft until 적용 */
interface HoursDraft {
  mode: 'bulk' | 'each';
  sessions: Record<NxtMethod, MethodSessions>;
}
const HOURS_MODE_KO: Record<'bulk' | 'each', string> = { bulk: '일괄', each: '개별' };
const SESSION_NOTE: Record<TradeSession, string> = {
  pre: 'NXT 프리마켓 - 보유분 매도 · 청산 (VWAP 는 장전 신규 매수 08:00~08:40 도)',
  regular: '정규장 신규 매수 - 끄면 새로 사지 않고 보유분의 손절 · 익절 · 청산만 합니다',
  after: 'NXT 애프터마켓 - 보유분 매도 · 19:59:50 당일 청산 (VWAP 는 장후 신규 매수 15:35~19:30 도)',
};
/** [2026-12-04] the rule trade's two boxes */
const RULE_VARIANT_SHORT: Record<RuleVariant, string> = { normal: '지금까지의 조건값 (세부 설정 저장값 포함)', extended: '상승 초입 매수용 조건값 묶음 (백테스트 초기값)' };

/** [2026-12-03] how holdings end the day under the stored 매매 시간 + 당일 청산 (for the exit dialogs) */
function useCloseText(m: NxtMethod): string {
  const control = useStore((s) => s.control);
  const dc = control.strategySell?.[m]?.dayClose ?? control.dayClose;
  return closeTextOf(methodNxtOn(control.nxt, m), dc ? dc.effective !== 'false' : true);
}

/** [2026-12-06] the Edge AI exits in use, read only (user 2026-12-06: the hand-set values are deleted, the learned ones are used): the
 *  label of the Edge AI model in use (trade model, else the filter model) - the server's g062 walk-forward search chose it and g014
 *  trained on it; the paper runner (r022) and the edge sells (r006 _e10~_e12) read the same label. No model: the server's safety
 *  values (EDGE_TP_PCT / EDGE_SL_PCT / EDGE_MAX_HOLD_MINUTES) for held positions, no new buys. */
function EdgeExitLearned({ model }: { model: EdgeModelInfo | null | undefined }) {
  const text = edgeExitLearnedText(model);
  return (
    <div
      className="tm-notes"
      title={
        'Edge AI 청산 기준 - 학습으로 정한 값 (Edge AI 실주문. 가상 매매도 서버 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT 가 0 이면 이 값).\n' +
        // [2026-12-12] (user) the paper buys use fixed tp / sl (the trailing rule is switched off)
        '가상 매매는 서버 EDGE_PAPER_EXIT_TP_PCT / _SL_PCT (기본 익절 +6% / 손절 -3.5%, 보유 시간은 학습 값), EDGE_PAPER_TRAIL_EXIT 를 켜면 트레일링 규칙 - 가상 매매 탭 상단에 표시.\n' +
        '지수 급락 개장(시가 -EDGE_CRASH_OPEN_GAP_PCT% 이하, 기본 -2%) 시 손절은 EDGE_CRASH_OPEN_SL_PCT%(기본 -1.5%)로 축소 적용됩니다.\n' +
        '서버 g062 가 익절 / 손절 / 보유 시간 후보를 walk-forward 로 검증해 고르고, g014 가 그 값으로 모델을 학습합니다. 앱에서 바꾸지 않습니다.\n' +
        '새 모델은 Edge AI 재학습 후 r003 이 1분 안에 다시 읽습니다 (새 가상 매수부터, 이미 있는 가상 보유는 매수 때 값 그대로).'
      }
    >
      {model === undefined ? (
        <span className="muted small">모델 정보를 읽는 중…</span>
      ) : text ? (
        <span>
          {text} <span className="muted small">· 학습 값 (모델 {model!.role === 'trade' ? 'Edge AI 매매' : '규칙 필터'} {model!.created.slice(0, 10)}){model!.noTrade ? ' · 지금 모델은 매수 안 함 (검증된 기대 수익 없음)' : ''}</span>
        </span>
      ) : (
        <span className="badge-warn">모델 라벨을 읽지 못했습니다 - 서버 안전값(EDGE_TP_PCT 등)으로 보유분만 청산, 신규 매수 없음</span>
      )}
    </div>
  );
}

/** [2026-11-25] what closes rule-strategy positions without any extra bound (user: tell the built-in exits), by 자동 매도 */
const ruleExitDefaultText = (mode: AutoSellMode): string =>
  mode === 'all'
    ? '기본: 적응형 청산 엔진 - 분할 익절(일반 +2 / +3 / +4%, 급등 +3 / +4 / +5%) · 고점 되돌림 트레일링 · 올리기만 하는 손절 · 시간 손절 · 15:15 청산, 당일 청산 15:20'
    : mode === 'stop_only'
      ? '기본: 순손익 -2% 손절만 자동 (자동 매도 = 손절만) - 익절·당일 청산은 직접'
      : '기본: 자동 청산 없음 (자동 매도 = 끔) - 모든 매도를 직접';
/** [2026-11-25] the same built-in exits as chips (design mock): [label, coloured value] */
const RULE_EXIT_CHIPS: Record<AutoSellMode, { title: string; chips: [string, string?][] }> = {
  all: {
    title: '적응형 청산 엔진',
    chips: [['분할 익절 · 일반', '+2 / +3 / +4%'], ['급등', '+3 / +4 / +5%'], ['고점 되돌림 트레일링'], ['올리기만 하는 손절'], ['시간 손절'], ['강제 청산', '15:15'], ['당일 청산', '15:20']],
  },
  stop_only: { title: '손절만 자동 (자동 매도 = 손절만)', chips: [['순손익 손절', '-2%'], ['익절 · 당일 청산은 직접']] },
  off: { title: '자동 청산 없음 (자동 매도 = 끔)', chips: [['모든 매도를 직접']] },
};
const RULE_EXIT_DEFAULT_TITLE =
  '기본 청산 방식 (해당 전략 매도 설정의 자동 매도에 따름). ' +
  '전체 자동: 적응형 청산 엔진(분할 익절·고점 되돌림 트레일링·올리기만 하는 손절·시간 손절·15:15 강제 청산). ' +
  '손절만: 비용 포함 순손익 -2% 에서만 매도. 끔: 자동 매도 없음.';
const ADAPTIVE_DEFAULT_TITLE =
  '적응형 청산 엔진 (r024): 급등 / 일반 레짐 구분, 3단계 분할 익절, 고점 되돌림 2단계 트레일링, 올리기만 하는 손절, 시간 손절, 15:15 강제 청산.\n' +
  '자동 매도가 전체 자동일 때 작동하며, 익절 3단계·손절 최소/최대(%) 값을 전략별로 직접 설정할 수 있습니다. r003 재시작 후 적용.';

function AdaptiveExitBox({
  strategy,
  st,
  sellMode,
  hoursAll,
  dayCloseOn,
  disabled,
  fallbackNode,
}: {
  strategy: ControlStrategy;
  st: AdaptiveExitState | undefined;
  sellMode: AutoSellMode;
  hoursAll: boolean;
  dayCloseOn: boolean;
  disabled: boolean;
  fallbackNode?: ReactNode;
}) {
  const fromState = (): Record<AdaptiveExitField, string> =>
    Object.fromEntries(ADAPTIVE_EXIT_FIELDS.map((f) => [f, st ? String(st[f].effective) : ''])) as Record<AdaptiveExitField, string>;
  const [text, setText] = useState(fromState);
  const [saving, setSaving] = useState(false);
  const stKey = st ? ADAPTIVE_EXIT_FIELDS.map((f) => st[f].effective).join(',') : '';
  useEffect(() => setText(fromState()), [strategy, stKey]); // eslint-disable-line react-hooks/exhaustive-deps

  if (sellMode !== 'all') {
    const info = RULE_EXIT_CHIPS[sellMode];
    return (
      <div className="tm-inset" title={ADAPTIVE_DEFAULT_TITLE}>
        <div className="tm-inset-t">
          <i className="sdot warn" />
          {info.title}
        </div>
        <div className="chips">
          {info.chips.map(([label, val]) => (
            <span key={label + (val || '')} className="chip">
              {label}
              {val && <b className={val.startsWith('-') ? 'dn' : val.startsWith('+') ? 'up' : ''}>{val}</b>}
            </span>
          ))}
        </div>
      </div>
    );
  }
  if (!st) {
    if (fallbackNode) return <>{fallbackNode}</>;
    const info = RULE_EXIT_CHIPS.all;
    return (
      <div className="tm-inset" title={RULE_EXIT_DEFAULT_TITLE}>
        <div className="tm-inset-t">
          <i className="sdot ok" />
          {info.title}
        </div>
        <div className="chips">
          {info.chips
            .map(([label, v]) => [label, label === '당일 청산' ? closeChipOf(hoursAll, dayCloseOn) : label === '강제 청산' && (hoursAll || !dayCloseOn) ? (dayCloseOn ? '15:15 (NXT 종목 제외)' : '안 함') : v] as [string, string?])
            .map(([label, val]) => (
              <span key={label + (val || '')} className="chip">
                {label}
                {val && <b className={val.startsWith('-') ? 'dn' : val.startsWith('+') ? 'up' : ''}>{val}</b>}
              </span>
            ))}
        </div>
      </div>
    );
  }

  const vals = Object.fromEntries(ADAPTIVE_EXIT_FIELDS.map((f) => [f, adaptiveExitInput(text[f])])) as Record<AdaptiveExitField, number | null>;
  const err = adaptiveExitError(vals);
  const changed = !err && ADAPTIVE_EXIT_FIELDS.some((f) => vals[f] !== st[f].effective);
  const pending = ADAPTIVE_EXIT_FIELDS.some((f) => st[f].running !== null && (st[f].pending || st[f].running !== st[f].effective));
  const save = async () => {
    if (!changed || err) return;
    const v = vals as Record<AdaptiveExitField, number>;
    const ask =
      `${CONTROL_STRATEGY_KO[strategy]} 적응형 청산 엔진 기준\n\n` +
      `일반 분할 익절: +${v.tpNormal1}% / +${v.tpNormal2}% / +${v.tpNormal3}%\n` +
      `급등 분할 익절: +${v.tpSurge1}% / +${v.tpSurge2}% / +${v.tpSurge3}%\n` +
      `손절 범위: -${v.slMin}% ~ -${v.slMax}%\n\n` +
      `r003 재시작 후부터 적용됩니다. 바꿀까요?`;
    if (!window.confirm(ask)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet(adaptiveExitChanges(strategy, v), { quick: true });
      if (!r.ok || Object.keys(r.data?.rejected || {}).length) {
        window.alert(`${CONTROL_STRATEGY_KO[strategy]} 적응형 청산 설정을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
      }
    } finally {
      setSaving(false);
    }
  };
  const numField = (f: AdaptiveExitField, kind: 'tp' | 'sl', label: string, sign: string) => (
    <ExitField kind={kind} label={label} sign={sign} unit="%" bad={vals[f] === null} has={text[f].trim() !== ''}>
      <input
        type="text"
        inputMode="decimal"
        value={text[f]}
        disabled={disabled || saving}
        aria-invalid={vals[f] === null}
        onChange={(e) => setText((t) => ({ ...t, [f]: e.target.value }))}
        onKeyDown={(e) => e.key === 'Enter' && void save()}
      />
    </ExitField>
  );
  const closeChip = closeChipOf(hoursAll, dayCloseOn);
  const forceChip = hoursAll || !dayCloseOn ? (dayCloseOn ? '15:15 (NXT 종목 제외)' : '안 함') : '15:15';
  return (
    <div className="tm-inset ax-box" title={ADAPTIVE_DEFAULT_TITLE}>
      <div className="tm-inset-t">
        <i className="sdot ok" />
        적응형 청산 엔진
      </div>
      <div className="ax-group">
        <span className="ax-glab">분할 익절 · 일반</span>
        <div className="ax-3col">
          {numField('tpNormal1', 'tp', '1차', '+')}
          {numField('tpNormal2', 'tp', '2차', '+')}
          {numField('tpNormal3', 'tp', '3차', '+')}
        </div>
      </div>
      <div className="ax-group">
        <span className="ax-glab">분할 익절 · 급등</span>
        <div className="ax-3col">
          {numField('tpSurge1', 'tp', '1차', '+')}
          {numField('tpSurge2', 'tp', '2차', '+')}
          {numField('tpSurge3', 'tp', '3차', '+')}
        </div>
      </div>
      <div className="ax-group">
        <span className="ax-glab">손절 범위</span>
        <div className="ax-sl-row">
          {numField('slMin', 'sl', '최소', '−')}
          {numField('slMax', 'sl', '최대', '−')}
          <button type="button" className="xf-apply" disabled={disabled || saving || !changed || !!err} onClick={() => void save()}>
            적용
          </button>
        </div>
      </div>
      {(changed || err || pending) && (
        <div className="tm-notes">
          {err && <span className="badge-warn">{err}</span>}
          {!err && changed && <span className="dirty-note">변경 사항이 있습니다 · 적용을 눌러 저장</span>}
          {pending && (
            <span className="badge-warn">
              → r003 재시작 후 적용 (실행 중: 일반 +{(st.tpNormal1.running ?? st.tpNormal1.effective)}/+{(st.tpNormal2.running ?? st.tpNormal2.effective)}/+{(st.tpNormal3.running ?? st.tpNormal3.effective)}% · 손절 −{(st.slMin.running ?? st.slMin.effective)}~−{(st.slMax.running ?? st.slMax.effective)}%)
            </span>
          )}
        </div>
      )}
      <div className="chips">
        <span className="chip">고점 되돌림 트레일링</span>
        <span className="chip">올리기만 하는 손절</span>
        <span className="chip">시간 손절</span>
        <span className="chip">
          강제 청산 <b>{forceChip}</b>
        </span>
        <span className="chip">
          당일 청산 <b>{closeChip}</b>
        </span>
      </div>
    </div>
  );
}

/** [2026-11-25] optional per-strategy TP/SL/Horizon bounds (빈칸 = 0 = 미적용, or allowZero=false on older VWAP servers) */
function RuleExitEdit({ strategy = 'rule', st, disabled, allowZero = true }: { strategy?: ControlStrategy; st: PaperExitState; disabled: boolean; allowZero?: boolean }) {
  const closeText = useCloseText(strategy);
  const fromState = (): Record<PaperExitKind, string> => ({
    tp: st.tp.effective > 0 ? String(st.tp.effective) : '',
    sl: st.sl.effective > 0 ? String(st.sl.effective) : '',
    horizon: st.horizon.effective > 0 ? String(st.horizon.effective) : '',
  });
  const [text, setText] = useState(fromState);
  const [saving, setSaving] = useState(false);
  const stKey = PAPER_EXIT_KINDS.map((k) => st[k].effective).join(',');
  useEffect(() => setText(fromState()), [strategy, stKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const vals = { tp: paperExitInput('tp', text.tp), sl: paperExitInput('sl', text.sl), horizon: paperExitInput('horizon', text.horizon) };
  const bad = PAPER_EXIT_KINDS.filter((k) => vals[k] === null || (!allowZero && vals[k] === 0));
  const changed = !bad.length && PAPER_EXIT_KINDS.some((k) => vals[k] !== st[k].effective);
  const pending = PAPER_EXIT_KINDS.some((k) => st[k].running !== null && (st[k].pending || st[k].running !== st[k].effective));
  const meaning = (k: PaperExitKind, v: number) => (v > 0 ? exitText(k, v) : '미적용');
  const what = `${CONTROL_STRATEGY_KO[strategy]} ${strategy === 'vwap' && !allowZero ? '청산 기준' : '추가 청산 기준'}`;
  const save = async () => {
    if (!changed) return;
    const v = vals as Record<PaperExitKind, number>;
    const lines = PAPER_EXIT_KINDS.map((k) => `${EXIT_KO[k]}: ${meaning(k, v[k])}`).join('\n');
    const note = strategy === 'vwap' ? vwapExitNote(closeText, allowZero) : strategy === 'rule' ? COMMON_EXIT_NOTE : strategyExtraExitNote(strategy, closeText);
    const ask = `${what}\n\n${lines}\n\n${note}\n이미 보유한 종목에도 적용됩니다. 바꿀까요?`;
    if (!window.confirm(ask)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet(strategyExitChanges(strategy, v), { quick: true });
      if (!r.ok || Object.keys(r.data?.rejected || {}).length) {
        window.alert(`${what}을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
      }
    } finally {
      setSaving(false);
    }
  };
  const box = (k: PaperExitKind) => (
    <ExitField kind={k} label={EXIT_LAB[k]} sign={EXIT_SIGN[k]} unit={EXIT_UNIT[k]} bad={vals[k] === null || (!allowZero && vals[k] === 0)} has={text[k].trim() !== ''}>
      <input
        type="text"
        inputMode="decimal"
        value={text[k]}
        placeholder={!allowZero ? '필수' : '없음'}
        disabled={disabled || saving}
        aria-invalid={vals[k] === null || (!allowZero && vals[k] === 0)}
        onChange={(e) => setText((t) => ({ ...t, [k]: e.target.value }))}
        onKeyDown={(e) => e.key === 'Enter' && void save()}
      />
    </ExitField>
  );
  return (
    <div className="xf-wrap" title={`${what}. 가격 기준(수수료 제외). 익절·손절 0~30%, 보유 시간 0~720분`}>
      <div className="xf-set">
        {box('tp')}
        {box('sl')}
        {box('horizon')}
        <button className="xf-apply" disabled={disabled || saving || !changed} onClick={() => void save()}>
          적용
        </button>
      </div>
      <div className="tm-notes">
      {changed && <span className="dirty-note">변경 사항이 있습니다 · 적용을 눌러 저장</span>}
      {bad.length > 0 && <span className="badge-warn">{bad.map((k) => EXIT_KO[k]).join(', ')} 값 확인</span>}
      {pending && (
        <span className="badge-warn">
          → r003 재시작 후 적용 (실행 중: {PAPER_EXIT_KINDS.map((k) => meaning(k, st[k].running ?? st[k].effective)).join(' / ')})
        </span>
      )}
      </div>
    </div>
  );
}

const LIMIT_MONEY: Record<EdgeLiveLimitKind, boolean> = { order: true, positions: false, entries: false, loss: true };
const limitText = (k: EdgeLiveLimitKind, raw: string): string => {
  if (!LIMIT_MONEY[k]) return raw;
  const digits = raw.replace(/[^\d]/g, '');
  return digits ? Number(digits.slice(0, 15)).toLocaleString('ko-KR') : '';
};

function OrderLimitsBox({
  strategy,
  liveMode,
  pair,
  statusSummary,
  disabled,
  sharedNote,
}: {
  strategy: ControlStrategy;
  liveMode: boolean;
  pair: StrategyLimitsPair | undefined;
  statusSummary: ReturnType<typeof parseEdgeLiveSummary>;
  disabled: boolean;
  /** (user 2026-12-21) another method's card showing these values (VWAP 회복 모멘텀 = the VWAP limits): said in the label */
  sharedNote?: string;
}) {
  const st = liveMode ? pair?.live : pair?.paper;
  const fromState = (s: EdgeLiveLimits | null | undefined): Record<EdgeLiveLimitKind, string> => ({
    order: s ? limitText('order', String(s.order.effective)) : '',
    positions: s ? String(s.positions.effective) : '',
    entries: s ? String(s.entries.effective) : '',
    loss: s ? limitText('loss', String(s.loss.effective)) : '',
  });
  const [text, setText] = useState(() => fromState(st));
  const [saving, setSaving] = useState(false);
  const stKey = st ? EDGE_LIVE_LIMIT_KINDS.map((k) => st[k].effective).join(',') : '';
  useEffect(() => setText(fromState(st)), [strategy, liveMode, stKey]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!st) return null;

  const title = liveMode ? '실제 주문 한도' : '가상 주문 한도';
  const who = CONTROL_STRATEGY_KO[strategy];
  const vals = Object.fromEntries(EDGE_LIVE_LIMIT_KINDS.map((k) => [k, strategyLimitInput(strategy, liveMode, k, text[k])])) as Record<EdgeLiveLimitKind, number | null>;
  const bad = EDGE_LIVE_LIMIT_KINDS.filter((k) => vals[k] === null);
  const changed = !bad.length && EDGE_LIVE_LIMIT_KINDS.some((k) => vals[k] !== st[k].effective);
  const pending = EDGE_LIVE_LIMIT_KINDS.some((k) => st[k].running !== null && (st[k].pending || st[k].running !== st[k].effective));
  const show = (k: EdgeLiveLimitKind, v: number) => `${EDGE_LIVE_LIMIT_KO[k]} ${v.toLocaleString('ko-KR')}${EDGE_LIVE_LIMIT_UNIT[k]}`;
  const save = async () => {
    if (!changed) return;
    const v = vals as Record<EdgeLiveLimitKind, number>;
    const lines = EDGE_LIVE_LIMIT_KINDS.map((k) => show(k, v[k])).join('\n');
    if (!window.confirm(`${who} ${title}\n\n${lines}\n\n한도에 닿으면 그날 ${who} 신규 ${liveMode ? '실전' : '가상'} 매수를 멈춥니다(보유분 청산은 계속).\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet(strategyLimitChanges(strategy, liveMode, v), { quick: true });
      if (!r.ok || Object.keys(r.data?.rejected || {}).length) {
        window.alert(`${who} ${title}를 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
      }
    } finally {
      setSaving(false);
    }
  };
  const box = (k: EdgeLiveLimitKind) => {
    const [lo, hi] = limitRangeFor(strategy, liveMode, k);
    return (
      <ExitField kind={`lim-${k}`} label={EDGE_LIVE_LIMIT_KO[k]} unit={EDGE_LIVE_LIMIT_UNIT[k]} bad={vals[k] === null} has={false} wide={k === 'order' || k === 'loss'}>
        <input
          type="text"
          inputMode="numeric"
          value={text[k]}
          disabled={disabled || saving}
          aria-invalid={vals[k] === null}
          title={`${lo.toLocaleString('ko-KR')} ~ ${hi.toLocaleString('ko-KR')}${EDGE_LIVE_LIMIT_UNIT[k]}`}
          onChange={(e) => setText((t) => ({ ...t, [k]: limitText(k, e.target.value) }))}
          onKeyDown={(e) => e.key === 'Enter' && void save()}
        />
      </ExitField>
    );
  };
  return (
    <div className="tm-sec tm-limits">
      <div className="tm-lab">
        {title} <i>{sharedNote ? `${sharedNote} · ` : ''}한도에 닿으면 그날 {liveMode ? '신규 실전 매수 중단' : '신규 가상 매수 중단'}</i>
      </div>
      <div className="xf-wrap">
        <div className="lim">
          <div className="lim-fields">
            {box('order')}
            {box('positions')}
            {box('entries')}
            {box('loss')}
          </div>
          <div className="lim-foot">
            <span className="lim-status">
              {statusSummary && (
                <span className={statusSummary.unpricedSells > 0 ? 'badge-warn' : 'muted small'} title={`${who} ${liveMode ? '실제 매매' : '가상 매매'}의 오늘 현황`}>
                  현황: {edgeLiveSummaryText(statusSummary, st.entries.running ?? st.entries.effective)}
                </span>
              )}
            </span>
            <button type="button" className="xf-apply" disabled={disabled || saving || !changed} onClick={() => void save()}>
              적용
            </button>
          </div>
        </div>
        <div className="tm-notes">
          {changed && <span className="dirty-note">변경 사항이 있습니다 · 적용을 눌러 저장</span>}
          {bad.length > 0 && <span className="badge-warn">{bad.map((k) => EDGE_LIVE_LIMIT_KO[k]).join(', ')} 값 확인</span>}
          {pending && (
            <span className="badge-warn">
              → r003 재시작 후 적용 (실행 중: {EDGE_LIVE_LIMIT_KINDS.map((k) => show(k, st[k].running ?? st[k].effective)).join(' / ')})
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

function StrategySellBox({
  strategy,
  sell,
  hoursAll,
  edgeLiveOn,
  vwapLiveOn,
  hasPerStrategySell,
  edgeSellNote,
  disabled,
  onChanged,
  sharedNote,
}: {
  strategy: ControlStrategy;
  sell: StrategySellState;
  hoursAll: boolean;
  edgeLiveOn: boolean;
  vwapLiveOn: boolean;
  hasPerStrategySell: boolean;
  edgeSellNote?: string;
  disabled: boolean;
  onChanged: () => void;
  /** (user 2026-12-21) shown in another method's card (VWAP 회복 모멘텀 = the VWAP sell settings): said in the label */
  sharedNote?: string;
}) {
  const [saving, setSaving] = useState(false);
  const keys = STRATEGY_SELL_KEYS[strategy];
  const who = CONTROL_STRATEGY_KO[strategy];
  const sellMode = autoSellOf(sell.mode?.effective);
  const sellRunning = autoSellOf(sell.mode?.running ?? sell.mode?.effective);
  const sellPending = !!sell.mode && sell.mode.running !== null && (sell.mode.pending || sellRunning !== sellMode);
  const scopeMode = autoSellScopeOf(sell.scope?.effective);
  const scopeRunning = autoSellScopeOf(sell.scope?.running ?? sell.scope?.effective);
  const scopePending = !!sell.scope && sell.scope.running !== null && (sell.scope.pending || scopeRunning !== scopeMode);
  const dcSt = sell.dayClose;
  const dcOn = dcSt ? dcSt.effective !== 'false' : true;
  const dcPending = !!dcSt && dcSt.running !== null && (dcSt.running !== 'false') !== dcOn;
  const closeStr = closeTextOf(hoursAll, dcOn);

  const setSellMode = async (next: AutoSellMode) => {
    if (next === sellMode || !sell.mode) return;
    if (next !== 'all') {
      if (strategy === 'edge' && edgeLiveOn) {
        window.alert('Edge AI 실제 매매가 켜져 있어 Edge AI 자동 매도를 바꿀 수 없습니다.\n먼저 Edge AI 매매의 "실제 매매"를 끈 뒤 바꾸세요.');
        return;
      }
      if (strategy === 'vwap' && vwapLiveOn) {
        window.alert('VWAP 실제 매매가 켜져 있어 VWAP 자동 매도를 바꿀 수 없습니다.\n먼저 VWAP 매매의 "실제 매매"를 끈 뒤 바꾸세요.');
        return;
      }
      if (strategy === 'rule' && !hasPerStrategySell && edgeLiveOn) {
        window.alert('Edge AI 실제 매매가 켜져 있어 자동 매도를 바꿀 수 없습니다.\n먼저 Edge AI 매매의 "실제 매매"를 끈 뒤 바꾸세요.');
        return;
      }
    }
    const text =
      next === 'all'
        ? `${who} 보유분의 익절·트레일링·손절을 자동으로 하고, ${closeStr}.\n적응형 청산 엔진이 매도를 판정합니다.`
        : next === 'stop_only'
          ? '수수료+거래세 포함 순손익 -2% 손절만 자동으로 매도합니다.\n익절·트레일링·당일 청산은 하지 않으므로 직접 매도해야 합니다.'
          : '어떤 매도도 하지 않습니다(손절 포함). 모든 매도를 직접 해야 합니다.';
    const extraNote = strategy === 'rule' && !hasPerStrategySell && edgeSellNote ? `\n\n단, ${edgeSellNote}` : '';
    if (!window.confirm(`${who} 자동 매도: ${AUTO_SELL_KO[next]}\n\n${text}${extraNote}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet({ [keys.mode]: next }, { quick: true });
      if (!r.ok || Object.keys(r.data?.rejected || {}).length) {
        window.alert(`${who} 자동 매도 설정을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
      } else onChanged();
    } finally {
      setSaving(false);
    }
  };

  const setScope = async (next: AutoSellScope) => {
    if (next === scopeMode || !sell.scope) return;
    const text =
      next === 'all'
        ? `${who}가 관리하는 종목은 계좌 수량 전부를 자동 매도합니다.\nMTS 등으로 직접 매수한 수량도 함께 팔립니다.`
        : `${who}가 매수한 수량만 자동 매도합니다.\n직접 매수한 수량은 남기며, 전부 직접 매수한 종목은 매도 평가를 하지 않습니다.`;
    if (!window.confirm(`${who} 자동 매도 대상: ${AUTO_SELL_SCOPE_KO[next]}\n\n${text}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet({ [keys.scope]: next }, { quick: true });
      if (!r.ok || Object.keys(r.data?.rejected || {}).length) {
        window.alert(`${who} 자동 매도 대상을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
      } else onChanged();
    } finally {
      setSaving(false);
    }
  };

  const setDayClose = async (on: boolean) => {
    if (!dcSt || on === dcOn) return;
    const settlement = on && strategy === 'rule' ? '\n한국시간 20시 이후 적용 시 오늘 가상 보유분을 KRX 확정 종가로 정산합니다.' : '';
    if (!window.confirm(`${who} 당일 청산 ${on ? '켬' : '끔'}\n\n${closeTextOf(hoursAll, on)}.${settlement}\n실행 중인 봇에는 r003 재시작 후 적용됩니다. 바꿀까요?`)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet({ [keys.dayClose]: on }, { quick: true });
      const rejection = r.data?.rejected?.[keys.dayClose];
      if (!r.ok || rejection) {
        window.alert(`${who} 당일 청산 설정을 바꾸지 못했습니다: ${rejection || r.error || '알 수 없는 오류'}`);
        return;
      }
      if (r.data?.paper_closed !== undefined) {
        window.alert(`가상 보유 ${r.data.paper_closed}건을 오늘 KRX 확정 종가로 정산했습니다.`);
      }
      onChanged();
    } finally {
      setSaving(false);
    }
  };

  const off = disabled || saving;
  return (
    <div className="tm-sec tm-sell">
      <div className="tm-lab">
        매도 설정 <i>{sharedNote ? `${sharedNote} · ` : ''}자동 매도 · 대상 · 당일 청산</i>
      </div>
      <div className="sel-grid">
        <label className="sel-field" title={`r003 재시작 후 적용 (${keys.mode})`}>
          <span>자동 매도</span>
          <select value={sellMode} disabled={off || !sell.mode} onChange={(e) => void setSellMode(e.target.value as AutoSellMode)}>
            {AUTO_SELL_MODES.map((m) => (
              <option key={m} value={m}>
                {AUTO_SELL_KO[m]}
              </option>
            ))}
          </select>
        </label>
        {sell.scope && (
          <label className="sel-field" title={`r003 재시작 후 적용 (${keys.scope})`}>
            <span>자동 매도 대상</span>
            <select value={scopeMode} disabled={off || sellMode === 'off'} onChange={(e) => void setScope(e.target.value as AutoSellScope)}>
              {AUTO_SELL_SCOPES.map((m) => (
                <option key={m} value={m}>
                  {AUTO_SELL_SCOPE_KO[m]}
                </option>
              ))}
            </select>
          </label>
        )}
        <label className="sel-field" title={dcSt ? closeStr : '당일 청산 설정을 사용하려면 서버 코드를 갱신하세요.'}>
          <span>당일 청산</span>
          <select value={dcSt ? String(dcOn) : ''} disabled={off || !dcSt} onChange={(e) => void setDayClose(e.target.value === 'true')}>
            {!dcSt && <option value="">-</option>}
            <option value="true">켬</option>
            <option value="false">끔</option>
          </select>
        </label>
      </div>
      {((sell.mode && (sellPending || sellMode !== 'all')) || !sell.mode || (sell.scope && (scopePending || scopeMode === 'all')) || dcPending) && (
        <div className="tm-notes">
          {sell.mode ? (
            (sellPending || sellMode !== 'all') && (
              <span className="badge-warn">{sellPending ? `→ r003 재시작 후 적용 (실행 중: ${AUTO_SELL_KO[sellRunning]})` : '매도는 직접 해야 합니다 (당일 청산 없음)'}</span>
            )
          ) : (
            <span className="muted small">방식별 자동 매도는 서버 코드 갱신 후 쓸 수 있습니다</span>
          )}
          {sell.scope && (scopePending || scopeMode === 'all') && (
            <span className={scopePending ? 'badge-warn' : 'muted small'}>
              {scopePending ? `→ r003 재시작 후 적용 (실행 중: ${AUTO_SELL_SCOPE_KO[scopeRunning]})` : '직접 매수한 수량도 자동 매도됩니다'}
            </span>
          )}
          {dcPending && <span className="badge-warn">→ r003 재시작 후 적용 (당일 청산)</span>}
        </div>
      )}
    </div>
  );
}

/** [2026-12-20] (user "제어 탭에 VWAP 회복 모멘텀 카드 추가") the VWAP 회복 모멘텀 detail card (server r038): the condition values
 *  VRM_* (one 적용 for all, a confirm first). On / off and 가상 / 실전: the board card above (VrmBoardCard, user 2026-12-20). The server refuses what it
 *  does not allow (ranges, VRM_MODE live, VRM_ENABLED without a stop loss) - its reason is shown. Every change: r003 restart */
/** 3 per row: the gap pair + bar delay / the RSI pair + buys a day / the hours + re-entry wait */
const VRM_CARD_ORDER: VrmField[] = ['gapMin', 'gapMax', 'stale', 'rsiMin', 'rsiMax', 'maxBuys', 'start', 'end', 'cooldown', 'spreadMax', 'wickMax'];
/** (user 2026-12-21) the shared VWAP sections the main view builds for the VRM card (its own hooks / state) */
interface VrmShared {
  engine: ReactNode;
  extra: ReactNode;
  limits: (liveMode: boolean) => ReactNode;
  sell: ReactNode;
  hoursSeg: ReactNode;
  chips: ReactNode;
}
const VRM_SHARED_NOTE = 'VWAP 매매와 공유 · 바꾸면 두 방식에 적용';
/** [2026-12-21] (user "제어 화면에 VRM 따라가기 켜기/끄기 스위치") the VRM target list follows the VWAP list (server r031
 *  vrm_follow_vwap): read from the target config, stored by `targets config`; the lists change at the next 구성 적용 */
function VrmFollowSwitch({ disabled }: { disabled: boolean }) {
  const [follow, setFollow] = useState<boolean | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');
  const load = async () => {
    const r = await window.api.targetsGet().catch(() => null);
    const cfg = r?.ok ? r.data?.config : undefined;
    setFollow(cfg ? cfg.vrm_follow_vwap !== false : null);
  };
  useEffect(() => {
    void load();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const flip = async () => {
    if (follow === null || busy) return;
    const next = !follow;
    if (!window.confirm(next
      ? 'VRM 대상이 VWAP 대상 목록을 따라갑니다 (VWAP 대상 + VRM 탭 추가 - VRM 제외).\n\n다음 구성 적용(장 마감 후 자동 또는 대상 종목 구성 적용)부터 바뀌고, r003 다음 시작부터 사용됩니다. 바꿀까요?'
      : 'VRM 대상이 VWAP 대상을 따라가지 않고 VRM 탭에 직접 넣은 종목만 씁니다 (비어 있으면 VRM 은 신규 매수하지 않음).\n\n다음 구성 적용부터 바뀌고, r003 다음 시작부터 사용됩니다. 바꿀까요?')) return;
    setBusy(true);
    setMsg('');
    try {
      const r = await window.api.targetsConfig({ vrm_follow_vwap: next });
      if (!r.ok || !r.data?.ok) setMsg(`저장하지 못했습니다: ${r.error || r.data?.error || '알 수 없는 오류'}`);
      else setMsg('저장됨 · 다음 구성 적용부터 반영');
      await load();
    } finally {
      setBusy(false);
    }
  };
  const off = disabled || busy || follow === null;
  return (
    <div className="tm-sec">
      <div className="tm-lab">
        대상 종목 <i>VRM 탭 · {follow === null ? '설정 확인 안 됨' : follow ? 'VWAP 대상 + VRM 탭 추가 - 제외' : 'VRM 탭에 넣은 종목만'}</i>
      </div>
      <div className="tm-hours-line">
        <button
          type="button"
          role="switch"
          aria-checked={!!follow}
          aria-label="VRM 대상이 VWAP 대상 따라가기"
          className={`mc-pill-sw${follow ? ' on' : ''}${off ? ' dis' : ''}`}
          disabled={off}
          title="켜기: VRM 대상 = VWAP 대상 목록 (+ VRM 탭에 추가한 종목, - 뺀 종목) · 끄기: VRM 탭 종목만"
          onClick={() => void flip()}
        >
          <span className="mc-pill-txt">{follow === null ? '?' : follow ? '켜짐' : '꺼짐'}</span>
          <span className="mc-pill-knob" aria-hidden="true" />
        </button>
        <span className="muted small">VWAP 대상 따라가기{msg ? ` · ${msg}` : ''}</span>
      </div>
    </div>
  );
}
function VrmCard({ st, botRunning, disabled, onChanged, shared }: { st: VrmState; botRunning: boolean | null; disabled: boolean; onChanged: () => void; shared: VrmShared }) {
  // [2026-12-20] (user) 실행 대상 like the other detail cards: the same switching as the board card (confirms, lock)
  const sw = useVrmSwitch(st, botRunning, disabled, onChanged);
  const fromState = (): Record<VrmField, string> =>
    Object.fromEntries(VRM_FIELDS.map((f) => [f, f === 'start' || f === 'end' ? vrmTimeKo(st.fields[f].effective) : st.fields[f].effective])) as Record<VrmField, string>;
  const [text, setText] = useState(fromState);
  const [saving, setSaving] = useState(false);
  // (Codex card review 1) a refresh updates only the boxes the user has not edited (text still = the old server value);
  // an edited box keeps its text (a rejected value stays to fix, a saved one already equals the new value)
  const lastEff = useRef<Record<VrmField, string>>(fromState());
  const stKey = VRM_FIELDS.map((f) => st.fields[f].effective).join(',');
  useEffect(() => {
    const next = fromState();
    const prev = lastEff.current;
    lastEff.current = next;
    setText((t) => {
      const out = { ...t };
      for (const f of VRM_FIELDS) if (next[f] !== prev[f] && vrmSame(f, t[f].trim(), prev[f])) out[f] = next[f];
      return out;
    });
  }, [stKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const vals = Object.fromEntries(VRM_FIELDS.map((f) => [f, vrmInput(f, text[f])])) as Record<VrmField, number | string | null>;
  const err = vrmError(vals);
  const changes = err ? {} : vrmChanges(st, vals);
  const changed = Object.keys(changes).length > 0;
  const on = st.enabled.effective;
  const fieldPending = vrmPendingFields(st);
  const edited = VRM_FIELDS.filter((f) => !vrmSame(f, text[f].trim(), fromState()[f]));
  const save = async () => {
    if (!changed) return;
    const lines = VRM_FIELDS.filter((f) => VRM_KEYS[f] in changes)
      .map((f) => `${VRM_LAB[f]}: ${vrmShow(f, st.fields[f].effective)} -> ${vrmShow(f, String(changes[VRM_KEYS[f]]))}`)
      .join('\n');
    if (!window.confirm(`VRM 매매 조건값\n\n${lines}\n\nr003 재시작 후 적용됩니다. 바꿀까요?`)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet(changes, { quick: true });
      const rej: Record<string, string> = r.data?.rejected || {};
      const acc = Object.keys(r.data?.accepted || {});
      // (Codex card review 2) r016 stores the accepted keys even when others are rejected: say both, refresh when any was stored
      if (!r.ok || Object.keys(rej).length) {
        const rejLines = Object.entries(rej).map(([k, v]) => `${k}: ${v}`).join('\n');
        window.alert(
          `VRM 매매 조건값을 ${acc.length ? '일부만 ' : ''}바꾸지 못했습니다.\n\n${rejLines || r.error || '알 수 없는 오류'}` +
            (acc.length ? `\n\n저장됨: ${acc.join(', ')}` : ''),
        );
      }
      if (acc.length) onChanged();
    } finally {
      setSaving(false);
    }
  };
  const box = (f: VrmField) => (
    <ExitField key={f} kind={`vrm-${f}`} label={VRM_LAB[f]} unit={VRM_UNIT[f]} bad={vals[f] === null} has={text[f].trim() !== ''}>
      <input
        type="text"
        inputMode={f === 'start' || f === 'end' ? 'numeric' : 'decimal'}
        value={text[f]}
        placeholder={VRM_DEFAULTS[f]}
        title={`${VRM_LAB[f]} (${VRM_KEYS[f]}, 기본 ${VRM_DEFAULTS[f]}, 범위 ${f === 'start' || f === 'end' ? '09:05~15:20' : `${VRM_RANGE[f][0]}~${VRM_RANGE[f][1]}`})${st.fields[f].absent ? ' - 이 서버에는 없는 설정 (서버 업데이트 필요)' : ''}`}
        disabled={disabled || saving || !!st.fields[f].absent}
        aria-invalid={vals[f] === null}
        onChange={(e) => setText((t) => ({ ...t, [f]: e.target.value }))}
        onKeyDown={(e) => e.key === 'Enter' && void save()}
      />
    </ExitField>
  );
  // the limits shown: the live (shared VWAP live) ones while VRM is set to / runs live, else the paper values it uses
  const liveLimits = sw.b.run === 'live' || sw.b.run === 'live_refused' || (sw.b.on && sw.b.mode === 'live');
  const startKo = vrmShow('start', st.fields.start.effective);
  const endKo = vrmShow('end', st.fields.end.effective);
  // (user 2026-12-21) the same sections, classes and order as the other detail cards (the shared row tracks align them):
  // top / 실행 대상 / 청산 방식 / 추가 기준 / 주문 한도 / notices / 매도 설정 | 매매 시간 / chips / 매수 조건값
  return (
    <div className={`tm-card tm-detail vrm-detail${on ? ' on' : ''}`}>
      <div className="tm-detail-body">
        <div className="tm-top">
          <Ico n="rules" />
          <div className="tm-name">
            <b>
              VRM 매매 <span className="tag">{vrmDetailTag(st, sw.b)}</span>
            </b>
            <span>VWAP 근처 회복 + MA · 구름 · RSI · MACD 전환 신호로 매수 / 청산</span>
          </div>
        </div>
        <div className="tm-method-options">
          {sw.b.on && (
            <div className="tm-sec">
              <div className="tm-lab">
                실행 대상 <i>둘 중 하나만 · 실제 매매 중에는 가상 신규 매수 없음</i>
              </div>
              <div className="opt-grid" role="radiogroup" aria-label="VRM 매매 실행 대상">
                <MethodOption name="vrm-exec-mode" checked={!st.mode.invalid && sw.b.mode === 'live'} disabled={sw.off} title={sw.title || undefined} onSelect={() => void sw.send('live')}>
                  <b>실제 매매 <span className="tag live">LIVE</span></b>
                  <span>실제 계좌로 주문 · VWAP 실전 한도 · 청산 공유 · normal 모드 · VWAP 자동 매도 전체 · 손절 있을 때만</span>
                </MethodOption>
                <MethodOption name="vrm-exec-mode" checked={!st.mode.invalid && sw.b.mode === 'paper'} disabled={sw.off} title={sw.title || undefined} onSelect={() => void sw.send('paper')}>
                  <b>가상 매매</b>
                  <span>신규 매수는 실제 주문 없이 가상 매매 탭에 기록 · 이미 실전으로 산 보유분은 VWAP 실전 장부 청산 설정대로 (실제 매도 주문이 나갈 수 있음)</span>
                </MethodOption>
              </div>
            </div>
          )}
          <VrmFollowSwitch disabled={disabled} />
          {/* (Codex VRM live review 47) shown with the switch on or off: stored off while the run still buys is said too */}
          {vrmPendingNote(sw.b, st.stale === true) && (
            <div className="tm-notes">
              <span className="badge-warn">{vrmPendingNote(sw.b, st.stale === true)}</span>
            </div>
          )}
          {st.stale && (
            <div className="tm-notes">
              <span className="badge-warn">서버 값을 읽지 못했습니다 · 다시 읽을 때까지 바꿀 수 없음 (표시 값은 이전 값)</span>
            </div>
          )}
        </div>
        {shared.engine}
        {shared.extra}
        {shared.limits(liveLimits)}
        <div className="tm-limit-notices" />
        {shared.sell}
      </div>
      <div className="tm-detail-footer">
        <div className="tm-sec">
          <div className="tm-lab">
            매매 시간{' '}
            <i>
              정규장 {startKo}~{endKo} 신규 매수 · NXT 없음 · 가상 보유분 당일 청산 · 실전 보유분은 VWAP 매도 설정대로
            </i>
          </div>
          <div className="tm-hours-line">
            {shared.hoursSeg}
            <span className="muted small">시간 변경: 아래 매수 조건값의 시작 · 끝</span>
          </div>
        </div>
        {shared.chips}
        <div className="tm-sec">
          <div className="tm-lab">
            매수 조건값 <i>필수 조건 모두 충족 + 직전 봉 미충족일 때 1회 · 다음 봉에 현재가 이격 재확인 후 매수</i>
          </div>
          <div className="xf-wrap">
            <div className="xf-set vrm-set">
              {VRM_CARD_ORDER.map(box)}
              <button className="xf-apply" disabled={disabled || saving || !changed} onClick={() => void save()}>
                적용
              </button>
            </div>
            <div className="tm-notes">
              {(changed || (err && edited.length > 0)) && <span className="dirty-note">변경 사항이 있습니다 · 적용을 눌러 저장</span>}
              {err && <span className="badge-warn">{err}</span>}
              {fieldPending.length > 0 && (
                <span className="badge-warn">
                  → r003 재시작 후 적용 (실행 중: {fieldPending.map((f) => `${VRM_LAB[f]} ${st.fields[f].running === null ? '확인 안 됨' : vrmShow(f, st.fields[f].running!)}`).join(' / ')})
                </span>
              )}
            </div>
          </div>
          <div className="tm-notes">
            <span className="muted small">
              고정 조건: 종가 &gt; MA5 · MA20 · MA60, 종가 &gt; 선행스팬 A · B, RSI &gt; 시그널, MACD &gt; 0 · 히스토 &gt; 0 · 보유 · 주문 중 종목 제외
            </span>
            <span className="muted small">판정 기록 = 타임라인 탭 → 'VRM 매매' 버튼 (실패 조건 이름 · 값)</span>
            <span className="muted small">백테스트 (7~12월 117일, 12-20): 거래당 평균 -0.62% · 승률 19% · 모든 날 손실</span>
          </div>
        </div>
      </div>
    </div>
  );
}
