/*
 * Update log
 * - [2026-12-13] type=fix - (user A plan, Codex 13th re-review) botRunningOf: the cards / the timeline / the summary share one reading
 *   (running / stopped / not known); strategyModes reads a status without its running field as the running bot's in every value
 *   (an unreported limit = not known)
 * - [2026-12-13] type=fix - (Codex 12th re-review) runningStatusOf: one reading of "the bot runs" for strategyModes and rulePaperModeLine -
 *   a status without its running field beside reported running values is a running bot's (its applied_state_known / dry_run /
 *   snapshot apply: not the last run's values, not the next start's dry-run)
 * - [2026-12-13] type=fix - (Codex / Antigravity 11th re-review) rulePaperModeLine: the trading method not known = '규칙 가상 매매 확인 안 됨
 *   (매매 방식 확인 전)' (not '가상 매매 켜짐'), the running Edge AI-only mode before "the server does not know RULE_PAPER_MODE", a status
 *   without its running field runs when running values were reported (as strategyModes)
 * - [2026-12-13] type=fix - (Codex / Antigravity 10th re-review) rulePaperModeLine: the bot's first seconds (applied_state_known false)
 *   = '확인 안 됨', the running Edge AI-only mode first (not the stored one), an older server without status runs when it reported
 *   running values (as strategyModes), the unknown key named (매매 방식 / 규칙 실전 매매)
 * - [2026-12-13] type=fix - (Codex / Antigravity 9th re-review) rulePaperModeLine: the 가상 매매 view's rule paper line - a running
 *   bot that did not report RULE_PAPER_MODE = '확인 안 됨' (not "not running"), the Edge AI-only mode = rule paper off
 * - [2026-12-13] type=fix - (Antigravity 7th re-review) the Edge AI-only mode: Edge AI paper off whatever EDGE_ONLY_MODE says
 * - [2026-12-13] type=fix - (Codex 6th re-review) the paper side is settled first where the real side settles it (live_orders.edge
 *   true / the real rule buys on -> paper false); strategyModeKo: one side not known = '확인 안 됨' before any other wording
 * - [2026-11-27] type=feat - Which trading method a real trade of the daily buy_sell log belongs to (rule / Edge AI / VWAP), the
 *   mode each method runs in (real orders / paper / off) and the per-method day summary - for the 매매 결과 tab (user 2026-11-27:
 *   "각 매매방식의 모드에 따른 매매 결과를 쉽게 확인"). Display only: read from what r003 already logs
 *   (buy block "VWAP_LIVE ..." / "EDGE_LIVE ...", sell reasons VWAP_* / EDGE_*), no server change
 * - [2026-12-01] type=fix - sideExitKo names a method's hand sale '직접 매도' (매매 결과: 매도 조건 "-", 조건별 손익 "알 수 없음")
 * - [2026-12-12] type=change - (user "가상 or 실전 하나만") rule / VWAP paper = off while their real orders are on (the server's paper
 *   books buy nothing new then, as Edge AI): rule.paper needs RULE_BUY_ENABLED off, vwap.paper needs the VWAP real orders off
 * - [2026-12-13] type=fix - (Codex re-review) dry-run is decided here for all three methods (running: the snapshot's dry_run, stopped:
 *   the next start's r003.env): no real order (live=false, dryRun) - the paper side keeps what the server's paper books do (they
 *   follow the real-order settings, not the dry-run); the running r003's own live_orders.vwap / .edge (both values) win over
 *   the settings; strategyModeKo says '주문 안 함 (dry-run)'
 * - [2026-12-13] type=fix - (Codex / Antigravity review 4) the running bot's values only while it runs (an unreported one =
 *   unknown, not the stored one); Edge AI real orders also need AUTO_SELL_MODE=all and limits > 0, VWAP limits / exit values > 0
 *   (r003 _edge_live_config_ok / _vwap_live_config_ok); a dry-run blocks only real orders the settings would place (unknown
 *   settings stay unknown, not '주문 안 함')
 * - [2026-12-13] type=fix - (Codex review 5) a key the server knows but did not report (running value missing) = unknown, apart from
 *   a key an older server does not have (as before); Edge AI paper = off while its real orders run (the run's live_orders.edge or
 *   the settings), unknown while its real orders are unknown
 * - [2026-12-07] type=feat - (user "실매수와 가상 병행") VWAP real orders on no longer turn the VWAP paper mode off (r029 runs
 *   the paper book beside them): vwap.paper = VWAP trade on; strategyModeKo says '실제+가상 매매' when both run
 */

import type { ControlState } from './control';
import type { Trade } from './types';

export type TradeStrategy = 'rule' | 'edge' | 'vwap';
export const TRADE_STRATEGIES: TradeStrategy[] = ['rule', 'edge', 'vwap'];
export const TRADE_STRATEGY_KO: Record<TradeStrategy, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매' };
export const TRADE_STRATEGY_SHORT: Record<TradeStrategy, string> = { rule: '규칙', edge: 'Edge AI', vwap: 'VWAP' };
export type TradeFilter = 'all' | TradeStrategy;
export const tradeFilterOf = (v: unknown): TradeFilter => (v === 'rule' || v === 'edge' || v === 'vwap' ? v : 'all');

/** the method of a buy block: the text after ">>> <code>_<name> Buy - " (r003 writes "VWAP_LIVE VWAP_SIGNAL_..." /
 *  "EDGE_LIVE EDGE_AI_SIGNAL_..." for the side strategies; TRADING_STRATEGY_MODE=edge buys carry EDGE_AI_SIGNAL_ as the reason) */
export function buyStrategyOf(tail: string): TradeStrategy {
  const s = String(tail || '').trim().replace(/^reason=/, '');
  if (/^VWAP_LIVE\b/.test(s) || /^VWAP_SIGNAL_/.test(s)) return 'vwap';
  if (/^EDGE_LIVE\b/.test(s) || /^EDGE_AI_SIGNAL_/.test(s) || /^EDGE_SIGNAL_/.test(s)) return 'edge';
  return 'rule';
}

/** the method of a sell by its reason code (VWAP_TP_ / VWAP_SL_ / VWAP_TIME_ / VWAP_CLOSE_1520, EDGE_...); null = the reason does
 *  not say (a rule exit, a manual sell ...) - the caller then takes the method of the symbol's last buy */
export function sellStrategyOf(reason: string): TradeStrategy | null {
  const s = String(reason || '').trim().replace(/^reason=/, '');
  if (/^VWAP_(TP|SL|TIME|CLOSE)/.test(s)) return 'vwap';
  if (/^EDGE_(TP|SL|TIME|CLOSE)/.test(s)) return 'edge';
  return null;
}

/** exit kind of a side-strategy sell ("익절" ...), '' when the reason is not one of theirs.
 *  [2026-12-01] (user 2026-12-01: 매매 결과 showed "-" / "알 수 없음" for them) a hand sale of a method's holding (the trade built from
 *  r003's "[VWAP LIVE] 직접 매도 N주 기록" line, engine HAND_SELL_REASON) = '직접 매도'; a leading "reason=" is dropped */
export function sideExitKo(reason: string | undefined): string {
  const s = String(reason || '').trim().replace(/^reason=/, '');
  if (/^직접 매도/.test(s)) return '직접 매도';
  const m = /^(?:VWAP|EDGE)_(TP|SL|TIME|CLOSE)/.exec(s);
  return m ? { TP: '익절', SL: '손절', TIME: '보유 시간', CLOSE: '장 마감 청산' }[m[1] as 'TP' | 'SL' | 'TIME' | 'CLOSE'] : '';
}

export const strategyOfTrade = (t: Pick<Trade, 'strategy'>): TradeStrategy => t.strategy || 'rule';

export function fillAmount(t: Pick<Trade, 'price' | 'qty'>): number | undefined {
  return Number.isFinite(t.price) && t.price > 0 && Number.isFinite(t.qty) && t.qty > 0 ? t.price * t.qty : undefined;
}

export interface StrategyDaySummary {
  turnover: number;
  unknownAmount: number;
  buys: number;
  sells: number;
  wins: number;
  pnlKrw: number;
  /** [2026-11-28] sells without a known result (no price / cost): not in pnlKrw, not in the win rate (sells - unknown) */
  unknown: number;
}
/** real trades of the day per method (pnl from the sells as given - the caller passes net or gross rows) */
export function strategySummary(trades: Pick<Trade, 'side' | 'strategy' | 'pnlKrw' | 'price' | 'qty'>[]): Record<TradeStrategy, StrategyDaySummary> {
  const out: Record<TradeStrategy, StrategyDaySummary> = {
    rule: { buys: 0, sells: 0, wins: 0, pnlKrw: 0, unknown: 0, turnover: 0, unknownAmount: 0 },
    edge: { buys: 0, sells: 0, wins: 0, pnlKrw: 0, unknown: 0, turnover: 0, unknownAmount: 0 },
    vwap: { buys: 0, sells: 0, wins: 0, pnlKrw: 0, unknown: 0, turnover: 0, unknownAmount: 0 },
  };
  for (const t of trades) {
    const e = out[strategyOfTrade(t)];
    const amount = fillAmount(t);
    e.turnover += amount ?? 0;
    if (amount === undefined) e.unknownAmount++;
    if (t.side === 'BUY') e.buys++;
    else {
      e.sells++;
      if (!Number.isFinite(t.pnlKrw as number)) {
        e.unknown++;
        continue;
      }
      const p = t.pnlKrw as number;
      e.pnlKrw += p;
      if (p > 0) e.wins++;
    }
  }
  return out;
}

/** what a method does now. null = the server did not say (not read yet / older server) */
export interface StrategyModeInfo {
  /** real orders */
  live: boolean | null;
  /** paper (virtual) trades; rule trading has none */
  paper: boolean | null;
  /** the stored setting differs from the running bot (applied after an r003 restart) */
  pending: boolean;
  /** from the running bot (false = the bot is not running / unknown: the stored settings) */
  fromRunning: boolean;
  /** [2026-12-13] the settings would place real orders, but the run (or the next start) is a dry-run: no order at all */
  dryRun?: boolean;
}
type Mode = { effective: string; running: string | null; pending: boolean } | undefined;
type NumMode = { effective: number; running: number | null; pending: boolean };
/** [2026-12-13] numbers all > 0 (r003: limits / exit values), null = not known (no record = an older server: not blocking) */
function allPositive(recs: (Record<string, NumMode> | undefined)[], pick: (v: NumMode) => number | null): boolean | null {
  let known = true;
  for (const rec of recs) {
    if (!rec) continue;
    for (const v of Object.values(rec)) {
      const n = pick(v);
      if (n === null || !Number.isFinite(n)) known = false;
      else if (n <= 0) return false;
    }
  }
  return known ? true : null;
}

/** the mode of each method from the control state (r016 settings: running value when the bot runs, else the stored one) */
/** [2026-12-13] (Codex 12th re-review) one reading of "the bot runs" for strategyModes and rulePaperModeLine.
 *  - anyRun: some key reported a running value
 *  - snapRun: the status object describes a running bot (its applied_state_known / dry_run / snapshot apply): it says running, or
 *    it has no running field beside reported running values (no status object at all: nothing to read there)
 *  - mayRun: not stopped (status.running false) and the status or the running values say it runs */
export function runningStatusOf(c: Parameters<typeof strategyModes>[0]): { anyRun: boolean; snapRun: boolean; mayRun: boolean } {
  const st = c.status;
  const anyRun = [c.strategy, c.ruleBuy, c.rulePaperMode, c.paper, c.paperLogOnly, c.edgeLive, c.vwapMode, c.vwapLive, c.autoSell, c.strategySell?.edge?.mode, c.strategySell?.vwap?.mode].some((m) => !!m && m.running !== null);
  const snapRun = st?.running === true || (!!st && typeof st.running !== 'boolean' && anyRun);
  return { anyRun, snapRun, mayRun: st?.running !== false && (st?.running === true || anyRun) };
}

/** [2026-12-13] (user A plan, Codex 13th re-review) the cards / the timeline / the summary read the bot the same way: true = a
 *  running bot's status (status.running true, or a status without its running field beside reported running values), false =
 *  stopped (status.running false), null = not known (no status yet / a status that says nothing) */
export function botRunningOf(c: Parameters<typeof strategyModes>[0]): boolean | null {
  if (c.status?.running === false) return false;
  return runningStatusOf(c).snapRun ? true : null;
}

export function strategyModes(
  c: Pick<ControlState, 'strategy' | 'ruleBuy' | 'rulePaperMode' | 'paper' | 'paperLogOnly' | 'edgeLive' | 'vwapMode' | 'vwapLive' | 'autoSell'>
    & Partial<Pick<ControlState, 'edgeLiveLimits' | 'vwapLiveLimits' | 'vwapExit' | 'adaptiveExit' | 'strategySell'>> & { status?: ControlState['status'] },
  /** vwapOff: the caller knows the real VWAP orders will not run (methodUnits: a refusal by the run that a restart keeps) */
  opts: { vwapOff?: boolean } = {},
): Record<TradeStrategy, StrategyModeInfo> {
  const st = c.status;
  // (Codex 12th re-review) a status without its running field beside reported running values describes a running bot too;
  // (Codex 13th re-review, user A plan) its values are read as the running bot's everywhere (val / num / unk too: an unreported
  // limit is not known, not the stored one)
  const { snapRun, anyRun } = runningStatusOf(c);
  const botRun = snapRun;
  // [2026-12-13, Codex re-review] the bot runs but its own snapshot is not there (an older r003 / the first seconds after a start):
  // the running values are not known - nothing is claimed (not the stored settings in their place)
  if (snapRun && st?.applied_state_known === false) {
    const none = (): StrategyModeInfo => ({ live: null, paper: null, pending: false, fromRunning: false });
    return { rule: none(), edge: none(), vwap: none() };
  }
  // [2026-12-13, Codex review 4] the running bot's own values while it runs (one it did not report = unknown), the stored ones
  // while it is stopped, else (no status) the running one when there is one
  const val = (m: Mode): string | null => (!m ? null : botRun ? m.running : st?.running === false ? m.effective : m.running ?? m.effective);
  const num = (v: NumMode): number | null => (botRun ? v.running : st?.running === false ? v.effective : v.running ?? v.effective);
  const sm = val(c.strategy);
  const normal = sm === null ? null : sm === 'normal';
  // (Codex review 5) the server knows the key but the value is not known (the running bot did not report it): unknown - an older
  // server without the key keeps the old default
  // no status yet (a running view without it): a key without a running value beside others with one = not reported, unknown too
  const unk = (m: Mode): boolean => !!m && (val(m) === null || (!botRun && st?.running !== false && m.running === null && anyRun));
  const smUnknown = unk(c.strategy);
  // TRADING_STRATEGY_MODE=edge: the Edge AI strategy places the real orders, no rule trade. (Codex 10th re-review) not from the stored
  // value while the running one is not known (no status, others reported): the running bot may still be in the normal mode
  const edgeOnly = sm === 'edge' && !smUnknown;
  const pend = (...ms: Mode[]) => ms.some((m) => !!m?.pending);
  const run = (...ms: Mode[]) => ms.some((m) => !!m && m.running !== null);
  const ruleBuy = val(c.ruleBuy);
  const rulePaper = val(c.rulePaperMode);
  const edgeLive = val(c.edgeLive);
  const paper = val(c.paper);
  const logOnly = val(c.paperLogOnly) === 'true';
  const vwapMode = val(c.vwapMode);
  const vwapLive = val(c.vwapLive);
  // [2026-12-13, Codex re-review] dry-run, the same for every method: the running r003's own (snapshot dry_run; an older snapshot
  // without live_orders too), else the next start's (r003.env, status.desired) - no real order goes out then
  const dry = snapRun ? st?.dry_run === true : st?.desired?.dry_run === true;
  // the running r003's own word on its real side orders (snapshot.live_orders): both values win over the settings
  const lo = snapRun ? st?.snapshot?.live_orders : undefined;
  // [2026-11-28, Codex review] Edge AI real orders beside the rule trade need the Edge AI trade itself on (EDGE_ONLY_MODE
  // paper; r003 _edge_live_config_ok): a real-orders flag left stored while the method is off places no order
  // [2026-12-13, Codex review] new VWAP real buys also need AUTO_SELL_MODE=all (r003 _vwap_live_config_ok; `r016 unset` can leave
  // the switch on with the mode back at its default): otherwise the server buys on paper (unknown key = as before)
  const edgeSellSrc = c.strategySell?.edge?.mode ?? c.autoSell;
  const vwapSellSrc = c.strategySell?.vwap?.mode ?? c.autoSell;
  const edgeAutoSell = val(edgeSellSrc);
  const vwapAutoSell = val(vwapSellSrc);
  // [2026-12-13, Codex re-review] the running bot reported the other keys but not AUTO_SELL_MODE: not known (not the stored one)
  // (re-review 3) only while the bot may run (a stopped bot's running values say nothing)
  // (review 5) val gives the running value only while the bot runs: an unreported one is null here (unk)
  const edgeAutoSellOk = unk(edgeSellSrc) ? null : edgeAutoSell === null || edgeAutoSell === 'all';
  const vwapAutoSellOk = unk(vwapSellSrc) ? null : vwapAutoSell === null || vwapAutoSell === 'all';
  const normalOk = smUnknown ? null : normal !== false;
  // [2026-12-13, Codex review 4] the limits (and on older servers without VWAP adaptive exit, VWAP_TRADE_*) must be > 0 too (r003 *_live_config_ok)
  const edgeLimitsOk = allPositive([c.edgeLiveLimits], num);
  const vwapLimitsOk = allPositive(c.adaptiveExit?.vwap ? [c.vwapLiveLimits] : [c.vwapLiveLimits, c.vwapExit], num);
  const and3 = (on: boolean, ...gates: (boolean | null)[]): boolean | null => (!on || gates.includes(false) ? false : gates.includes(null) ? null : true);
  // (Antigravity review 5) EDGE_ONLY_MODE must be 'paper' (r003 _edge_live_config_ok); not reported = unknown, an older server
  // without the key = as before
  const edgePaperOk = unk(c.paper) ? null : paper === null || paper === 'paper';
  const edgeLiveCfg = edgeOnly ? true : edgeLive === null || smUnknown ? null
    : and3(edgeLive === 'true', edgePaperOk, normalOk, edgeAutoSellOk, edgeLimitsOk);
  // [2026-12-13, Antigravity review 4] a dry-run blocks only real orders the settings (or the run) would place - not known stays null
  const edgeLiveRaw = !edgeOnly && typeof lo?.edge === 'boolean' ? lo.edge : edgeLiveCfg;
  const edgeLiveOn = dry && edgeLiveRaw !== null ? false : edgeLiveRaw;
  const vwapLiveCfg = vwapLive === null || vwapMode === null ? null
    : and3(vwapLive === 'true' && vwapMode === 'paper', normalOk, vwapAutoSellOk, vwapLimitsOk);
  // (re-review) a refusal the caller knows a restart keeps (methodUnits: fills ledger / settings limits of the run) - vwapOff
  const vwapLiveRaw = typeof lo?.vwap === 'boolean' ? lo.vwap : vwapLiveCfg !== null && opts.vwapOff ? false : vwapLiveCfg;
  const vwapLiveOn = dry && vwapLiveRaw !== null ? false : vwapLiveRaw;
  // (review 5) RULE_BUY_ENABLED the server has but did not report: unknown (not "on" from the mode alone)
  const ruleLiveCfg = edgeOnly ? false : smUnknown || unk(c.ruleBuy) ? null : ruleBuy === null ? (sm === null ? null : true) : ruleBuy === 'true';
  const ruleLive = dry && ruleLiveCfg === true ? false : ruleLiveCfg;
  return {
    rule: {
      live: ruleLive,
      // [2026-12-12] (user) one of the two: with the real rule buys on the paper book buys nothing new (r033 make_runner live_on -
      // the setting, also in a dry-run)
      // (Antigravity review 5) not known while the rule real orders are not known (an older server without RULE_PAPER_MODE: none)
      // (Codex 6th re-review) the real rule buys on: no paper buy whatever RULE_PAPER_MODE says (r033 make_runner live_on)
      paper: edgeOnly || ruleLiveCfg === true ? false : unk(c.rulePaperMode) || smUnknown ? null : c.rulePaperMode && rulePaper !== 'paper' ? false
        : ruleLiveCfg === null ? null : rulePaper === 'paper',
      pending: pend(c.strategy, c.ruleBuy, c.rulePaperMode),
      fromRunning: run(c.strategy, c.ruleBuy, c.rulePaperMode),
      ...(dry && ruleLiveCfg === true ? { dryRun: true } : {}),
    },
    edge: {
      live: edgeLiveOn,
      // with real orders on (or log-only) the paper runner records candidates only: no new paper buys (r003: the setting
      // _edge_live_config_ok, also in a dry-run)
      // (Codex review 5) off while the real Edge AI orders run (the run's word or the settings); not known while they are not known
      // (Codex 6th re-review) the run said its real Edge AI orders are on: no paper buy - known before the paper keys
      // (Antigravity 7th re-review) the Edge AI-only mode (it is the main trade) buys nothing on paper whatever EDGE_ONLY_MODE says
      paper: edgeOnly || edgeLiveOn === true ? false : paper === null || smUnknown ? null : paper !== 'paper' ? false
        : edgeLiveCfg === true ? false : edgeLiveCfg === null && !!c.edgeLive ? null
          : unk(c.paperLogOnly) ? null : !logOnly,
      pending: pend(c.strategy, c.edgeLive, c.paper),
      fromRunning: run(c.strategy, c.edgeLive, c.paper),
      ...(dry && edgeLiveCfg === true ? { dryRun: true } : {}),
    },
    vwap: {
      live: vwapLiveOn,
      // [2026-12-12] (user "가상 or 실전 하나만") real VWAP orders on -> no new paper buys (r029 make_runner live_on = what the run
      // really started: a dry-run / refused run buys on paper)
      paper: vwapLiveOn === true ? false : vwapMode === null || (vwapLiveOn === null && !!c.vwapLive) ? null : vwapMode === 'paper',
      pending: pend(c.vwapMode, c.vwapLive, vwapSellSrc),
      fromRunning: run(c.vwapMode, c.vwapLive, vwapSellSrc),
      ...(dry && vwapLiveCfg === true ? { dryRun: true } : {}),
    },
  };
}

// (Codex review 5) one side not known: not "OFF" / "가상 매매" from the other side alone; (6th re-review) checked first - not
// "실제 매매" from the real side alone either (strategyModes decides the paper side first where the real side settles it)
export const strategyModeKo = (m: StrategyModeInfo): string => (m.live === null || m.paper === null ? '확인 안 됨'
  : m.dryRun && !m.live ? (m.paper ? '가상 매매 (dry-run)' : '주문 안 함 (dry-run)') : m.live && m.paper ? '실제+가상 매매' : m.live ? '실제 매매'
    : m.paper ? '가상 매매' : 'OFF');

/** [2026-12-13] (Codex / Antigravity 9th re-review) the rule paper mode line of the 가상 매매 view (PaperView), here so it is tested.
 *  - stopped only when the status says so (status.running false): a running bot that did not report RULE_PAPER_MODE = '확인 안 됨'
 *    (was "봇이 실행 중이 아닙니다"); no status at all (an older server) = as before
 *  - the Edge AI-only mode (TRADING_STRATEGY_MODE=edge): r033 make_runner runs no rule paper book at all - off, whatever
 *    RULE_PAPER_MODE says (was "가상 매매 진행 중")
 *  - on (the badge lit) only while new paper buys really go on (strategyModes rule.paper true) */
export function rulePaperModeLine(
  c: Parameters<typeof strategyModes>[0],
): { text: string; on: boolean } {
  const pm = c.rulePaperMode;
  const noKey = { text: '서버가 규칙 가상 매매 설정을 모릅니다 (서버 코드 갱신 필요)', on: false };
  const st = c.status;
  const storedEdge = c.strategy?.effective === 'edge';
  const stored = !pm ? '' : `저장된 설정: ${pm.effective === 'paper' ? '켜짐' : '꺼짐'}${pm.effective === 'paper' && storedEdge ? ' (Edge AI 단독 모드라 규칙 가상 매매는 돌지 않음)' : ''}`;
  if (st?.running === false) return !pm ? noKey : { text: `봇이 실행 중이 아닙니다 · ${stored}`, on: false };
  // (Codex / Antigravity 10th re-review) no status (an older server): the bot runs when it reported any running value - as
  // strategyModes (anyRun), not "not running" beside a summary that says '확인 안 됨'. (Antigravity 11th re-review) also a status
  // without its running field (strategyModes: not running only when it says false)
  // (Codex 12th re-review) the same reading as strategyModes (runningStatusOf)
  const { snapRun, mayRun } = runningStatusOf(c);
  if (!mayRun) return !pm ? noKey : { text: `봇이 실행 중이 아닙니다 · ${stored}`, on: false };
  // (Codex / Antigravity 10th re-review) the running bot's own snapshot is not there yet (the first seconds after a start): its
  // running values may be the last run's - nothing is claimed (strategyModes says '확인 안 됨' too)
  if (snapRun && st?.applied_state_known === false) {
    return !pm ? noKey : { text: `실행 중인 봇: 규칙 가상 매매 확인 안 됨 (실행 중인 봇의 설정 확인 전) · ${stored}`, on: false };
  }
  // (Codex / Antigravity 10th re-review) the Edge AI-only mode is settled first, from the running value only (r033 make_runner
  // returns None before it reads RULE_PAPER_MODE); a stored 'edge' does not say what the running bot does. (Codex 11th re-review)
  // also before "the server does not know RULE_PAPER_MODE" (the summary says rule OFF then)
  if (c.strategy?.running === 'edge') {
    return { text: '실행 중인 봇: Edge AI 단독 모드 - 규칙 가상 매매 꺼짐 (규칙 가상 장부를 돌리지 않음)', on: false };
  }
  if (!pm) return noKey;
  // (Codex 11th re-review) the running trading method not known: whether the rule paper book runs at all is not known (r033 stops
  // in the Edge AI-only mode before RULE_PAPER_MODE) - not "가상 매매 켜짐"
  if (c.strategy && c.strategy.running === null) {
    return { text: `실행 중인 봇: 규칙 가상 매매 확인 안 됨 (매매 방식 확인 전) · ${stored}`, on: false };
  }
  if (pm.running === null) return { text: `실행 중인 봇: 규칙 가상 매매 확인 안 됨 (실행값 미보고) · ${stored}`, on: false };
  if (pm.running !== 'paper') return { text: '실행 중인 봇: 규칙 가상 매매 꺼짐', on: false };
  const rule = strategyModes(c).rule;
  // the real rule buys on: no new paper buy, only today's open paper holdings close (r033 make_runner live_on - also in a dry-run)
  if (rule.paper === false && (rule.live === true || !!rule.dryRun)) {
    return {
      text: rule.dryRun
        ? '실행 중인 봇: 규칙 실전 매매 켜짐 (dry-run, 주문 안 함) - 신규 가상 매수 없음, 오늘 열린 가상 보유만 청산'
        : '실행 중인 봇: 규칙 실제 매매 중 - 신규 가상 매수 없음, 오늘 열린 가상 보유만 청산',
      on: false,
    };
  }
  if (rule.paper === null) {
    // (Codex 11th re-review) the trading method is known here (settled above): the real rule buys are what is not known
    return { text: '실행 중인 봇: 가상 매매 켜짐 · 신규 가상 매수 여부 확인 안 됨 (규칙 실전 매매 설정 확인 전)', on: false };
  }
  return rule.paper
    ? { text: '실행 중인 봇: 가상 매매 진행 중 (주문 없음)', on: true }
    : { text: '실행 중인 봇: 규칙 가상 매매 꺼짐', on: false };
}
