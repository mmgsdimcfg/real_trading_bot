/*
 * Update log
 * - [2026-12-15] type=fix - (user "VWAP 실전으로 설정이 안 된다") an option locked by modeLock (e.g. 실전 with AUTO_SELL_MODE not
 *   all) says why under the options ('실전 선택 불가 · ...'), it was only in the hover title
 * - [2026-12-13] type=fix - (self-check 7) methodRunMode: methodRunning only for a unit whose 조건값 is not known; the rule trade off
 *   in the run with its 조건값 not reported = off (a dry-run = live_idle), as the summary
 * - [2026-12-13] type=fix - (Codex 7th re-review) the rule card follows methodRunning (조건값 확인 안 됨 in the banner); an unknown
 *   card still shows what the run said itself (the VWAP fills-ledger refusal)
 * - [2026-12-13] type=fix - (Antigravity 6th re-review) methodRunMode: the running bot with nothing entering on the switch side and
 *   the other side not known = 'unknown' (was live_idle / paper_idle)
 * - [2026-12-13] type=fix - (Codex / Antigravity review 4) the OFF / paper banner says what happens to the holdings from the server
 *   settings (METHOD_OFF_HOLDS: rule real / paper books, *_LIVE_EXIT_WHEN_OFF: Edge AI / VWAP real - exits with real orders, or
 *   none); a unit that enters decides the mode before an unknown switch; the running bot's 조건값 / 후보 기록만 while it runs (a
 *   조건값 change waits for the restart too); idle reasons of a unit waiting for the restart; methodBannerArgs = the card's and the
 *   tests' one path from the units + control state to the banner
 * - [2026-12-13] type=fix - (Codex review 5) offHoldNote: the note under an OFF switch says the next start's dry-run (no exit order)
 * - [2026-12-13] type=fix - (Codex / Antigravity re-review) the banner = methodCardMode: the RUNNING bot's mode (its switches and
 *   the units entering now: 실전 / 가상 / 실전·가상 without new entries / 꺼짐 / 확인 안 됨 - no order note before it is known),
 *   the restart note = the STORED mode when it differs ('재시작 후 꺼짐 / 가상 매매 (why) / 실전 매매 ...'); the bot stopped: the
 *   stored mode (+ the last run's refusal of the real VWAP orders); the eyebrow names a unit waiting for the restart first
 * - [2026-12-12] type=change - (user "가상 or 실전 하나만", as the Edge AI trade) rule / VWAP 실전 = real orders only (the server's
 *   paper book buys nothing new then): '실전+가상' -> '실전', headline 실전 매매; the rule card shows 매매 above 조건값
 * - [2026-12-11] type=style - B안 카드 상단 모드 배너(실전 주황 · 가상 파랑 · 꺼짐 회색 빗금) + 자동매매 필 스위치 + 2열 라디오 선택 버튼으로 개편
 * - [2026-12-02] type=feat - (user 2026-12-02) 매매 방식 = three method cards (규칙 매매 / Edge AI 매매 / VWAP 매매), the same for all
 *   three: an ON | OFF switch; when ON the rule trade picks Normal / Extended and Edge AI / VWAP pick 가상 / 실전. OFF = no buy and no
 *   sell of the method's holdings, 가상 = paper only (the shares bought with real orders are the user's) - a line under the switch says
 *   so (user 2026-12-02; server METHOD_OFF_HOLDS / *_LIVE_EXIT_WHEN_OFF False). Every switch is usable only while r003 is stopped (정지 first in the control tab) - the
 *   settings are read at the start. The stores go through useMethodSwitch.setUnit (the same confirmations as the six unit cards
 *   they replace) and r016.
 */
import type { ReactNode } from 'react';
import { useStore } from '../store';
import { ruleVariantOf, type PaperModeState } from '../../../shared/paper';
import type { ControlState } from '../../../shared/control';
import type { UnitInfo, UnitKey } from '../../../shared/methodUnits';
import type { TradeStrategy } from '../../../shared/strategy';
import { vrmLiveSet, vwapExitClause } from '../../../shared/vrm';

const METHOD_KO: Record<TradeStrategy, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매' };
const PAIR: Record<TradeStrategy, [UnitKey, UnitKey]> = { rule: ['rule_normal', 'rule_ext'], edge: ['edge_paper', 'edge_live'], vwap: ['vwap_paper', 'vwap_live'] };
// [2026-12-12] (user "가상 or 실전 하나만") 실전 = real orders only, the paper book buys nothing new (r029 / r033 make_runner live_on)
const PAIR_KO: Record<TradeStrategy, [string, string]> = { rule: ['Normal', 'Extended'], edge: ['가상', '실전'], vwap: ['가상', '실전'] };
const PAIR_LABEL: Record<TradeStrategy, string> = { rule: '조건값', edge: '매매', vwap: '매매' };

export type MethodBannerTone = 'live' | 'paper' | 'off';
/** what a method does: real orders / paper buys / its live or paper switch on without new entries (dry-run, log-only, the bot
 *  said it stopped buying ...) / off / the running bot did not report (unknown) / not read yet (loading) */
export type MethodRunMode = 'live' | 'paper' | 'live_idle' | 'paper_idle' | 'off' | 'unknown' | 'loading';
const AFTER_KO: Record<MethodRunMode, string> = { live: '실전 매매', paper: '가상 매매', live_idle: '실전 (신규 주문 없음)', paper_idle: '가상 (신규 매수 없음)', off: '꺼짐', unknown: '', loading: '' };

export interface MethodCardBanner {
  tone: MethodBannerTone;
  eyebrow: string;
  headline: string;
  sub: string;
  pending: boolean;
}

/** [2026-12-11] derive the top banner copy and tone for a method card ([2026-12-13] from methodCardMode) */
export function methodCardBanner(params: {
  method: TradeStrategy;
  mode: MethodRunMode;
  /** the mode is the running bot's (' 중' on the headline) */
  running: boolean;
  isExt: boolean;
  paperLogOnly: boolean;
  /** the unit whose state the eyebrow shows */
  state: UnitInfo | null;
  unitLock: string;
  /** [2026-12-13] the real-order switch is on but the method buys on paper (why, and what happens to the orders) */
  liveBlocked?: string;
  /** [2026-12-13] the stored mode when the restart changes it ('가상 매매 (why)' / '실전 매매' / '꺼짐' ...) */
  afterRestart?: string;
  /** [2026-12-13] bot stopped: the last run refused the real orders */
  lastRun?: string;
  /** [2026-12-13] live_idle / paper_idle: why no new entries (the unit's state: '주문 안 함 (dry-run)' ...) */
  idleWhy?: string;
  /** [2026-12-13] OFF: what happens to the holdings (offHoldingsKo) - missing = '신규 매수도, 보유분 매도도 하지 않음' */
  offSub?: string;
  /** [2026-12-13] paper: the real holdings' exits go on with real orders (' · 실전 보유분은 실제 주문으로 청산') */
  paperNote?: string;
  /** [2026-12-13, Codex 7th re-review] rule: the running bot did not report its 조건값 (RULE_TRADE_VARIANT) */
  variantUnknown?: boolean;
}): MethodCardBanner {
  const { method, mode, running, isExt, paperLogOnly, state, unitLock, liveBlocked, afterRestart, lastRun, idleWhy, offSub, paperNote, variantUnknown } = params;
  const tone: MethodBannerTone = mode === 'live' || mode === 'live_idle' ? 'live' : mode === 'paper' || mode === 'paper_idle' ? 'paper' : 'off';
  const pending = state?.state === 'pending' || !!afterRestart;
  // a restart change: the eyebrow says it waits (the sub says to what) - not one unit's own "재시작 후 꺼짐" beside it
  const statusText = mode === 'loading' ? '확인 중' : mode === 'unknown' ? '확인 안 됨'
    : afterRestart ? `${mode === 'off' ? '정지' : mode === 'live_idle' || mode === 'paper_idle' ? '신규 진입 없음' : '실행 중'} · 재시작 대기`
      : state ? state.stateKo : mode === 'off' ? '정지' : '실행 중';
  const eyebrow = `${METHOD_KO[method]} · ${statusText}${unitLock ? ` · ${unitLock}` : ''}`;
  const after = afterRestart ? ` · 재시작 후 ${afterRestart}` : '';
  if (mode === 'loading') return { tone, eyebrow, headline: '확인 중', sub: '서버 상태를 불러오는 중입니다', pending };
  // [2026-12-13, Codex re-review] the bot runs but did not report its settings: nothing is claimed, no order note
  if (mode === 'unknown') {
    // (Codex 7th re-review) what the run reported itself stays (VWAP fills-ledger refusal)
    const sub = liveBlocked ? `${liveBlocked} · 그 밖의 설정은 확인 전` : '실행 중인 봇의 설정을 아직 확인하지 못했습니다 (주문 여부 확인 전)';
    return { tone, eyebrow, headline: '확인 안 됨', sub, pending };
  }
  if (mode === 'off') return { tone, eyebrow, headline: '꺼짐', sub: `${offSub || '신규 매수도, 보유분 매도도 하지 않음'}${after}`, pending };
  const variantSuffix = method === 'rule' ? ` · 조건값 ${variantUnknown ? '확인 안 됨' : isExt ? 'Extended' : 'Normal'}` : '';
  const suffix = running && (mode === 'live' || mode === 'paper') ? ' 중' : '';
  // [2026-12-12] (user) one of the two: 실전 runs no paper buys beside it
  const headline = mode === 'live' || mode === 'live_idle' ? `실전 매매${suffix}` : `가상 매매${suffix}`;
  const logOnly = method === 'edge' && paperLogOnly;
  const sub = mode === 'live'
    ? `실제 계좌로 주문합니다${variantSuffix}`
    : mode === 'live_idle'
      ? `실전 스위치 켜짐 · ${idleWhy || '신규 실제 주문 없음'}${variantSuffix}`
      : liveBlocked
        ? `실전 스위치 켜짐 · ${liveBlocked}`
        : logOnly
          ? '신호 후보만 기록합니다'
          : mode === 'paper_idle'
            ? `${idleWhy || '가상 신규 매수 없음'}${variantSuffix}`
            : `실제 주문 없이 기록만 합니다${variantSuffix}`;
  const note = (mode === 'paper' || mode === 'paper_idle') && !liveBlocked && paperNote ? paperNote : '';
  return { tone, eyebrow, headline, sub: `${sub}${note}${lastRun ? ` · ${lastRun}` : ''}${after}`, pending };
}

const LIVE_KEYS: Record<TradeStrategy, UnitKey[]> = { rule: ['rule_normal', 'rule_ext'], edge: ['edge_live'], vwap: ['vwap_live'] };
const PAPER_KEYS: Record<TradeStrategy, UnitKey[]> = { rule: ['rule_normal_paper', 'rule_ext_paper'], edge: ['edge_paper'], vwap: ['vwap_paper'] };

/** [2026-12-13, Codex / Antigravity re-review] a method's mode from one side of the units: 'stored' (switchOn / entryStored - what
 *  the next start does) or 'running' (switchRunning / entryRunning - what the running bot does) */
export function methodRunMode(units: UnitInfo[], m: TradeStrategy, which: 'stored' | 'running'): MethodRunMode {
  const { on, pick } = methodState(units, m, which);
  const pickU = (keys: UnitKey[]) => keys.map((k) => units.find((u) => u.key === k)).filter((u): u is UnitInfo => !!u);
  const L = pickU(LIVE_KEYS[m]);
  const P = pickU(PAPER_KEYS[m]);
  const ent = (u: UnitInfo) => (which === 'stored' ? u.entryStored : u.entryRunning);
  // (Codex review 4) a unit that enters says the mode even when a switch key was not reported (live_orders.vwap: the run's word)
  // (Codex 7th re-review) the running rule trade's mode while its 조건값 alone is not reported (methodRunning)
  // only while its 조건값 is not known (a 조건값 known not to enter keeps its own answer: e.g. idle by the bot's note)
  const meth = (u: UnitInfo) => which === 'running' && u.entryRunning === null && u.methodRunning === true;
  if (L.some((u) => ent(u) === true || meth(u))) return 'live';
  if (P.some((u) => ent(u) === true || meth(u))) return 'paper';
  // (self-check 7) the running rule trade off in both modes (RULE_TRADE_VARIANT alone not reported): off, or idle in a dry-run
  const vu = [...L, ...P].filter((u) => u.methodRunning !== undefined);
  if (on === null && which === 'running' && vu.length > 0 && vu.every((u) => u.methodRunning === false && u.entryRunning === false))
    return L.some((u) => u.methodDryRun) ? 'live_idle' : 'off';
  if (on === null) return which === 'running' ? 'unknown' : 'loading';
  if (!on) return 'off';
  const liveSide = m === 'rule' ? ruleModeOf(units, which) === 'live' : pick === 1;
  const side = liveSide ? L : P;
  // the switch side did not say whether it enters: the running bot = unknown, the stored one = the switch (as before)
  if (side.some((u) => ent(u) === null)) return which === 'running' ? 'unknown' : liveSide ? 'live' : 'paper';
  // (Antigravity 6th re-review) nothing enters on the switch side and the other side is not known (e.g. real Edge AI orders off
  // by the run, its paper book's settings not reported): the running bot may buy there - not "idle"
  if (which === 'running' && (liveSide ? P : L).some((u) => ent(u) === null)) return 'unknown';
  return liveSide ? 'live_idle' : 'paper_idle';
}

/** [2026-12-13, Codex re-review] the banner's mode: what the RUNNING bot does while it runs, else the stored mode; afterRestart = the
 *  stored mode when it differs (with why the next start buys VWAP on paper); liveBlocked = VWAP live switch on but paper now */
export function methodCardMode(p: { method: TradeStrategy; units: UnitInfo[]; botRunning: boolean | null }): {
  mode: MethodRunMode;
  running: boolean;
  afterRestart?: string;
  liveBlocked?: string;
  lastRun?: string;
  idleWhy?: string;
} {
  const { method: m, units, botRunning } = p;
  const lu = m === 'rule' ? undefined : units.find((u) => u.key === LIVE_KEYS[m][0]);
  const stored = methodRunMode(units, m, 'stored');
  const running = botRunning === true;
  const mode = running ? methodRunMode(units, m, 'running') : stored;
  // (review 4) the stored switches not known (a key the server did not report): no restart claim
  const changes = running && mode !== 'unknown' && stored !== 'loading' && mode !== stored && methodState(units, m).on !== null;
  // (Antigravity review 4) the rule trade's 조건값 (Normal / Extended) changes with the restart too
  const runPick = running && m === 'rule' ? methodState(units, m, 'running').pick : null;
  const storedPick = m === 'rule' ? methodState(units, m).pick : null;
  const variantChange = runPick !== null && storedPick !== null && runPick !== storedPick && mode !== 'unknown' && stored !== 'loading' && stored !== 'off';
  const afterRestart = changes || variantChange
    ? `${AFTER_KO[stored]}${stored === 'paper' && lu?.liveBlockedNext ? ` (${lu.liveBlockedNext})` : ''}${variantChange ? ` · 조건값 ${storedPick === 1 ? 'Extended' : 'Normal'}` : ''}`
    : undefined;
  // (Codex 7th re-review) also while the mode is not known: what the run said itself (fills-ledger refusal) is not lost
  const liveBlocked = mode === 'paper' || mode === 'unknown' ? lu?.liveBlocked : undefined;
  const lastRun = !running && mode === 'live' ? lu?.lastRunNote : undefined;
  // live_idle / paper_idle: the switch side's unit says why it enters nothing (dry-run, the bot's own block line ...)
  let idleWhy: string | undefined;
  if (mode === 'live_idle' || mode === 'paper_idle') {
    const which = running ? 'running' : 'stored';
    const side = (mode === 'live_idle' ? LIVE_KEYS : PAPER_KEYS)[m].map((k) => units.find((u) => u.key === k)).filter((u): u is UnitInfo => !!u);
    const u = side.find((x) => (which === 'running' ? x.switchRunning : x.switchOn) === true) || side[0];
    // (Antigravity review 4) a unit waiting for the restart that enters nothing now says why too (its own reason, not the restart)
    // (Antigravity review 5) the unit's settings block first (AUTO_SELL_MODE / limits, with 후보 기록만), then its state
    if (u?.liveBlocked && mode === 'live_idle') idleWhy = u.liveBlocked;
    else if (u && ((u.state !== 'run' && u.state !== 'pending') || (u.state === 'pending' && u.entryRunning !== true))) {
      const why = u.stateKo.replace(/ · 재시작.*$/, '');
      if (why && why !== '적용 대기') idleWhy = why;
    }
  }
  return { mode, running, ...(afterRestart ? { afterRestart } : {}), ...(liveBlocked ? { liveBlocked } : {}), ...(lastRun ? { lastRun } : {}), ...(idleWhy ? { idleWhy } : {}) };
}

/** [2026-12-13, Codex review 4] what a method whose real orders are off does with what it holds: realExit = its real holdings get
 *  exit orders (rule: METHOD_OFF_HOLDS false - r003 rule_off_holds; Edge AI / VWAP: *_LIVE_EXIT_WHEN_OFF true - side_live_exits_off),
 *  paperExit = its paper book closes its holdings (METHOD_OFF_HOLDS false). The running bot's values while it runs (`running`),
 *  else the stored ones; null = not read / not reported / an older server (nothing is claimed) */
export function offHoldings(
  c: Pick<ControlState, 'offHolds' | 'exitWhenOff' | 'status'> & Partial<Pick<ControlState, 'vrm' | 'strategySell'>>, m: TradeStrategy, running: boolean,
): { realExit: boolean | null; paperExit: boolean | null; dry: boolean; sellMode: string | null; method: TradeStrategy } {
  const v = (s: PaperModeState | undefined): string | null => (!s ? null : running ? s.running : s.effective); // bot-running-read: a mode value, not the status
  const oh = v(c.offHolds);
  const keep = oh === null ? null : oh !== 'false';
  const ex = m === 'rule' ? null : v(c.exitWhenOff?.[m]);
  // [2026-12-20] (Codex VRM live review 1) VWAP 회복 모멘텀 set to live buys into the VWAP live book: r003 keeps its exits
  // (Codex VRM live review 11) the running snapshot's live_orders.vrm true wins over the running settings
  const vrmLive = m === 'vwap' ? vrmLiveSet(c.vrm, running, c.status?.snapshot?.live_orders) : false;
  // (Codex VRM live review 2) VRM's state not known while the VWAP exits would be off: nothing is claimed
  const realExit = m === 'rule' ? (keep === null ? null : !keep) : vrmLive === true ? true : ex === null ? null : ex === 'true' ? true : vrmLive === null ? null : false;
  const dry = running ? c.status?.dry_run === true : c.status?.desired?.dry_run === true;
  // (Codex VRM live review 26) the method's own sell mode (all / stop_only / off): what the real-holdings exits actually do
  const sellMode = v(c.strategySell?.[m]?.mode ?? undefined);
  return { realExit, paperExit: keep === null ? null : !keep, dry, sellMode, method: m };
}

/** (Codex VRM live review 26 / 27) the real holdings' exits in short, by the method's sell mode (all = the full exits; VWAP with the
 *  mode not read = nothing promised - VRM live keeps its exits on; the other methods as before) */
function realSellKo(sellMode: string | null, m?: TradeStrategy): string {
  if (sellMode === 'off') return '실전 보유분 매도 안 함 (매도 설정 끔)';
  if (sellMode === 'stop_only') return '실전 보유분은 순손실 손절만 실제 주문';
  if (sellMode === null && m === 'vwap') return '실전 보유분은 매도 설정대로 (설정 확인 안 됨)';
  return '실전 보유분은 실제 주문으로 청산';
}

/** the OFF banner's line from offHoldings */
export function offHoldingsKo(h: ReturnType<typeof offHoldings>): string {
  const { realExit, paperExit, dry } = h;
  if (realExit === null || paperExit === null) return '신규 매수 안 함 · 보유분 처리는 확인 안 됨';
  if (!realExit && !paperExit) return '신규 매수도, 보유분 매도도 하지 않음';
  const real = !realExit ? '실전 보유분 매도 안 함' : dry ? '실전 보유분 청산 주문 없음 (dry-run)' : realSellKo(h.sellMode, h.method);
  return `신규 매수 안 함 · ${real} · ${paperExit ? '가상 보유분은 청산 기준으로 정리' : '가상 보유분은 그대로'}`;
}

/** [2026-12-13, Codex review 4] the note under an OFF switch (the stored settings - the switch changes only while the bot is stopped);
 *  (review 5) the next start's dry-run sends no exit order either, as the banner says */
export function offHoldNote(h: ReturnType<typeof offHoldings>, m?: TradeStrategy): string {
  if (h.realExit === null) return '보유분 처리는 서버 설정을 확인하지 못했습니다.';
  if (!h.realExit) return '실전 보유분은 직접 관리하세요.';
  if (h.dry) return '실전 보유분 청산 주문도 나가지 않습니다 (다음 시작 dry-run).';
  // (Codex VRM live review 26) the sell mode decides what the exits do: VWAP's own sentence, else the short form
  if (m === 'vwap' && h.sellMode !== 'all') return `실전 보유분은 ${vwapExitClause(h.sellMode)}`;
  if (h.sellMode === 'off' || h.sellMode === 'stop_only') return `${realSellKo(h.sellMode)}.`;
  return '실전 보유분은 봇이 청산 기준으로 매도합니다.';
}

/** [2026-12-13, Codex review 4] the card's banner input from the units and the control state - the card and the tests use this one
 *  path (the running bot's 조건값 / 후보 기록만 / holdings settings while it runs, else the stored ones) */
export function methodBannerArgs(p: { method: TradeStrategy; units: UnitInfo[]; botRunning: boolean | null; control: Pick<ControlState, 'paperLogOnly' | 'offHolds' | 'exitWhenOff' | 'status'> & Partial<Pick<ControlState, 'ruleVariant' | 'vrm' | 'strategySell'>> }): Parameters<typeof methodCardBanner>[0] | null {
  const { method: m, units, botRunning, control } = p;
  const [ka, kb] = PAIR[m];
  const ua = units.find((u) => u.key === ka);
  const ub = units.find((u) => u.key === kb);
  if (!ua || !ub) return null;
  const running = botRunning === true;
  const cm = methodCardMode({ method: m, units, botRunning });
  const { on, pick } = methodState(units, m);
  const runPick = running ? methodState(units, m, 'running').pick : null;
  // (Antigravity review 4) the running bot's 조건값 / 후보 기록만 while it runs
  const isExt = (runPick ?? pick) === 1;
  const logOnly = running ? control.paperLogOnly?.running : control.paperLogOnly?.effective;
  const rpNormal = m === 'rule' ? units.find((u) => u.key === 'rule_normal_paper') : undefined;
  const rpExt = m === 'rule' ? units.find((u) => u.key === 'rule_ext_paper') : undefined;
  const ruleMode = m === 'rule' ? ruleModeOf(units) : null;
  const rlCur = pick === 1 ? ub : ua;
  const rpCur = m === 'rule' ? (pick === 1 ? rpExt : rpNormal) : undefined;
  const active = m === 'rule' ? (ruleMode === 'paper' && rpCur ? rpCur : rlCur) : pick === 1 && !cm.liveBlocked ? ub : ua;
  // the eyebrow: a unit waiting for the restart first (the one still running, then the one to start), else the active unit
  const all = [ua, ub, rpNormal, rpExt].filter((x): x is UnitInfo => !!x);
  // (Antigravity review 5) the stored switches not known: no unit's restart state (as no restart note)
  const waiting = on === null ? undefined : all.find((x) => x.state === 'pending' && x.entryRunning === true) || all.find((x) => x.state === 'pending');
  const h = offHoldings(control, m, running);
  return {
    method: m,
    mode: cm.mode,
    running: cm.running,
    isExt,
    paperLogOnly: logOnly === 'true',
    state: waiting || (on ? active : null),
    unitLock: ua.locked || ub.locked,
    liveBlocked: cm.liveBlocked,
    afterRestart: cm.afterRestart,
    lastRun: cm.lastRun,
    idleWhy: cm.idleWhy,
    offSub: offHoldingsKo(h),
    ...(h.realExit === true && !h.dry ? { paperNote: ` · ${realSellKo(h.sellMode, m)}` } : {}),
    ...(m === 'rule' && running && !!control.ruleVariant && control.ruleVariant.running === null ? { variantUnknown: true } : {}),
  };
}

const sw = (u: UnitInfo | undefined, which: 'stored' | 'running'): boolean | null | undefined =>
  !u ? undefined : which === 'stored' ? u.switchOn : u.switchRunning ?? null;

/** the method's on state and which of its two units is on (null = not known) - the stored switches, or the running bot's */
export function methodState(units: UnitInfo[], m: TradeStrategy, which: 'stored' | 'running' = 'stored'): { on: boolean | null; pick: 0 | 1 | null } {
  if (m === 'rule') {
    const rl = [units.find((u) => u.key === 'rule_normal'), units.find((u) => u.key === 'rule_ext')];
    const rp = [units.find((u) => u.key === 'rule_normal_paper'), units.find((u) => u.key === 'rule_ext_paper')];
    if (sw(rl[0], which) || sw(rp[0], which)) return { on: true, pick: 0 };
    if (sw(rl[1], which) || sw(rp[1], which)) return { on: true, pick: 1 };
    if ((!rl[0] || sw(rl[0], which) === null) && (!rp[0] || sw(rp[0], which) === null)) return { on: null, pick: null };
    return { on: false, pick: null };
  }
  const [a, b] = PAIR[m].map((k) => units.find((u) => u.key === k));
  if (!a || !b || sw(a, which) === null || sw(b, which) === null) return { on: null, pick: null };
  if (sw(a, which)) return { on: true, pick: 0 };
  if (sw(b, which)) return { on: true, pick: 1 };
  return { on: false, pick: null };
}

/** [2026-12-11] whether the rule method is currently set to paper-only or live(+paper) */
export function ruleModeOf(units: UnitInfo[], which: 'stored' | 'running' = 'stored'): 'paper' | 'live' | null {
  if (units.some((u) => (u.key === 'rule_normal' || u.key === 'rule_ext') && sw(u, which) === true)) return 'live';
  if (units.some((u) => (u.key === 'rule_normal_paper' || u.key === 'rule_ext_paper') && sw(u, which) === true)) return 'paper';
  return null;
}

/** why the switches are locked ('' = usable): only while r003 is stopped */
export function methodLock(botRunning: boolean | null): string {
  if (botRunning === null) return '봇 상태 확인 중';
  if (botRunning) return '실행 중 - 위 "정지" 후 바꿀 수 있습니다';
  return '';
}

export function MethodOption({ name, checked, disabled, title, onSelect, children }: {
  name: string;
  checked: boolean;
  disabled: boolean;
  title?: string;
  onSelect: () => void;
  children: ReactNode;
}) {
  return (
    <label className={`opt-card${checked ? ' on' : ''}${checked || disabled ? ' dis' : ''}`} title={title}>
      <input type="radio" name={name} checked={checked} disabled={disabled} onChange={(e) => {
        if (e.currentTarget.checked && !checked) onSelect();
      }} />
      <span className="opt-txt">{children}</span>
    </label>
  );
}

/** [2026-12-15] (user "VWAP 실전으로 설정이 안 된다") why an option that is not picked cannot be picked (modeLock: e.g. 실전 needs
 *  AUTO_SELL_MODE all), one line each: the rule card's 매매 pair (가상 / 실전) and every card's pair (조건값 / 가상 · 실전) */
export function optionLockNotes({ method, ruleMode, rulePaper, ruleLive, pick, targets, modeLock }: {
  method: TradeStrategy;
  ruleMode: 'paper' | 'live' | null;
  rulePaper?: UnitInfo;
  ruleLive: UnitInfo;
  pick: number | null;
  targets: UnitInfo[];
  modeLock: (u: UnitInfo) => string;
}): string[] {
  const pairs: [string, string][] = [];
  if (method === 'rule' && rulePaper) {
    pairs.push(['가상', ruleMode === 'paper' ? '' : modeLock(rulePaper)], ['실전', ruleMode === 'live' ? '' : modeLock(ruleLive)]);
  }
  targets.forEach((u, i) => pairs.push([PAIR_KO[method][i], pick === i ? '' : modeLock(u)]));
  return [...new Set(pairs.filter(([, why]) => !!why).map(([label, why]) => `${label} 선택 불가 · ${why}`))];
}

export function MethodCards({ units, botRunning, disabled, modeLock, setUnit, extra }: {
  units: UnitInfo[];
  botRunning: boolean | null;
  /** busy / not connected / another switch running */
  disabled: boolean;
  modeLock: (u: UnitInfo) => string;
  setUnit: (u: UnitInfo, on: boolean) => void;
  /** [2026-12-20] cards after the three methods (the VWAP 회복 모멘텀 card, VrmBoardCard) */
  extra?: ReactNode;
}) {
  const control = useStore((s) => s.control);
  const lock = methodLock(botRunning);
  const card = (m: TradeStrategy): ReactNode => {
    const [ka, kb] = PAIR[m];
    const ua = units.find((u) => u.key === ka);
    const ub = units.find((u) => u.key === kb);
    if (!ua || !ub) return null;
    const rpNormal = m === 'rule' ? units.find((u) => u.key === 'rule_normal_paper') : undefined;
    const rpExt = m === 'rule' ? units.find((u) => u.key === 'rule_ext_paper') : undefined;
    const { on, pick } = methodState(units, m);
    const ruleMode = m === 'rule' ? ruleModeOf(units) : null;
    const hasRulePaper = m === 'rule' && !!rpNormal && !!rpExt && rpNormal.switchOn !== null;
    const isExt = pick === 1;
    const rlCur = isExt ? ub : ua;
    const rpCur = m === 'rule' ? (isExt ? rpExt : rpNormal) : undefined;
    const unitLock = ua.locked || ub.locked;
    const off = disabled || !!lock || on === null;
    // [2026-12-13, Codex / Antigravity re-review] the banner: the running bot's mode, the restart note from the stored one
    // (review 4) built by methodBannerArgs (the same path as the tests)
    const args = methodBannerArgs({ method: m, units, botRunning, control });
    if (!args) return null;
    const { liveBlocked } = args;
    const isLiveCard = args.mode === 'live' || args.mode === 'live_idle';
    const active = m === 'rule' ? (ruleMode === 'paper' && rpCur ? rpCur : rlCur) : isExt && !liveBlocked ? ub : ua;
    // ON from OFF: rule starts safely in paper when supported (else live fallback); Edge AI / VWAP in paper first
    const turnOn = () => {
      if (m === 'rule') {
        const ext = ruleVariantOf(control.ruleVariant?.effective) === 'extended';
        const target = hasRulePaper ? (ext ? rpExt! : rpNormal!) : ext ? ub : ua;
        setUnit(target, true);
      } else setUnit(ua, true);
    };
    const turnOff = () => setUnit(m === 'rule' ? active : ua, false);
    const banner = methodCardBanner(args);
    // (Codex review 4) the note under an OFF switch: what the bot does with the real holdings (the stored settings - the switch
    // changes only while the bot is stopped)
    const holdNote = offHoldNote(offHoldings(control, m, false), m);
    const variantTargets = m === 'rule' ? [ruleMode === 'paper' && rpNormal ? rpNormal : ua, ruleMode === 'paper' && rpExt ? rpExt : ub] : [ua, ub];
    // [2026-12-15] (user) why an option that is not picked cannot be picked, on the card (it was only in the hover title)
    const lockNotes = optionLockNotes({ method: m, ruleMode, rulePaper: rpCur, ruleLive: rlCur, pick, targets: variantTargets, modeLock });
    return (
      <div key={m} className={`unit-card m-${m} method-card mc-tone-${banner.tone}${on ? ' on' : ''}${isLiveCard ? ' live' : ''}${banner.pending ? ' pending' : ''}`}>
        <div className="mc-banner" title="실행 중인 봇이 알려 준 값 기준 (스위치는 저장된 설정)">
          <div className="mc-eyebrow">{banner.eyebrow}</div>
          <div className="mc-headline">{banner.headline}</div>
          <div className="mc-sub">{banner.sub}</div>
        </div>
        <div className="mc-body">
          <div className="mc-row mc-toggle-row">
            <span className="mc-lbl">자동매매</span>
            <button
              type="button"
              role="switch"
              aria-checked={on === true}
              aria-label={`${METHOD_KO[m]} 자동매매`}
              className={`mc-pill-sw${on ? ' on' : ''}${off ? ' dis' : ''}`}
              disabled={off || (!on && !!unitLock)}
              title={lock || unitLock || '켜기 / 끄기 (r003 다음 시작부터 적용)'}
              onClick={() => (on ? turnOff() : turnOn())}
            >
              <span className="mc-pill-txt">{on ? '켜짐' : '꺼짐'}</span>
              <span className="mc-pill-knob" aria-hidden="true" />
            </button>
          </div>
          {/* [2026-12-12] (user) rule card order: 매매 (가상 / 실전) first, then 조건값 (Normal / Extended) */}
          {on && m === 'rule' && rpCur && (
            <div className="mc-row mc-opt-row">
              <span className="mc-lbl">매매</span>
              <div className={`mc-opt-grid${off ? ' dis' : ''}`} role="radiogroup" aria-label="규칙 매매 실행 모드">
                <button
                  type="button"
                  role="radio"
                  aria-checked={ruleMode === 'paper'}
                  className={`mc-opt paper${ruleMode === 'paper' ? ' on' : ''}`}
                  disabled={off || ruleMode === 'paper' || !!modeLock(rpCur)}
                  title={lock || modeLock(rpCur) || '실제 주문 없이 실시간 가상 매수 / 매도'}
                  onClick={() => setUnit(rpCur, true)}
                >
                  <span className="mc-dot" aria-hidden="true" />
                  <span>가상</span>
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={ruleMode === 'live'}
                  className={`mc-opt live${ruleMode === 'live' ? ' on' : ''}`}
                  disabled={off || ruleMode === 'live' || !!modeLock(rlCur)}
                  title={lock || modeLock(rlCur) || '실제 계좌로 매수 주문 · 실전 중에는 가상 신규 매수 없음 (확인 창 2회)'}
                  onClick={() => setUnit(rlCur, true)}
                >
                  <span className="mc-dot" aria-hidden="true" />
                  <span>실전</span>
                </button>
              </div>
            </div>
          )}
          {on && (
            <div className="mc-row mc-opt-row">
              <span className="mc-lbl">{PAIR_LABEL[m]}</span>
              <div className={`mc-opt-grid${off ? ' dis' : ''}`} role="radiogroup" aria-label={`${METHOD_KO[m]} ${PAIR_LABEL[m]}`}>
                {variantTargets.map((u, i) => {
                  const selected = pick === i;
                  const toneCls = m === 'rule' ? 'variant' : i === 1 ? 'live' : 'paper';
                  return (
                    <button
                      key={u.key}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      className={`mc-opt ${toneCls}${selected ? ' on' : ''}`}
                      disabled={off || selected || !!modeLock(u)}
                      title={lock || modeLock(u) || (i === 1 && m !== 'rule' ? '실제 계좌로 매수 주문 (확인 창 2회)' : '')}
                      onClick={() => setUnit(u, true)}
                    >
                      <span className="mc-dot" aria-hidden="true" />
                      <span>{PAIR_KO[m][i]}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
          {on &&
            lockNotes.map((t) => (
              <p key={t} className="mc-off-note mc-lock-note">
                {t}
              </p>
            ))}
          {on === false && (
            <p className="mc-off-note">
              {holdNote} 켜면 {m === 'rule' && !hasRulePaper ? '실전' : '가상'} 모드로 다시 시작합니다.
            </p>
          )}
        </div>
      </div>
    );
  };
  return (
    <>
      <div className="unit-cards tiles ctl method-cards">
        {(['rule', 'edge', 'vwap'] as TradeStrategy[]).map(card)}
        {extra}
      </div>
    </>
  );
}
