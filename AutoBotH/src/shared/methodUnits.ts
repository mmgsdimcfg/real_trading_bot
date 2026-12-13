/*
 * Update log
 * - [2026-12-12] type=change - (user "가상 or 실전 하나만") a paper unit's running state also needs its method's real-order switch
 *   reported (vwap_paper: vwapMode + vwapLive, rule paper: + ruleBuy) - the paper book buys only while the real orders are off
 * - [2026-11-30] type=feat - (user 2026-11-30) target composition mode 'split' (server r031 / g060): TargetsConfig mode /
 *   split_sizes, TargetsComposition mode / mode_fallback / tabs / vwap_extra / split_sizes, source 'vwap', targetSrcKo()
 * - [2026-11-27] type=feat - 매매 방식 현황 dashboard (user 2026-11-27 mock-up + guide, Codex review): the five run units (규칙 /
 *   Edge AI 가상 · 실전 / VWAP 가상 · 실전) with what is STORED and what the RUNNING bot does kept apart, and the per-method
 *   target symbols (server RULE_ / EDGE_ / VWAP_TARGET_CODES). Everything here is read from the control state (r016) - no state
 *   is guessed: a bot that is not running or did not report gives 'botoff' / 'unknown', never "실행 중".
 *   Real and paper of one method are exclusive in the bot (real orders on -> its paper runner only closes).
 * - [2026-11-28] type=fix - user 2026-11-28: of a method's paper and real cards exactly one is ON (or none). The paper card's
 *   switch used to be "the method is in use" and stayed ON beside the real card - it read as both running. Now paper ON = the
 *   method on with real orders off, real ON = the method on with real orders on (what the bot does: one of the two).
 * - [2026-11-29] type=feat - six units (user 2026-11-28): the rule trade is two units, 규칙 Normal / 규칙 Extended (server
 *   RULE_TRADE_VARIANT - one of the two runs, like a method's paper / real pair). UnitKey 'rule' -> 'rule_normal' / 'rule_ext',
 *   UNIT_TAG (the small label beside the name), activeRuleUnit (the rule unit the day's rule records belong to).
 */

import type { ControlState } from './control';
import { ruleVariantOf, type PaperModeState, type RuleVariant } from './paper';
import { strategyModes, type TradeStrategy } from './strategy';

export type UnitKey = 'rule_normal_paper' | 'rule_normal' | 'rule_ext_paper' | 'rule_ext' | 'edge_paper' | 'edge_live' | 'vwap_paper' | 'vwap_live';
export const UNIT_KEYS: UnitKey[] = ['rule_normal_paper', 'rule_normal', 'rule_ext_paper', 'rule_ext', 'edge_paper', 'edge_live', 'vwap_paper', 'vwap_live'];
export const UNIT_METHOD: Record<UnitKey, TradeStrategy> = { rule_normal_paper: 'rule', rule_normal: 'rule', rule_ext_paper: 'rule', rule_ext: 'rule', edge_paper: 'edge', edge_live: 'edge', vwap_paper: 'vwap', vwap_live: 'vwap' };
export const UNIT_MODE: Record<UnitKey, 'live' | 'paper'> = { rule_normal_paper: 'paper', rule_normal: 'live', rule_ext_paper: 'paper', rule_ext: 'live', edge_paper: 'paper', edge_live: 'live', vwap_paper: 'paper', vwap_live: 'live' };
export const UNIT_KO: Record<UnitKey, string> = { rule_normal_paper: '규칙 매매', rule_normal: '규칙 매매', rule_ext_paper: '규칙 매매', rule_ext: '규칙 매매', edge_paper: 'Edge AI 매매', edge_live: 'Edge AI 매매', vwap_paper: 'VWAP 매매', vwap_live: 'VWAP 매매' };
/** the small label beside the name: which of the method's units this is */
export const UNIT_TAG: Record<UnitKey, string> = { rule_normal_paper: 'Normal 가상', rule_normal: 'Normal', rule_ext_paper: 'Extended 가상', rule_ext: 'Extended', edge_paper: '가상', edge_live: '실전', vwap_paper: '가상', vwap_live: '실전' };
export const UNIT_SHORT: Record<UnitKey, string> = { rule_normal_paper: '규칙(Normal·가상)', rule_normal: '규칙(Normal)', rule_ext_paper: '규칙(Extended·가상)', rule_ext: '규칙(Extended)', edge_paper: 'AI(가상)', edge_live: 'AI(실전)', vwap_paper: 'VWAP(가상)', vwap_live: 'VWAP(실전)' };
/** the rule unit of a variant / the variant of a rule unit (undefined: not a rule unit) */
export const RULE_UNIT: Record<RuleVariant, UnitKey> = { normal: 'rule_normal', extended: 'rule_ext' };
export const RULE_PAPER_UNIT: Record<RuleVariant, UnitKey> = { normal: 'rule_normal_paper', extended: 'rule_ext_paper' };
export const UNIT_VARIANT: Partial<Record<UnitKey, RuleVariant>> = { rule_normal_paper: 'normal', rule_normal: 'normal', rule_ext_paper: 'extended', rule_ext: 'extended' };

/** run: new entries by the running bot · pending: running and stored differ (applied by a restart) · closing: paper unit while
 *  the method places real orders (no new paper entries) · stop: off · botoff: the bot is not running · unknown: not reported */
export type UnitState = 'run' | 'pending' | 'closing' | 'stop' | 'botoff' | 'unknown';

export interface UnitInfo {
  key: UnitKey;
  method: TradeStrategy;
  mode: 'live' | 'paper';
  /** what the unit's switch shows (stored): rule = rule buys, paper = the method on with real orders off, live = the method on
   *  with real orders on - of a method's two cards at most one is on. null = the server does not know the key / not read yet */
  switchOn: boolean | null;
  /** the switch cannot be used here, and why ('' = usable) */
  locked: string;
  /** new entries of this unit under the STORED settings (after the next start) */
  entryStored: boolean | null;
  /** new entries of this unit in the RUNNING bot (null = not running / not reported) */
  entryRunning: boolean | null;
  state: UnitState;
  stateKo: string;
  /** [2026-12-13] vwap_live only: its switch is on but the VWAP trade buys on paper, and why (AUTO_SELL_MODE / the bot refused) */
  liveBlocked?: string;
}

type Modes = Pick<ControlState, 'strategy' | 'ruleBuy' | 'rulePaperMode' | 'ruleVariant' | 'paper' | 'paperLogOnly' | 'edgeLive' | 'vwapMode' | 'vwapLive' | 'autoSell'> & { status?: ControlState['status'] };
type ModeKey = Exclude<keyof Modes, 'status'>;
const KEYS: ModeKey[] = ['strategy', 'ruleBuy', 'rulePaperMode', 'ruleVariant', 'paper', 'paperLogOnly', 'edgeLive', 'vwapMode', 'vwapLive', 'autoSell'];
/** the same state with every running value dropped (what the next start would do) / required (what the running bot does) */
function view(c: Modes, which: 'stored' | 'running'): Modes {
  const out: Modes = {};
  for (const k of KEYS) {
    const m = c[k] as PaperModeState | undefined;
    if (!m) continue;
    out[k] = which === 'stored' ? { ...m, running: null } : { ...m, effective: m.running ?? '' };
  }
  return out;
}
const runningKnown = (c: Modes, keys: readonly ModeKey[]): boolean => keys.every((k) => !c[k] || (c[k] as PaperModeState).running !== null);

const STATE_KO: Record<UnitState, string> = { run: '실행 중', pending: '적용 대기', closing: '신규 진입 중지', stop: '중지', botoff: '봇 꺼짐', unknown: '확인 불가' };

/** what the bot itself said beyond the settings [Codex review: a switch that is on is not always a method that buys] */
export interface UnitHints {
  /** r016 status.dry_run: the bot sends no order at all */
  dryRun?: boolean;
  /** the last start / block line of a real-order strategy in the day's log: 'off' = it said new buys are off (why), 'blocked' =
   *  stopped for now (a recent line) */
  liveNote?: Partial<Record<'edge' | 'vwap', 'on' | 'off' | 'blocked'>>;
}

/** a block line older than this no longer says "stopped now" */
export const BLOCK_NOTE_FRESH_MS = 11 * 60 * 1000;

/** the newest start / block line of each real-order strategy (`ref`: the time of the last log line read) */
export function liveNotes(
  notes: { strategy: 'edge' | 'vwap'; mode: string; kind: string; lastTs: number }[] | undefined,
  ref: number,
): NonNullable<UnitHints['liveNote']> {
  const out: NonNullable<UnitHints['liveNote']> = {};
  for (const n of notes || []) {
    if (n.mode !== 'live') continue;
    if (n.kind === 'on' || n.kind === 'off') out[n.strategy] = n.kind;
    else if (n.kind === 'blocked') out[n.strategy] = ref - n.lastTs <= BLOCK_NOTE_FRESH_MS ? 'blocked' : out[n.strategy] === 'blocked' ? 'on' : out[n.strategy];
  }
  return out;
}

/** `botRunning`: r016 status.running (null = no status yet / unreachable) */
export function unitInfos(c: Modes, botRunning: boolean | null, hints: UnitHints = {}): UnitInfo[] {
  // [2026-12-13] status: the running r003's own word on its real VWAP orders (snapshot.live_orders) - the running view.
  // (Codex / Antigravity re-review) the stored view takes it only for a refusal by the run itself (its settings allowed the real
  // orders: dry-run / fills ledger) that a restart keeps (not a dry-run the next start drops) - a stopped-by-settings run
  // (VWAP live off, AUTO_SELL_MODE) leaves the stored view to the stored settings, so the restart badge stays
  const st = c.status;
  const running = strategyModes({ ...view(c, 'running'), status: st });
  const vwapRefused = botRunning === true && strategyModes(view(c, 'running')).vwap.live === true && running.vwap.live === false;
  // (re-review) why the run refused them: r003 live_orders.vwap_refused (an older r003: a dry-run run = dry_run)
  const refusedWhy = !vwapRefused ? '' : st?.snapshot?.live_orders?.vwap_refused || (st?.dry_run === true ? 'dry_run' : '');
  // a dry-run refusal: the next start's own dry_run decides (r003.env, status.desired - both directions); fills ledger / settings
  // limits: a restart refuses them again
  const refusalStays = vwapRefused && refusedWhy !== 'dry_run';
  const stored = strategyModes({ ...view(c, 'stored'), ...(st ? { status: { ...st, running: false } } : {}) }, { vwapOff: refusalStays });
  const sm = c.strategy?.effective ?? null;
  const edgeOnly = sm === 'edge';
  const edgeOnlyRunning = (c.strategy?.running ?? null) === 'edge';
  const normal = sm === null || sm === 'normal';
  // [2026-11-29] the rule trade's two units: the stored / running RULE_TRADE_VARIANT picks one (a server without the key: normal)
  const variantStored: RuleVariant = ruleVariantOf(c.ruleVariant?.effective);
  const variantRunning: RuleVariant = ruleVariantOf(c.ruleVariant ? c.ruleVariant.running : 'normal');
  const methodKeys: Record<TradeStrategy, ModeKey[]> = { rule: ['strategy', 'ruleBuy', 'ruleVariant'], edge: ['strategy', 'paper', 'edgeLive', 'paperLogOnly'], vwap: ['strategy', 'vwapMode', 'vwapLive', 'autoSell'] };
  // [2026-12-13, Codex review] the real-order switch a paper unit waits on: not reported (key missing) = unknown, not "run"
  const liveKey: Partial<Record<TradeStrategy, ModeKey>> = { rule: 'ruleBuy', vwap: 'vwapLive' };
  const rulePaperStored = c.rulePaperMode ? c.rulePaperMode.effective === 'paper' : false;
  const methodOn: Record<TradeStrategy, boolean | null> = {
    rule: c.ruleBuy ? c.ruleBuy.effective === 'true' : c.strategy ? true : null,
    edge: c.paper ? c.paper.effective === 'paper' : null,
    vwap: c.vwapMode ? c.vwapMode.effective === 'paper' : null,
  };
  return UNIT_KEYS.map((key) => {
    const method = UNIT_METHOD[key];
    const mode = UNIT_MODE[key];
    const s = stored[method];
    const r = running[method];
    const variant = UNIT_VARIANT[key];
    let entryStored = mode === 'live' ? s.live : s.paper;
    if (variant && entryStored !== null) entryStored = entryStored && variantStored === variant;
    // [2026-12-12] a paper unit runs only while its method's real orders are off: their switch must be reported too
    const keys = variant && mode === 'paper' ? (['strategy', 'rulePaperMode', 'ruleVariant', 'ruleBuy'] as const) : methodKeys[method];
    const lk = mode === 'paper' ? liveKey[method] : undefined;
    const known = botRunning === true && runningKnown(c, keys) && (!lk || !!c[lk]);
    let entryRunning = known ? (mode === 'live' ? r.live : r.paper) : null;
    if (variant && entryRunning !== null) entryRunning = entryRunning && variantRunning === variant;
    // Edge AI real orders beside the rule trade need the Edge AI trade itself on in the running bot (r003 _edge_live_config_ok)
    if (key === 'edge_live' && entryRunning && !edgeOnlyRunning && c.paper && c.paper.running !== 'paper') entryRunning = false;
    let switchOn: boolean | null;
    let locked = '';
    if (variant) {
      if (mode === 'paper') {
        switchOn = !c.rulePaperMode ? null : rulePaperStored && variantStored === variant && methodOn.rule !== true;
        if (!c.rulePaperMode || (variant === 'extended' && !c.ruleVariant)) locked = '서버가 이 설정을 모릅니다';
        else if (!normal) locked = edgeOnly ? 'Edge AI 단독 모드' : '서버 매매 방식이 normal 이 아님';
      } else {
        switchOn = methodOn.rule === null ? null : methodOn.rule && variantStored === variant;
        if (!c.ruleBuy || (variant === 'extended' && !c.ruleVariant)) locked = '서버가 이 설정을 모릅니다';
        else if (!normal) locked = edgeOnly ? 'Edge AI 단독 모드' : '서버 매매 방식이 normal 이 아님';
      }
    } else {
      const live = method === 'edge' ? c.edgeLive : c.vwapLive;
      const liveOn = !!live && live.effective === 'true' && methodOn[method] === true;
      if (mode === 'paper') {
        switchOn = methodOn[method] === null ? null : methodOn[method] === true && !liveOn;
        if (switchOn === null) locked = '서버가 이 설정을 모릅니다';
        else if (method === 'edge' && !normal) locked = edgeOnly ? 'Edge AI 단독 모드 · 실전' : '서버 매매 방식이 normal 이 아님';
      } else {
        switchOn = live && methodOn[method] !== null ? liveOn : null;
        if (!live || methodOn[method] === null) locked = '서버가 이 설정을 모릅니다';
        // [Codex review] real orders beside the rule trade exist only in the normal mode (the server refuses them otherwise)
        else if (!normal) locked = method === 'edge' && edgeOnly ? '단독 모드 · 실전' : '서버 매매 방식이 normal 이 아님';
      }
      // TRADING_STRATEGY_MODE=edge: the Edge AI trade IS the real trade (no paper beside it) - the cards say so, locked
      if (method === 'edge' && edgeOnly) switchOn = mode === 'live';
    }
    let state: UnitState;
    if (botRunning === null) state = 'unknown';
    else if (!botRunning) state = entryStored ? 'botoff' : 'stop';
    else if (entryRunning === null) state = 'unknown';
    else if (entryRunning) state = entryStored === false ? 'pending' : 'run';
    else if (entryStored) state = 'pending';
    else if (mode === 'paper' && r.live) state = 'closing';
    else state = 'stop';
    let stateKo = STATE_KO[state];
    if (state === 'pending') stateKo = entryRunning ? '실행 중 · 재시작 후 꺼짐' : '적용 대기 · 재시작 후 켜짐';
    if (state === 'pending' && key === 'edge_paper' && !entryRunning && c.paper?.running === 'paper' && c.paperLogOnly?.running === 'true')
      stateKo = '후보 기록만 · 재시작 후 가상 매수';
    if (state === 'closing') stateKo = '신규 진입 중지 · 실전 우선';
    if (state === 'botoff') stateKo = '봇 꺼짐 · 설정 ON';
    // [Codex review] Edge AI paper on with "candidates only" (EDGE_ONLY_LOG_ONLY): the card is on but it buys nothing on paper
    if (key === 'edge_paper' && switchOn && !entryStored && c.paperLogOnly?.effective === 'true' && (state === 'stop' || state === 'botoff'))
      stateKo = botRunning ? '후보 기록만 (가상 매수 안 함)' : '봇 꺼짐 · 후보 기록만';
    if (state === 'run' && mode === 'live') {
      const note = method === 'rule' ? undefined : hints.liveNote?.[method];
      if (hints.dryRun) {
        state = 'stop';
        stateKo = '주문 안 함 (dry-run)';
        entryRunning = false;
      } else if (note === 'off') {
        state = 'stop';
        stateKo = '신규 매수 꺼짐 (봇 기록)';
        entryRunning = false;
      } else if (note === 'blocked') {
        state = 'closing';
        stateKo = '신규 매수 중단 (봇 기록)';
        entryRunning = false;
      } else if (method !== 'rule') stateKo = '실행 중 (설정 기준)';
    }
    // still running until the restart, but the bot said it stopped buying [Codex review]
    if (state === 'pending' && mode === 'live' && entryRunning && method !== 'rule') {
      const note = hints.liveNote?.[method];
      if (hints.dryRun) stateKo = '주문 안 함 (dry-run) · 재시작 후 꺼짐';
      else if (note === 'off') stateKo = '신규 매수 꺼짐 (봇 기록) · 재시작 후 꺼짐';
      else if (note === 'blocked') stateKo = '신규 매수 중단 (봇 기록) · 재시작 후 꺼짐';
      if (hints.dryRun || note === 'off' || note === 'blocked') entryRunning = false;
    }
    // [2026-12-13, Codex re-review] the VWAP real-order switch is on but the VWAP trade buys on paper: say why on the live unit
    let liveBlocked: string | undefined;
    if (key === 'vwap_live' && switchOn) {
      if (botRunning === true) {
        // (re-review) the running bot: its own values - real orders going out are never shown as paper (a stored change waits
        // for the restart: 'pending'); an unreported AUTO_SELL_MODE says nothing (absent key = an older server without the gate)
        const asRun = c.autoSell ? c.autoSell.running : 'all';
        const whyKo = refusedWhy === 'dry_run' ? 'dry-run 실행 · 주문 안 함' : refusedWhy === 'fills_ledger' ? '체결 장부 없음 / 손상'
          : refusedWhy === 'config' ? '실전 한도 / 청산값 설정' : 'dry-run / 체결 장부';
        if (entryRunning === true) liveBlocked = undefined;
        // (Antigravity re-review) only while the running bot really trades VWAP (on paper): not a VWAP trade that is off
        else if (c.vwapLive?.running === 'true' && c.vwapMode?.running === 'paper' && asRun !== null && asRun !== 'all')
          liveBlocked = '자동 매도 방식이 all 이 아님 (실행 중) · 가상 매매로 동작';
        else if (vwapRefused) liveBlocked = `봇이 실전 주문을 켜지 않음 (${whyKo}) · 가상 매매로 동작`;
      } else if (c.autoSell && c.autoSell.effective !== 'all') liveBlocked = '자동 매도 방식이 all 이 아님 · 가상 매매로 동작';
      else if (st?.desired?.dry_run === true) liveBlocked = '다음 시작이 dry-run (주문 안 함) · 가상 매매로 동작';
      if (liveBlocked && state === 'stop') stateKo = liveBlocked;
    }
    return { key, method, mode, switchOn, locked, entryStored, entryRunning, state, stateKo, ...(liveBlocked ? { liveBlocked } : {}) };
  });
}

/** [2026-11-29] the rule unit the day's rule records belong to: the running bot's variant, else the stored one (the log does not
 *  say which variant wrote a line - one variant runs at a time) */
export function activeRuleUnit(c: Pick<ControlState, 'ruleVariant'>, botRunning: boolean | null): UnitKey {
  const v = c.ruleVariant;
  return RULE_UNIT[ruleVariantOf(botRunning && v && v.running !== null ? v.running : v?.effective)];
}

/** units whose new entries the running bot confirmed */
export const runningUnits = (units: UnitInfo[]): number => units.filter((u) => u.entryRunning === true).length;

// ---- per-method target symbols ------------------------------------------------------------------------------------------------
export const METHOD_TARGET_KEYS: Record<TradeStrategy, string> = { rule: 'RULE_TARGET_CODES', edge: 'EDGE_TARGET_CODES', vwap: 'VWAP_TARGET_CODES' };
export const METHOD_TARGET_MAX = 300;

export interface MethodTargetState {
  /** stored list (the next start); empty = the method's whole scope */
  effective: string[];
  /** the running bot's list; null = not running / a bot from before the lists */
  running: string[] | null;
  pending: boolean;
}
export type MethodTargets = Partial<Record<TradeStrategy, MethodTargetState>>;

const codes = (v: unknown): string[] | null => (Array.isArray(v) && v.every((x) => typeof x === 'string') ? (v as string[]).slice().sort() : null);

/** `get RULE_TARGET_CODES EDGE_TARGET_CODES VWAP_TARGET_CODES` data -> state (a method the server does not know is left out) */
export function parseMethodTargets(data: unknown): MethodTargets {
  const vals = (data as { values?: Record<string, Record<string, unknown>> } | null)?.values;
  const out: MethodTargets = {};
  for (const m of Object.keys(METHOD_TARGET_KEYS) as TradeStrategy[]) {
    const v = vals?.[METHOD_TARGET_KEYS[m]];
    const eff = codes(v?.effective);
    if (!v || !eff) continue;
    const run = v.running === null || v.running === undefined ? null : codes(v.running);
    out[m] = { effective: eff, running: run, pending: !!v.pending || (run !== null && run.join(',') !== eff.join(',')) };
  }
  return out;
}

/** the list the board marks rows with: the running bot's when it is known, else the stored one. `from` says which */
export function targetsInUse(t: MethodTargetState | undefined, botRunning: boolean | null = false): { list: string[]; from: 'running' | 'stored' | 'none' | 'unknown' } {
  if (!t) return { list: [], from: 'none' };
  if (t.running !== null) return { list: t.running, from: 'running' };
  // [Codex review] the bot runs but did not report its list: the stored list may not be what it uses - nothing is marked
  if (botRunning !== false) return { list: [], from: 'unknown' };
  return { list: t.effective, from: 'stored' };
}

/** what to store for a picked set: all watched symbols picked (or none) = no list. Codes outside `watched` that are kept stay. */
export function targetListToStore(picked: Iterable<string>, watched: string[]): string[] {
  const set = new Set(picked);
  const all = watched.length > 0 && watched.every((c) => set.has(c));
  if (!set.size || (all && [...set].every((c) => watched.includes(c)))) return [];
  return [...set].filter((c) => /^[0-9A-Z]{6}$/.test(c)).sort();
}

/** [2026-11-30] is `code` a target of each method? A method without a list (empty = its whole scope), one the server does not know
 *  and one whose running list is unknown count every symbol */
export function methodMembership(targets: MethodTargets | undefined, botRunning: boolean | null): (m: TradeStrategy, code: string | null | undefined) => boolean {
  const sets = {} as Record<TradeStrategy, Set<string> | null>;
  for (const m of Object.keys(METHOD_TARGET_KEYS) as TradeStrategy[]) {
    const t = targetsInUse(targets?.[m], botRunning);
    sets[m] = t.from === 'running' || t.from === 'stored' ? (t.list.length ? new Set(t.list) : null) : null;
  }
  return (m, code) => !!code && (sets[m] === null || sets[m]!.has(code));
}

/** [2026-12-05] r016 `targets history --date D` data (the lists the bot traded with on D, from the change history) -> state, as a
 *  running list so methodMembership uses it whether a bot runs now or not. A method the answer lacks is left out (= every symbol) */
export function parseDayTargets(data: unknown): MethodTargets {
  const vals = (data as { values?: Record<string, { codes?: unknown }> } | null)?.values;
  const out: MethodTargets = {};
  for (const m of Object.keys(METHOD_TARGET_KEYS) as TradeStrategy[]) {
    const c = codes(vals?.[METHOD_TARGET_KEYS[m]]?.codes);
    if (c) out[m] = { effective: c, running: c, pending: false };
  }
  return out;
}

export const targetsKo = (list: string[]): string => (list.length ? `${list.length}종목 지정` : '전체 (지정 없음)');

// ---- automatic composition of the target lists (server r031 / r016 `targets`) -------------------------------------------------
/** [2026-11-27] user 2026-11-27: A = the scanner's picks; rule = A + the scan ranking up to sizes.rule (30); Edge AI = A + the
 *  ranking after that up to sizes.edge (50); VWAP = the union. include / exclude: kept from day to day. auto: the post-close job
 *  composes (false: it copies the picks as before; the composition can still be applied by hand). */
export interface TargetsConfig {
  auto: boolean;
  /** [2026-11-30] 'split' (user 2026-11-30, the server default): each method its own symbols - Select (g002 picks) / VWAP / Edge AI
   *  from the scan job's selection (g060), none in two lists; 'ranking': A + the scan ranking (above) */
  mode?: 'split' | 'ranking';
  /** [2026-11-30] split: how many of each selection list become the method's targets (rule 25 / VWAP 15 / Edge AI 50) */
  split_sizes?: Record<TradeStrategy, number>;
  sizes: { rule: number; edge: number };
  exclude_funds: boolean;
  include: Record<TradeStrategy, string[]>;
  exclude: Record<TradeStrategy, string[]>;
  updated_at?: string;
  updated_by?: string;
}
/** where a watched symbol of the composition comes from */
export type TargetSrc = 'A' | 'rule' | 'edge' | 'vwap' | 'manual';
export interface TargetRow {
  name: string;
  src: TargetSrc;
  /** rank / score / eligible / fail reasons of the scan (null: the scan does not know the symbol) */
  rank: number | null;
  score: number | null;
  eligible: boolean | null;
  fail: string;
  /** the methods whose list holds it */
  in: TradeStrategy[];
  /** the methods whose always-include list holds it */
  included: TradeStrategy[];
}
export interface TargetsComposition {
  /** [2026-11-30] how it was composed (absent = an older server: 'ranking') */
  mode?: 'split' | 'ranking';
  /** [2026-11-30] split was asked for but the scan job's selection files are missing - the ranking was used, and why */
  mode_fallback?: string;
  /** [2026-12-01] split: a selection list that came out empty, "method: status" (g060 status: model_failed / none_passed / ...) */
  split_warn?: string[];
  /** [2026-12-01] split: rule / VWAP targets past the tick slots (always-includes pushed them) - they get no ticks, cannot buy */
  tick_short?: string[];
  /** [2026-12-01] split: VWAP targets added on the tick slots a short rule list left (rule + VWAP stays within split rule + vwap) */
  vwap_fill?: number;
  split_sizes?: Record<TradeStrategy, number>;
  /** [2026-11-30] split: the full selection lists (up to 50) - AutoBotHtsH's watchlist tabs */
  tabs?: { select: { code: string; name: string }[]; vwap: { code: string; name: string }[]; edge: { code: string; name: string }[] };
  vwap_extra?: string[];
  a: string[];
  rule_extra: string[];
  edge_extra: string[];
  lists: Record<TradeStrategy, string[]>;
  watch: { code: string; name: string }[];
  rows: Record<string, TargetRow>;
  tick_cap: number;
  /** watched symbols past the tick collector's limit: no tick feed (the rule trade and the VWAP trade cannot buy them) */
  no_tick: string[];
  dropped: string[];
  sizes: { rule: number; edge: number };
  /** extras the ranking could not supply (split: symbols a selection list was short of, per method) */
  short: Partial<Record<TradeStrategy, number>>;
  /** always-excluded codes that the composition would have listed */
  excluded: Record<TradeStrategy, string[]>;
  scan_file?: string | null;
  fund_filter?: boolean;
  /** fingerprint of the lists + the watch order: sent back with `apply` so what is stored is what was shown */
  digest?: string;
}
export interface TargetsDoc {
  ok: boolean;
  error?: string;
  /** scan date the composition was made from */
  date?: string | null;
  config: TargetsConfig;
  /** 'missing' = no config stored yet (defaults), 'broken' = the file cannot be read */
  config_state: 'missing' | 'ok' | 'broken';
  composition?: TargetsComposition;
  /** the three lists stored now (what r003 uses after its next start) */
  stored: Record<TradeStrategy, string[]>;
  watch_now: string[];
  tick_cap: number;
  /** watched symbols r003 polls at a time (the rest wait and rotate in); 0 = not told */
  active_size?: number;
  applied?: boolean;
  for_trading_day?: string | null;
}
export const TARGET_SRC_KO: Record<TargetSrc, string> = { A: 'A (선별)', rule: '순위 추가 (규칙)', edge: '순위 추가 (Edge)', vwap: 'VWAP 선별', manual: '수동 포함' };
/** [2026-11-30] the source label of a row: in a split composition the lists are selections of their own */
export const targetSrcKo = (src: TargetSrc, split: boolean): string =>
  split ? ({ A: 'Select (선별)', rule: 'Select (선별)', edge: 'EdgeAI 선별', vwap: 'VWAP 선별', manual: '수동 포함' } as Record<TargetSrc, string>)[src] : TARGET_SRC_KO[src];

/** the composed list of a method equals what is stored for it (order ignored) */
export function targetsApplied(doc: TargetsDoc | null | undefined, m: TradeStrategy): boolean | null {
  const c = doc?.composition;
  if (!doc || !c) return null;
  const a = [...c.lists[m]].sort().join(',');
  const b = [...(doc.stored[m] || [])].sort().join(',');
  return a === b;
}
