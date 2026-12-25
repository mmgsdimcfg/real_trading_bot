/*
 * Update log
 * - [2026-11-05] type=test - Remote control (guide 20261105 section 5): r016 response parsing for every example (1.1-1.6) plus
 *   rc 2/3 and noise around the JSON, shell quoting (Korean, spaces, JSON string values, rejected ; ` '), service button rules,
 *   market-hours check, value-editor parsing per type (int rejects fractions, dict JSON errors block the save, only changed keys
 *   are sent), watchlist row checks / stdin body, and the main-process exec wrapper with a mocked SSH exec (command string, stdin,
 *   serial queue)
 * - [2026-11-07] type=test - NXT: parseNxt on the r016 `get ENABLE_NXT_SESSION` output, resolveSessionOpen (auto follows the running
 *   value, then the stored one; unknown / manual -> the manual time, bad manual -> 09:00)
 */

import { describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ dialog: {}, ipcMain: { handle: vi.fn() } }));

import {
  collectorReasonKo,
  dayRollTarget,
  isNxtOnlyHours,
  buildR016Command,
  serverCodeDir,
  statusPollMs,
  kstNowIso,
  quoteCacheMs,
  CHART_CACHE_MS,
  checkWatchRows,
  collectChanges,
  extractJson,
  historyText,
  initialDraft,
  isMarketHours,
  parseDraft,
  parseR016Output,
  pctHint,
  pendingCount,
  serviceButtons,
  setArgs,
  watchlistStdin,
  writerName,
  parseNxt,
  resolveSessionOpen,
  type R016Status,
  type SchemaKey,
  fmtBytes,
  parseTickCodes,
} from '../src/shared/control';
import { R016Client, SESSION_CHANGED, isR016Read } from '../src/main/control';
import { shellQuote } from '../src/shared/shell';

// ---- fixtures (guide 1.1 - 1.6) ----

const STATUS: R016Status = {
  generated_at: '2026-11-05T22:29:15',
  service: { available: true, unit: 'autobot-r003.service', loaded: true, active_state: 'inactive', sub_state: 'dead', main_pid: null, started_at: null, restarts: 0, result: 'success' },
  running: false,
  external_r003: [],
  env: { R003_DRY_RUN: '0', AUTO_TRADING_RISK_PROFILE: 'neutral' },
  dry_run: false,
  risk_profile: 'neutral',
  override_count: 0,
  override_errors: [],
  pending: {
    overrides: { path: '/r/runtime/config/live_overrides.json', mtime: null, changed_since_start: false },
    env: { path: '/r/runtime/config/r003.env', mtime: null, changed_since_start: false },
    watchlist: { path: '/r/live_trading/r004_trade_watchlist_today.txt', mtime: '2026-11-05T17:46:11', changed_since_start: false },
  },
  pending_restart: false,
  latest_main_log: '/data/srv/autobot/runtime/log/20261105/r003_trade_live_execute_20261105_083236.log',
  watchlist_codes: 7,
};

const running = (patch: Partial<R016Status> = {}): R016Status => ({
  ...STATUS,
  running: true,
  service: { ...STATUS.service, active_state: 'active', sub_state: 'running', main_pid: 4242, started_at: '2026-11-05T08:32:36' },
  ...patch,
});

const j = (o: unknown) => JSON.stringify(o, null, 2);

describe('r016 response parser', () => {
  it('1.1 status', () => {
    const r = parseR016Output<R016Status>(j(STATUS), '', 0);
    expect(r.ok).toBe(true);
    expect(r.data?.service.active_state).toBe('inactive');
    expect(r.data?.pending.watchlist?.mtime).toBe('2026-11-05T17:46:11');
  });

  it('1.2 start ok / external r003 refusal (rc 2) / systemctl failure (rc 3)', () => {
    const ok = parseR016Output(j({ ok: true, verb: 'start', stderr: '', service: { active_state: 'active', main_pid: 4242 } }), '', 0);
    expect(ok.ok).toBe(true);
    const ext = parseR016Output(
      j({ ok: false, error: 'r003 already running outside the service (screen/terminal?) - stop it first', external_r003: [{ pid: 777, cmdline: 'python r003' }] }),
      '',
      2,
    );
    expect(ext.ok).toBe(false);
    expect(ext.rc).toBe(2);
    expect(ext.error).toContain('already running outside the service');
    const sys = parseR016Output(j({ ok: false, verb: 'stop', stderr: 'Failed to stop autobot-r003.service: Access denied' }), '', 3);
    expect(sys.ok).toBe(false);
    expect(sys.error).toBe('Failed to stop autobot-r003.service: Access denied');
  });

  it('1.3 schema', () => {
    const r = parseR016Output<{ keys: SchemaKey[] }>(
      j({ generated_at: 'x', overrides_file: 'f', errors: [], keys: [{ key: 'ENABLE_PROFIT_LOCK', type: 'bool', base: true, override: null, has_override: false, effective: true, pending: false }] }),
      '',
      0,
    );
    expect(r.ok).toBe(true);
    expect(r.data?.keys[0].type).toBe('bool');
  });

  it('1.4 conditions with values_meta', () => {
    const doc = {
      generated_at: 'x',
      buy: [{ order: 0, no: 10, func: '_010', stage: 'CONTEXT', title: 't', description: '', values: { ENABLE_MARKET_REGIME_GATE: true }, values_meta: { ENABLE_MARKET_REGIME_GATE: { editable: true, type: 'bool', base: true, override: null, has_override: false, pending: false } } }],
      sell: [],
      overrides: {},
      override_errors: [],
    };
    const r = parseR016Output<typeof doc>(j(doc), '', 0);
    expect(r.ok).toBe(true);
    expect(r.data?.buy[0].values_meta.ENABLE_MARKET_REGIME_GATE.editable).toBe(true);
  });

  it('1.5 set accepted / partly rejected (rc 2) / history', () => {
    const ok = parseR016Output(j({ ok: true, accepted: { ENABLE_PROFIT_LOCK: false }, rejected: {}, restart_required: true }), '', 0);
    expect(ok.ok).toBe(true);
    const part = parseR016Output<{ accepted: Record<string, unknown>; rejected: Record<string, string> }>(
      j({ ok: false, accepted: { MAX_OPEN_POSITIONS: 2 }, rejected: { ENABLE_PROFIT_LOCK: 'type mismatch (expected bool, got int)' } }),
      '',
      2,
    );
    expect(part.ok).toBe(false);
    expect(part.data?.accepted).toEqual({ MAX_OPEN_POSITIONS: 2 });
    expect(part.error).toContain('ENABLE_PROFIT_LOCK: type mismatch');
    const h = parseR016Output<{ rows: unknown[] }>(j({ rows: [{ ts: '2026-11-05T22:30:00', by: 'autoboth@hjcho', action: 'set', changes: { ENABLE_PROFIT_LOCK: { from: true, to: false } } }] }), '', 0);
    expect(h.data?.rows).toHaveLength(1);
  });

  it('1.6 watchlist get / set', () => {
    const g = parseR016Output<{ codes: unknown[] }>(j({ path: 'p', mtime: '2026-11-05T17:46:11', header: ['# x'], codes: [{ code: '161390', name: '한국타이어앤테크놀로지' }] }), '', 0);
    expect(g.ok).toBe(true);
    expect(g.data?.codes).toHaveLength(1);
    const s = parseR016Output<{ backup: string }>(j({ ok: true, count: 7, backup: '/r/runtime/config/watchlist_backup/r004_20261105_223000.txt', path: 'p' }), '', 0);
    expect(s.data?.backup).toContain('watchlist_backup');
  });

  it('noise before/after the JSON is cut off (first { .. last })', () => {
    const out = `WARNING: pandas deprecated\n${j(STATUS)}\nbye\n`;
    expect(parseR016Output(out, 'warn', 0).ok).toBe(true);
    expect(extractJson('no json here')).toBeUndefined();
  });

  it('no JSON at all -> error with the stderr tail', () => {
    const r = parseR016Output('', 'Traceback\nModuleNotFoundError: No module named x', 1);
    expect(r.ok).toBe(false);
    expect(r.error).toContain('ModuleNotFoundError');
  });

  it('exit 0 but {"error": ...} is a failure', () => {
    expect(parseR016Output(j({ error: 'unknown key FOO' }), '', 0).ok).toBe(false);
  });
});

describe('shell quoting / command building', () => {
  it('quotes Korean, spaces and JSON string values', () => {
    const cmd = buildR016Command('/data/srv/autobot', '~/venv/bin/python', 'autoboth@hjcho', ['set', 'EDGE_AI_MODE="shadow"', 'MARKET_REGIME_ETF={"KOSPI":"069500"}', '삼성 전자']);
    expect(cmd).toBe(
      `cd '/data/srv/autobot/real_trading_bot/AutoBot' && R016_BY='autoboth@hjcho' ~/'venv/bin/python' live_trading/r016_control.py 'set' 'EDGE_AI_MODE="shadow"' 'MARKET_REGIME_ETF={"KOSPI":"069500"}' '삼성 전자'`,
    );
  });
  it('shellQuote escapes single quotes', () => {
    expect(shellQuote("a'b")).toBe(`'a'\\''b'`);
  });
  it('rejects ; ` and \' in arguments', () => {
    expect(() => buildR016Command('/r', 'py', 'me', ['set', 'X="a;b"'])).toThrow();
    expect(() => buildR016Command('/r', 'py', 'me', ['set', 'X="`id`"'])).toThrow();
    expect(() => buildR016Command('/r', 'py', 'me', ['set', "X='a'"])).toThrow();
    expect(() => buildR016Command('/r', 'py', 'me', ['set', 'X="a\nb"'])).toThrow();
  });
  it('writer name keeps only safe characters', () => {
    expect(writerName('hjcho')).toBe('autoboth@hjcho');
    expect(writerName("Jo Hyun'; rm")).toBe('autoboth@JoHyunrm');
    expect(writerName('조현')).toBe('autoboth@user');
  });
});

describe('service buttons', () => {
  it('stopped, no external -> only start', () => {
    expect(serviceButtons(STATUS, false)).toMatchObject({ start: true, stop: false, restart: false });
  });
  it('running -> stop/restart, no start', () => {
    expect(serviceButtons(running(), false)).toMatchObject({ start: false, stop: true, restart: true });
  });
  it('external r003 -> start disabled with a reason', () => {
    const b = serviceButtons({ ...STATUS, running: true, external_r003: [{ pid: 777, cmdline: 'python r003' }] }, false);
    expect(b.start).toBe(false);
    expect(b.startReason).toContain('서비스 밖');
    expect(b.stop).toBe(false);
  });
  it('running with pending changes still allows restart', () => {
    const s = running({ pending_restart: true, pending: { ...STATUS.pending, overrides: { path: 'p', mtime: 'm', changed_since_start: true } } });
    expect(serviceButtons(s, false)).toMatchObject({ start: false, restart: true });
    expect(pendingCount(s)).toBe(1);
    expect(pendingCount(STATUS)).toBe(0);
  });
  it('busy or no status -> all disabled', () => {
    expect(serviceButtons(running(), true)).toMatchObject({ start: false, stop: false, restart: false });
    expect(serviceButtons(null, false)).toMatchObject({ start: false, stop: false, restart: false });
  });
  it('crash loop (activating / auto-restart) can be stopped', () => {
    const s = { ...STATUS, service: { ...STATUS.service, active_state: 'activating', sub_state: 'auto-restart' } };
    expect(serviceButtons(s, false)).toMatchObject({ stop: true, restart: false });
  });
});

describe('market hours (server KST string, no conversion)', () => {
  it('weekday 09:00-15:30', () => {
    expect(isMarketHours('2026-11-05T08:59:59')).toBe(false);
    expect(isMarketHours('2026-11-05T09:00:00')).toBe(true);
    expect(isMarketHours('2026-11-05T15:29:00')).toBe(true);
    expect(isMarketHours('2026-11-05T15:30:00')).toBe(false);
  });
  it('weekend is closed', () => {
    expect(isMarketHours('2026-11-07T10:00:00')).toBe(false); // Saturday
    expect(isMarketHours(undefined)).toBe(false);
  });
});

describe('value editor', () => {
  const k = (key: string, type: SchemaKey['type'], base: unknown, extra: Partial<SchemaKey> = {}): SchemaKey => ({
    key,
    type,
    base,
    override: null,
    has_override: false,
    pending: false,
    ...extra,
  });

  it('widget draft per type', () => {
    expect(initialDraft(k('ENABLE_X', 'bool', true))).toBe(true);
    expect(initialDraft(k('N', 'int', 3))).toBe('3');
    expect(initialDraft(k('D', 'dict', { a: 'b' }))).toBe('{"a":"b"}');
    expect(initialDraft(k('S', 'str', 'gate', { has_override: true, override: 'shadow' }))).toBe('shadow');
  });

  it('int rejects fractions and non-numbers, passes other JSON to the server', () => {
    expect(parseDraft('int', '2')).toEqual({ ok: true, value: 2 });
    expect(parseDraft('int', '1.5').ok).toBe(false);
    expect(parseDraft('int', '2.0').ok).toBe(false);
    expect(parseDraft('int', '"a"')).toEqual({ ok: true, value: 'a' });
    expect(parseDraft('int', 'a').ok).toBe(false);
    // `true` in an int field is not blocked by the app - the server rejects it (guide 6.3)
    expect(parseDraft('int', 'true')).toEqual({ ok: true, value: true });
  });

  it('float accepts decimals', () => {
    expect(parseDraft('float', '0.006')).toEqual({ ok: true, value: 0.006 });
    expect(parseDraft('float', 'x').ok).toBe(false);
  });

  it('dict / list JSON errors block', () => {
    expect(parseDraft('dict', '{"KOSPI":"069500"}')).toEqual({ ok: true, value: { KOSPI: '069500' } });
    expect(parseDraft('dict', '{KOSPI:1}').ok).toBe(false);
    expect(parseDraft('dict', '[1]').ok).toBe(false);
    expect(parseDraft('list', '[60,120]')).toEqual({ ok: true, value: [60, 120] });
    expect(parseDraft('list', '{"a":1}').ok).toBe(false);
  });

  it('str rejects quotes / semicolons / backticks', () => {
    expect(parseDraft('str', 'shadow')).toEqual({ ok: true, value: 'shadow' });
    expect(parseDraft('str', 'a;b').ok).toBe(false);
    expect(parseDraft('str', 'a"b').ok).toBe(false);
    expect(parseDraft('str', '`x`').ok).toBe(false);
  });

  it('only changed keys go into set; input errors are reported separately', () => {
    const items = [
      k('ENABLE_PROFIT_LOCK', 'bool', true),
      k('PROFIT_LOCK_GIVEBACK_PCT', 'float', 0.004),
      k('MARKET_REGIME_MA_FAST', 'int', 5),
      k('MARKET_REGIME_ETF', 'dict', { KOSPI: '069500' }),
      k('EDGE_AI_MODE', 'str', 'gate'),
      { ...k('EDGE_AI_DIR', 'str', '/x'), editable: false },
    ];
    const drafts = {
      ENABLE_PROFIT_LOCK: false,
      PROFIT_LOCK_GIVEBACK_PCT: '0.004', // unchanged
      MARKET_REGIME_MA_FAST: 'a', // blocked
      MARKET_REGIME_ETF: '{"KOSPI": "069500"}', // same value, different spacing
      EDGE_AI_MODE: 'shadow',
      EDGE_AI_DIR: '/y', // read-only, ignored
    };
    const c = collectChanges(items, drafts);
    expect(c.changes).toEqual({ ENABLE_PROFIT_LOCK: false, EDGE_AI_MODE: 'shadow' });
    expect(Object.keys(c.errors)).toEqual(['MARKET_REGIME_MA_FAST']);
    expect(setArgs(c.changes)).toEqual(['ENABLE_PROFIT_LOCK=false', 'EDGE_AI_MODE="shadow"']);
  });

  it('going back to the saved value is not a change; override counts as the saved value', () => {
    const it = k('X', 'int', 5, { has_override: true, override: 7 });
    expect(collectChanges([it], { X: '7' }).changes).toEqual({});
    expect(collectChanges([it], { X: '5' }).changes).toEqual({ X: 5 });
  });

  it('percent hint', () => {
    expect(pctHint('PROFIT_LOCK_GIVEBACK_PCT', 0.004)).toBe('= 0.40%');
    expect(pctHint('MAX_OPEN_POSITIONS', 2)).toBe('');
    // [2026-11-16] percent-unit keys are not multiplied (0.5 = 0.5 %, -0.4 = -0.4 %)
    expect(pctHint('GC_VOLATILITY_MIN_ATR_1MIN_PCT', 0.5)).toBe('= 0.5%');
    expect(pctHint('HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MIN_PCT', -0.4)).toBe('= -0.4%');
    expect(pctHint('TRIPLE_CHASE_FROM_CROSS_MAX_PCT', 0.5)).toBe('= 0.5%');
    expect(pctHint('HARD_STOP_LOSS_PCT', 0.017)).toBe('= 1.70%');
    // [2026-12-25] (user: "3.5 (350.00%)") percent keys the list missed
    expect(pctHint('EDGE_ADAPTIVE_SL_MAX_PCT', 3.5)).toBe('= 3.5%');
    expect(pctHint('RULE_ADAPTIVE_TP_SURGE_1_PCT', 3)).toBe('= 3%');
    expect(pctHint('VWAP_ADAPTIVE_SL_MIN_PCT', 0.73)).toBe('= 0.73%');
    expect(pctHint('EDGE_PAPER_EXIT_TP_PCT', 6)).toBe('= 6%');
    expect(pctHint('EDGE_EXIT_SL_PCT', 2)).toBe('= 2%');
    expect(pctHint('EDGE_CRASH_OPEN_SL_PCT', 1.5)).toBe('= 1.5%');
    expect(pctHint('EDGE_MAX_TICK_PCT', 0.16)).toBe('= 0.16%');
    expect(pctHint('RULE_SELECT_MAX_TICK_PCT', 0.13)).toBe('= 0.13%');
    expect(pctHint('TICK_COST_SHADOW_MAX_PCT', 0.105)).toBe('= 0.105%');
    expect(pctHint('MARKET_REGIME_RS_BYPASS_PCT', 0.5)).toBe('= 0.5%');
    expect(pctHint('SWING_TP_PCT', 10)).toBe('= 10%');
    // ratio keys of the same families stay x 100
    expect(pctHint('EDGE_TP_PCT', 0.02)).toBe('= 2.00%');
    expect(pctHint('MAX_BUY_RISE_SHADOW_PCT', 0.1)).toBe('= 10.00%');
    expect(pctHint('AUTO_SELL_STOP_NET_PCT', 0.02)).toBe('= 2.00%');
  });

  it('history text', () => {
    expect(historyText({ ts: '', by: '', action: 'set', changes: { ENABLE_PROFIT_LOCK: { from: true, to: false } } })).toBe('ENABLE_PROFIT_LOCK true->false');
    expect(historyText({ ts: '', by: '', action: 'watchlist', changes: { codes: ['1', '2'], backup: null } })).toBe('2종목, backup=null');
  });
});

describe('watchlist rows', () => {
  it('code must be 6 digits, name without , ; quotes, no duplicates', () => {
    const c = checkWatchRows([
      { code: '005930', name: '삼성전자' },
      { code: '5930', name: '' },
      { code: '000660', name: 'SK,하이닉스' },
      { code: '005930', name: 'dup' },
    ]);
    expect(Object.keys(c.rows).map(Number)).toEqual([1, 2, 3]);
    expect(c.list).toBeUndefined();
  });
  it('more than 100 rows is a list error', () => {
    const rows = Array.from({ length: 101 }, (_, i) => ({ code: String(100000 + i), name: '' }));
    expect(checkWatchRows(rows).list).toContain('100');
  });
  it('stdin body: one code,name per line, name optional', () => {
    expect(watchlistStdin([{ code: '005930', name: '삼성전자' }, { code: '000660', name: '' }])).toBe('005930,삼성전자\n000660\n');
  });
});

describe('R016Client (mocked SSH exec)', () => {
  const cfg = () => ({ remoteRoot: '/data/srv/autobot', pythonPath: '~/venv/bin/python', by: 'autoboth@hjcho' });

  it('sends the quoted command, timeout and stdin', async () => {
    const exec = vi.fn(async () => ({ out: j({ ok: true, count: 2, backup: 'b', path: 'p' }), err: '', code: 0 }));
    const c = new R016Client(exec, cfg);
    const r = await c.run(['watchlist', 'set', '--stdin'], { stdin: '005930,삼성전자\n000660\n' });
    expect(r.ok).toBe(true);
    expect(exec).toHaveBeenCalledWith(
      `cd '/data/srv/autobot/real_trading_bot/AutoBot' && R016_BY='autoboth@hjcho' ~/'venv/bin/python' live_trading/r016_control.py 'watchlist' 'set' '--stdin'`,
      30000,
      '005930,삼성전자\n000660\n',
      false, // [2026-12-13] fromCall: only reads with a deadline time the SSH channel wait
    );
  });

  it('(connection pinning) a write queued across a session change is not sent; a read is; an explicit pin; the stop is always sent', async () => {
    let release: (() => void) | null = null;
    let sess = 's1';
    const exec = vi.fn(async (cmd: string) => {
      if (cmd.includes("'history'")) await new Promise<void>((res) => (release = res));
      return { out: j({ ok: true }), err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    c.session = () => sess;
    const first = c.run(['history']);
    const write = c.run(['set', 'X', '1']);           // pinned to s1 at the call
    const read = c.run(['get', 'X']);                 // a read: not pinned
    const stop = c.run(['stop']);                     // the r003 stop: not pinned
    await Promise.resolve();
    sess = 's2';                                      // reconnect while the write waits in the queue
    release!();
    await first;
    const w = await write;
    expect(w.ok).toBe(false);
    expect(w.error).toBe(SESSION_CHANGED);
    expect((await read).ok).toBe(true);
    expect((await stop).ok).toBe(true);
    const sent = exec.mock.calls.map((a) => String(a[0]));
    expect(sent.some((x) => x.includes("'set'"))).toBe(false);
    expect(sent.some((x) => x.includes("'stop'"))).toBe(true);
    // an explicit pin: the connection decided on before (a dialog), not the one at the call
    expect((await c.run(['reset'], { pin: 's1' })).error).toBe(SESSION_CHANGED);
    expect((await c.run(['reset'], { pin: 's2' })).ok).toBe(true);
    expect(isR016Read(['watchlist', 'get'])).toBe(true);
    expect(isR016Read(['watchlist', 'set', '--stdin'])).toBe(false);
    expect(isR016Read(['collector', 'restart'])).toBe(false);
  });

  it('(Codex 39th re-review) the same local paths with a new connect number: a queued write is refused, a new one is sent; the place stays', async () => {
    let release: (() => void) | null = null;
    let gen = 1;
    const exec = vi.fn(async (cmd: string) => {
      if (cmd.includes("'history'")) await new Promise<void>((res) => (release = res));
      return { out: j({ ok: true }), err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    c.session = () => `${gen}|P`;
    c.place = () => 'P';
    const first = c.run(['history']);
    const write = c.run(['set', 'X', '1']);
    await Promise.resolve();
    const place = c.placeId();
    gen = 2; // disconnect + reconnect on the same paths
    release!();
    await first;
    expect((await write).error).toBe(SESSION_CHANGED);
    expect(c.placeId()).toBe(place);
    expect((await c.run(['set', 'X', '2'])).ok).toBe(true);
    const sent = exec.mock.calls.map((a) => String(a[0]));
    expect(sent.filter((x) => x.includes("'set'")).length).toBe(1);
  });

  it('(Codex 41st re-review) writeBlock: a pinned write decided after the block is refused; reads and stop still go', async () => {
    const exec = vi.fn(async () => ({ out: j({ ok: true }), err: '', code: 0 }));
    const c = new R016Client(exec, cfg);
    let stale = false;
    c.session = () => 's1' + (stale ? '|stale' : '');
    c.writeBlock = () => (stale ? 'STALE' : null);
    stale = true; // SSH settings saved while connected: the same (stale) id is pinned at the call
    const w = await c.run(['set', 'X', '1']);
    expect(w.ok).toBe(false);
    expect(w.error).toBe('STALE');
    expect((await c.run(['get', 'X'])).ok).toBe(true);
    expect((await c.run(['stop'])).ok).toBe(true);
    const sent = exec.mock.calls.map((a) => String((a as unknown[])[0]));
    expect(sent.some((x) => x.includes("'set'"))).toBe(false);
    stale = false; // reconnected to the new target
    expect((await c.run(['set', 'X', '1'])).ok).toBe(true);
  });

  it('runs calls one at a time (serial queue)', async () => {
    let active = 0;
    let maxActive = 0;
    const order: string[] = [];
    const exec = vi.fn(async (cmd: string) => {
      active++;
      maxActive = Math.max(maxActive, active);
      await new Promise((r) => setTimeout(r, 10));
      order.push(cmd.split(' ').slice(-1)[0]);
      active--;
      return { out: '{"ok": true}', err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    await Promise.all([c.run(['status']), c.run(['history']), c.run(['schema'])]);
    expect(maxActive).toBe(1);
    expect(order).toEqual(["'status'", "'history'", "'schema'"]);
  });

  it('a failed call does not block the queue; unsafe args never reach exec', async () => {
    const exec = vi
      .fn()
      .mockRejectedValueOnce(new Error('원격 명령 시간 초과 (30s)'))
      .mockResolvedValueOnce({ out: '{"ok": true}', err: '', code: 0 });
    const c = new R016Client(exec, cfg);
    await expect(c.run(['status'])).rejects.toThrow('시간 초과');
    expect((await c.run(['status'])).ok).toBe(true);
    const bad = await c.run(['set', 'X="a;b"']);
    expect(bad.ok).toBe(false);
    expect(exec).toHaveBeenCalledTimes(2);
  });

  it('rc 2 rejection is returned, not retried', async () => {
    const exec = vi.fn(async () => ({ out: j({ ok: false, accepted: {}, rejected: { X: 'unknown key' } }), err: '', code: 2 }));
    const c = new R016Client(exec, cfg);
    const r = await c.run(['set', 'X=1']);
    expect(r.ok).toBe(false);
    expect(r.rc).toBe(2);
    expect(exec).toHaveBeenCalledTimes(1);
  });
});

describe('server code folder and status poll interval (2026-11-07)', () => {
  it('builds the monorepo server folder from the remote root', () => {
    expect(serverCodeDir('/data/srv/autobot')).toBe('/data/srv/autobot/real_trading_bot/AutoBot');
    expect(serverCodeDir('/data/srv/autobot//')).toBe('/data/srv/autobot/real_trading_bot/AutoBot');
    expect(buildR016Command('/data/srv/autobot/', 'py', 'me', ['status'])).toContain("cd '/data/srv/autobot/real_trading_bot/AutoBot' && ");
  });

  it('polls status every 30 s by default, never below 15 s, 120 s when hidden', () => {
    expect(statusPollMs(undefined, true)).toBe(30000);
    expect(statusPollMs(0, true)).toBe(30000);
    expect(statusPollMs(Number.NaN, true)).toBe(30000);
    expect(statusPollMs(5, true)).toBe(15000);
    expect(statusPollMs(45, true)).toBe(45000);
    expect(statusPollMs(30, false)).toBe(120000);
    expect(statusPollMs(300, false)).toBe(300000);
  });
});

describe('chart reuse windows (2026-11-07)', () => {
  it('formats KST regardless of the PC time zone', () => {
    expect(kstNowIso(Date.UTC(2026, 10, 9, 0, 30, 5))).toBe('2026-11-09T09:30:05');
  });
  it('reuses quotes 8 s in market hours and 5 min outside', () => {
    expect(quoteCacheMs('2026-11-09T09:30:05')).toBe(CHART_CACHE_MS.quoteLive);
    expect(quoteCacheMs('2026-11-09T15:31:00')).toBe(CHART_CACHE_MS.quoteNxt); // NXT after-market
    expect(quoteCacheMs('2026-11-09T08:27:00')).toBe(CHART_CACHE_MS.quoteNxt); // NXT pre-market
    expect(quoteCacheMs('2026-11-09T20:00:00')).toBe(CHART_CACHE_MS.quoteIdle);
    expect(quoteCacheMs('2026-11-09T07:59:00')).toBe(CHART_CACHE_MS.quoteIdle);
    expect(quoteCacheMs('2026-11-08T10:00:00')).toBe(CHART_CACHE_MS.quoteIdle); // Sunday
  });
});

describe('NXT session setting', () => {
  // real output of `r016_control.py get ENABLE_NXT_SESSION` (2026-11-07, r003 stopped)
  const out = {
    values: { ENABLE_NXT_SESSION: { base: true, override: null, has_override: false, effective: true, running: null, pending: false } },
    unknown: [],
    applied_state_known: false,
  };

  it('parses r016 get', () => {
    expect(parseNxt(out)).toEqual({ effective: true, running: null, base: true, has_override: false, pending: false });
    expect(parseNxt({ values: {} })).toBeNull();
    expect(parseNxt(null)).toBeNull();
    expect(parseNxt({ values: { ENABLE_NXT_SESSION: { effective: 'yes' } } })).toBeNull();
  });

  it('auto funnel start follows the running value, then the stored one', () => {
    const n = parseNxt(out)!;
    expect(resolveSessionOpen(true, '09:00', n)).toBe('08:00');
    expect(resolveSessionOpen(true, '09:00', { ...n, effective: false })).toBe('09:00');
    // running r003 still uses NXT although the stored value is off (restart pending)
    expect(resolveSessionOpen(true, '09:00', { ...n, effective: false, running: true, pending: true })).toBe('08:00');
  });

  it('manual time when auto is off or the server value is unknown', () => {
    const n = parseNxt(out)!;
    expect(resolveSessionOpen(false, '09:10', n)).toBe('09:10');
    expect(resolveSessionOpen(true, '09:10', undefined)).toBe('09:10');
    expect(resolveSessionOpen(false, 'abc', n)).toBe('09:00');
  });
});

describe('dayRollTarget (host date check)', () => {
  it('a live day follows the host date', () => {
    expect(dayRollTarget('20261111', '20261112', '20261111', true)).toBe('20261112');
    expect(dayRollTarget(undefined, '20261112', '20261111', true)).toBe('20261112');
    expect(dayRollTarget('20261112', '20261112', '20261112', true)).toBeNull();
  });

  it('a day loaded once follows only when it was today until now', () => {
    expect(dayRollTarget('20261111', '20261112', '20261111', false)).toBe('20261112');
    // a past day picked by the user stays, also across midnight
    expect(dayRollTarget('20261111', '20261112', '20261105', false)).toBeNull();
    expect(dayRollTarget('20261112', '20261112', '20261111', false)).toBeNull();
    expect(dayRollTarget(undefined, '20261112', '20261111', false)).toBeNull();
  });

  it('a malformed host date changes nothing', () => {
    expect(dayRollTarget('20261111', '', '20261111', true)).toBeNull();
  });
});

describe('NXT-only hours', () => {
  it('weekdays 08:00-09:00 and 15:30-20:00', () => {
    expect(isNxtOnlyHours('2026-11-12T07:59:00')).toBe(false);
    expect(isNxtOnlyHours('2026-11-12T08:00:00')).toBe(true);
    expect(isNxtOnlyHours('2026-11-12T08:59:00')).toBe(true);
    expect(isNxtOnlyHours('2026-11-12T09:00:00')).toBe(false); // KRX open: isMarketHours
    expect(isMarketHours('2026-11-12T09:00:00')).toBe(true);
    expect(isNxtOnlyHours('2026-11-12T15:30:00')).toBe(true);
    expect(isNxtOnlyHours('2026-11-12T20:00:00')).toBe(false);
    expect(isNxtOnlyHours('2026-11-14T08:30:00')).toBe(false); // Saturday
    expect(isNxtOnlyHours(undefined)).toBe(false);
  });
});

// [2026-11-16] 수집기 tab helpers
describe('tick collector helpers', () => {
  it('parseTickCodes pads, upper-cases, dedups and reports bad tokens', () => {
    expect(parseTickCodes('005930, 660;7660\n005930 0001a0 1234567 x-1')).toEqual({ codes: ['005930', '000660', '007660', '0001A0'], bad: ['1234567', 'x-1'] });
    expect(parseTickCodes('  ')).toEqual({ codes: [], bad: [] });
  });
  it('fmtBytes', () => {
    expect([fmtBytes(512), fmtBytes(2048), fmtBytes(79361919), fmtBytes(5.2 * 1024 ** 3), fmtBytes(null)]).toEqual(['512 B', '2 KB', '76 MB', '5.2 GB', '-']);
  });
});

describe('dailyLossGauge', () => {
  it('computes levels and effective PnL with/without unrealized loss', async () => {
    const { dailyLossGauge } = await import('../src/shared/control');
    expect(dailyLossGauge({ realizedKrw: -50_000, unrealizedKrw: 0, includeUnrealized: true, limitKrw: 100_000, enabled: false }).level).toBe('off');
    expect(dailyLossGauge({ realizedKrw: 10_000, unrealizedKrw: -20_000, includeUnrealized: false, limitKrw: 100_000, enabled: true })).toMatchObject({ effectivePnlKrw: 10_000, lossUsedKrw: 0, level: 'ok' });
    expect(dailyLossGauge({ realizedKrw: -40_000, unrealizedKrw: -25_000, includeUnrealized: true, limitKrw: 100_000, enabled: true })).toMatchObject({ lossUsedKrw: 65_000, pct: 65, level: 'warn' });
    expect(dailyLossGauge({ realizedKrw: -90_000, unrealizedKrw: 0, includeUnrealized: true, limitKrw: 100_000, enabled: true }).level).toBe('danger');
    expect(dailyLossGauge({ realizedKrw: -110_000, unrealizedKrw: 0, includeUnrealized: true, limitKrw: 100_000, enabled: true })).toMatchObject({ ratio: 1, remainingKrw: 0, level: 'breached' });
  });
});

// [2026-12-25] AutoBotH tests the AutoBotHtsH copy does not have (kept when the method screens were synced)
describe('value editor', () => {
  const k = (key: string, type: SchemaKey['type'], base: unknown, extra: Partial<SchemaKey> = {}): SchemaKey => ({
    key,
    type,
    base,
    override: null,
    has_override: false,
    pending: false,
    ...extra,
  });

  it('widget draft per type', () => {
    expect(initialDraft(k('ENABLE_X', 'bool', true))).toBe(true);
    expect(initialDraft(k('N', 'int', 3))).toBe('3');
    expect(initialDraft(k('D', 'dict', { a: 'b' }))).toBe('{"a":"b"}');
    expect(initialDraft(k('S', 'str', 'gate', { has_override: true, override: 'shadow' }))).toBe('shadow');
  });

  it('int rejects fractions and non-numbers, passes other JSON to the server', () => {
    expect(parseDraft('int', '2')).toEqual({ ok: true, value: 2 });
    expect(parseDraft('int', '1.5').ok).toBe(false);
    expect(parseDraft('int', '2.0').ok).toBe(false);
    expect(parseDraft('int', '"a"')).toEqual({ ok: true, value: 'a' });
    expect(parseDraft('int', 'a').ok).toBe(false);
    // `true` in an int field is not blocked by the app - the server rejects it (guide 6.3)
    expect(parseDraft('int', 'true')).toEqual({ ok: true, value: true });
  });

  it('float accepts decimals', () => {
    expect(parseDraft('float', '0.006')).toEqual({ ok: true, value: 0.006 });
    expect(parseDraft('float', 'x').ok).toBe(false);
  });

  it('dict / list JSON errors block', () => {
    expect(parseDraft('dict', '{"KOSPI":"069500"}')).toEqual({ ok: true, value: { KOSPI: '069500' } });
    expect(parseDraft('dict', '{KOSPI:1}').ok).toBe(false);
    expect(parseDraft('dict', '[1]').ok).toBe(false);
    expect(parseDraft('list', '[60,120]')).toEqual({ ok: true, value: [60, 120] });
    expect(parseDraft('list', '{"a":1}').ok).toBe(false);
  });

  it('str rejects quotes / semicolons / backticks', () => {
    expect(parseDraft('str', 'shadow')).toEqual({ ok: true, value: 'shadow' });
    expect(parseDraft('str', 'a;b').ok).toBe(false);
    expect(parseDraft('str', 'a"b').ok).toBe(false);
    expect(parseDraft('str', '`x`').ok).toBe(false);
  });

  it('only changed keys go into set; input errors are reported separately', () => {
    const items = [
      k('ENABLE_PROFIT_LOCK', 'bool', true),
      k('PROFIT_LOCK_GIVEBACK_PCT', 'float', 0.004),
      k('MARKET_REGIME_MA_FAST', 'int', 5),
      k('MARKET_REGIME_ETF', 'dict', { KOSPI: '069500' }),
      k('EDGE_AI_MODE', 'str', 'gate'),
      { ...k('EDGE_AI_DIR', 'str', '/x'), editable: false },
    ];
    const drafts = {
      ENABLE_PROFIT_LOCK: false,
      PROFIT_LOCK_GIVEBACK_PCT: '0.004', // unchanged
      MARKET_REGIME_MA_FAST: 'a', // blocked
      MARKET_REGIME_ETF: '{"KOSPI": "069500"}', // same value, different spacing
      EDGE_AI_MODE: 'shadow',
      EDGE_AI_DIR: '/y', // read-only, ignored
    };
    const c = collectChanges(items, drafts);
    expect(c.changes).toEqual({ ENABLE_PROFIT_LOCK: false, EDGE_AI_MODE: 'shadow' });
    expect(Object.keys(c.errors)).toEqual(['MARKET_REGIME_MA_FAST']);
    expect(setArgs(c.changes)).toEqual(['ENABLE_PROFIT_LOCK=false', 'EDGE_AI_MODE="shadow"']);
  });

  it('going back to the saved value is not a change; override counts as the saved value', () => {
    const it = k('X', 'int', 5, { has_override: true, override: 7 });
    expect(collectChanges([it], { X: '7' }).changes).toEqual({});
    expect(collectChanges([it], { X: '5' }).changes).toEqual({ X: 5 });
  });

  it('percent hint', () => {
    expect(pctHint('PROFIT_LOCK_GIVEBACK_PCT', 0.004)).toBe('= 0.40%');
    expect(pctHint('MAX_OPEN_POSITIONS', 2)).toBe('');
    // [2026-11-16] percent-unit keys are not multiplied (0.5 = 0.5 %, -0.4 = -0.4 %)
    expect(pctHint('GC_VOLATILITY_MIN_ATR_1MIN_PCT', 0.5)).toBe('= 0.5%');
    expect(pctHint('HYBRID_1MIN_TRIGGER_CANDLE_GAIN_MIN_PCT', -0.4)).toBe('= -0.4%');
    expect(pctHint('TRIPLE_CHASE_FROM_CROSS_MAX_PCT', 0.5)).toBe('= 0.5%');
    expect(pctHint('HARD_STOP_LOSS_PCT', 0.017)).toBe('= 1.70%');
  });

  it('history text', () => {
    expect(historyText({ ts: '', by: '', action: 'set', changes: { ENABLE_PROFIT_LOCK: { from: true, to: false } } })).toBe('ENABLE_PROFIT_LOCK true->false');
    expect(historyText({ ts: '', by: '', action: 'watchlist', changes: { codes: ['1', '2'], backup: null } })).toBe('2종목, backup=null');
  });
});

describe('R016Client (mocked SSH exec)', () => {
  const cfg = () => ({ remoteRoot: '/data/srv/autobot', pythonPath: '~/venv/bin/python', by: 'autoboth@hjcho' });

  it('sends the quoted command, timeout and stdin', async () => {
    const exec = vi.fn(async () => ({ out: j({ ok: true, count: 2, backup: 'b', path: 'p' }), err: '', code: 0 }));
    const c = new R016Client(exec, cfg);
    const r = await c.run(['watchlist', 'set', '--stdin'], { stdin: '005930,삼성전자\n000660\n' });
    expect(r.ok).toBe(true);
    expect(exec).toHaveBeenCalledWith(
      `cd '/data/srv/autobot/real_trading_bot/AutoBot' && R016_BY='autoboth@hjcho' ~/'venv/bin/python' live_trading/r016_control.py 'watchlist' 'set' '--stdin'`,
      30000,
      '005930,삼성전자\n000660\n',
      false, // [2026-12-13] fromCall: only reads with a deadline time the SSH channel wait
    );
  });

  it('a guard is asked when the call is started (after its wait in the queue), and a refused call runs nothing', async () => {
    let release: (() => void) | null = null;
    const exec = vi.fn(async (cmd: string) => {
      if (cmd.includes("'status'")) await new Promise<void>((res) => (release = res));
      return { out: j({ ok: true }), err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    let moved = false;
    const first = c.run(['status']);
    const second = c.run(['targets', 'apply'], { guard: () => (moved ? '연결이 바뀌었습니다' : null) });
    await Promise.resolve();
    moved = true; // the connection changes while the write waits behind the first call
    release!();
    await first;
    const r = await second;
    expect(r.ok).toBe(false);
    expect(r.error).toBe('연결이 바뀌었습니다');
    expect(exec).toHaveBeenCalledTimes(1); // the write was never handed to the session
    moved = false;
    expect((await c.run(['targets', 'get'], { guard: () => null })).ok).toBe(true);
    expect(exec).toHaveBeenCalledTimes(2);
  });

  it('(connection pinning) a write queued across a session change is not sent; a read is; an explicit pin; the stop is always sent', async () => {
    let release: (() => void) | null = null;
    let sess = 's1';
    const exec = vi.fn(async (cmd: string) => {
      if (cmd.includes("'history'")) await new Promise<void>((res) => (release = res));
      return { out: j({ ok: true }), err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    c.session = () => sess;
    const first = c.run(['history']);
    const write = c.run(['set', 'X', '1']);           // pinned to s1 at the call
    const read = c.run(['get', 'X']);                 // a read: not pinned
    const stop = c.run(['stop']);                     // the r003 stop: not pinned
    await Promise.resolve();
    sess = 's2';                                      // reconnect while the write waits in the queue
    release!();
    await first;
    const w = await write;
    expect(w.ok).toBe(false);
    expect(w.error).toBe(SESSION_CHANGED);
    expect((await read).ok).toBe(true);
    expect((await stop).ok).toBe(true);
    const sent = exec.mock.calls.map((a) => String(a[0]));
    expect(sent.some((x) => x.includes("'set'"))).toBe(false);
    expect(sent.some((x) => x.includes("'stop'"))).toBe(true);
    // an explicit pin: the connection decided on before (a dialog), not the one at the call
    expect((await c.run(['reset'], { pin: 's1' })).error).toBe(SESSION_CHANGED);
    expect((await c.run(['reset'], { pin: 's2' })).ok).toBe(true);
    expect(isR016Read(['watchlist', 'get'])).toBe(true);
    expect(isR016Read(['watchlist', 'set', '--stdin'])).toBe(false);
    expect(isR016Read(['collector', 'restart'])).toBe(false);
  });

  it('(Codex 39th re-review) the same local paths with a new connect number: a queued write is refused, a new one is sent; the place stays', async () => {
    let release: (() => void) | null = null;
    let gen = 1;
    const exec = vi.fn(async (cmd: string) => {
      if (cmd.includes("'history'")) await new Promise<void>((res) => (release = res));
      return { out: j({ ok: true }), err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    c.session = () => `${gen}|P`;
    c.place = () => 'P';
    const first = c.run(['history']);
    const write = c.run(['set', 'X', '1']);
    await Promise.resolve();
    const place = c.placeId();
    gen = 2; // disconnect + reconnect on the same paths
    release!();
    await first;
    expect((await write).error).toBe(SESSION_CHANGED);
    expect(c.placeId()).toBe(place);
    expect((await c.run(['set', 'X', '2'])).ok).toBe(true);
    const sent = exec.mock.calls.map((a) => String(a[0]));
    expect(sent.filter((x) => x.includes("'set'")).length).toBe(1);
  });

  it('runs calls one at a time (serial queue)', async () => {
    let active = 0;
    let maxActive = 0;
    const order: string[] = [];
    const exec = vi.fn(async (cmd: string) => {
      active++;
      maxActive = Math.max(maxActive, active);
      await new Promise((r) => setTimeout(r, 10));
      order.push(cmd.split(' ').slice(-1)[0]);
      active--;
      return { out: '{"ok": true}', err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    await Promise.all([c.run(['status']), c.run(['history']), c.run(['schema'])]);
    expect(maxActive).toBe(1);
    expect(order).toEqual(["'status'", "'history'", "'schema'"]);
  });

  // [2026-12-01] (user 2026-12-01: a 매매 방식 switch took ~20 s) a `set` never waits behind a slow market-data read
  it('market-data reads (bars / quote) have their own queue: a set runs while a bars call is still running', async () => {
    let releaseBars: (() => void) | null = null;
    const order: string[] = [];
    const exec = vi.fn(async (cmd: string) => {
      const verb = cmd.split('r016_control.py ')[1].split(' ')[0];
      if (verb === "'bars'") await new Promise<void>((res) => (releaseBars = res));
      order.push(verb);
      return { out: '{"ok": true}', err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    const bars = c.run(['bars', '--code', '005930']);
    const quote = c.run(['quote', '--code', '005930']);
    expect(c.busy).toBe(false); // market-data reads do not hold the status poll back
    await c.run(['set', 'X=1']);
    await c.run(['get', 'X']);
    expect(order).toEqual(["'set'", "'get'"]); // both done while bars still runs
    releaseBars!();
    await bars;
    await quote;
    expect(order).toEqual(["'set'", "'get'", "'bars'", "'quote'"]); // quote waited for bars (serial within its lane)
  });

  // [2026-12-01] (user 2026-12-01: switches pressed one after another) the next set does not wait behind the re-reads of the last
  it('background lane (bg()): read-only re-reads beside the control lane; a write sent there stays in the control lane', async () => {
    const hold: Record<string, () => void> = {};
    const order: string[] = [];
    const exec = vi.fn(async (cmd: string) => {
      const verb = cmd.split('r016_control.py ')[1].split(' ')[0].replace(/'/g, '');
      if (verb === 'conditions' || verb === 'unset') await new Promise<void>((res) => (hold[verb] = res));
      order.push(verb);
      return { out: '{"ok": true}', err: '', code: 0 };
    });
    const c = new R016Client(exec, cfg);
    const cond = c.bg().run(['conditions']);
    const status = c.bg().run(['status']);
    expect(c.busy).toBe(false);
    await c.run(['set', 'X=1']);
    await c.run(['get', 'X']);
    expect(order).toEqual(['set', 'get']); // the control lane went ahead while conditions still ran
    const write = c.bg().run(['unset', 'X']); // not a read: goes to the control lane
    expect(c.busy).toBe(true);
    await Promise.resolve();
    await Promise.resolve();
    hold.unset!();
    await write;
    hold.conditions!();
    await cond;
    await status;
    expect(order).toEqual(['set', 'get', 'unset', 'conditions', 'status']); // status waited for conditions (serial in its lane)
  });

  it('a failed call does not block the queue; unsafe args never reach exec', async () => {
    const exec = vi
      .fn()
      .mockRejectedValueOnce(new Error('원격 명령 시간 초과 (30s)'))
      .mockResolvedValueOnce({ out: '{"ok": true}', err: '', code: 0 });
    const c = new R016Client(exec, cfg);
    await expect(c.run(['status'])).rejects.toThrow('시간 초과');
    expect((await c.run(['status'])).ok).toBe(true);
    const bad = await c.run(['set', 'X="a;b"']);
    expect(bad.ok).toBe(false);
    expect(exec).toHaveBeenCalledTimes(2);
  });

  it('rc 2 rejection is returned, not retried', async () => {
    const exec = vi.fn(async () => ({ out: j({ ok: false, accepted: {}, rejected: { X: 'unknown key' } }), err: '', code: 2 }));
    const c = new R016Client(exec, cfg);
    const r = await c.run(['set', 'X=1']);
    expect(r.ok).toBe(false);
    expect(r.rc).toBe(2);
    expect(exec).toHaveBeenCalledTimes(1);
  });
});

// [2026-12-01] (user 2026-12-01: 수집기 탭) the collector's reasons in Korean
describe('collectorReasonKo', () => {
  it('collector_window reasons and the start refusal', () => {
    expect(collectorReasonKo('weekend')).toBe('주말');
    expect(collectorReasonKo('closed day (r014 calendar)')).toBe('휴장일');
    expect(collectorReasonKo('outside the collection window (09:00 -15 min ~ 15:30, NXT 08:00 -5 min ~ 20:00)')).toBe('수집 시간 밖 (09:00 15분 전 ~ 15:30, NXT 08:00 5분 전 ~ 20:00)');
    expect(collectorReasonKo('not started: weekend (--force to start anyway)')).toBe('주말');
    expect(collectorReasonKo('host role is standby - the other host collects ticks (KIS websocket: one session per appkey)')).toContain('standby');
    expect(collectorReasonKo('g011 tick collector is not running')).toBe('틱 수집기가 실행 중이 아닙니다');
    expect(collectorReasonKo('SSH 연결 실패')).toBe('SSH 연결 실패');
    expect(collectorReasonKo(undefined)).toBe('');
  });
});
