/*
 * Update log
 * - [2026-12-29] type=fix owner=claude - the rows of live_fill/ are merged with the after-close copy (filled/) too: a hole filled later was not drawn
 * - [2026-12-29] type=feat owner=claude - (user: 15:30 이후가 모든 차트에) bars() / nxtBars() say whether executions are missing (holes) and
 *   nxtBars() its generation - for the chart window (prices.ts windowTickBars)
 * - [2026-12-29] type=feat owner=claude - (user: tick charts of NXT symbols ended at 15:30) nxtBars(): the pre / after market prints g011
 *   writes to ticks/<date>/nxt/<code>.csv, as bars of their own (each NXT session is counted apart from the other, like r022 does for
 *   the after-market); regular-session NXT prints are left out. holes = executions are missing inside a session
 * - [2026-12-24] type=perf - (user 2026-12-24: tick charts were slow to appear) The bot's N-tick bars built in the app: each g011
 *   tick file (runtime/data/ticks/<date>/<code>.csv) is read by byte offset (only the bytes appended since the last read, complete
 *   lines only) into r009 builders (shared/r009Ticks.ts) - one per tick size asked for, all fed from the same read. Replaces the
 *   r016 `bars --kind tick` call of the chart window (Python start ~1 s + the market-data lane queue) and the first-print-N cut of
 *   the timeline. warm() keeps the builders of every collected code of a day current in the background, so a symbol switch is
 *   answered from memory. A file that shrank, changed under the bytes already read (tail fingerprint) or comes from another host
 *   connection is built again from the first print with a new generation (the chart window then reloads the whole day).
 *   Past days of the remote host are read once from the local download cache (PriceFileCache).
 * - [2026-12-24] type=fix - (agy review 1) builders per file are evicted least recently used and the background keeps at most
 *   WARM_SIZES_MAX sizes (6 hot sizes + a 1-tick chart re-read whole files every cycle); warm() runs only while a tick chart asked
 *   within HOT_MS (no SFTP polling for nobody); a reset() / another host connection during a read stops that read before it stores
 *   anything (resetGen + the host key taken at its start); stat() null is checked against the folder listing (a transient SFTP /
 *   I/O error is an error - the chart window falls back to r016 - not "no tick file" for 5 minutes); a failed calendar read is kept
 *   30 s only and the calendar is per host connection / root
 * - [2026-12-24] type=fix - (agy re-review) the reset generation / host key are taken when the request is queued (a request
 *   waiting behind a read that a reset ended no longer runs as a new one beside a newer request); stat() null is checked by opening
 *   the file (1 byte): only ENOENT / SFTP 2 is "no tick file" - LocalHost.readdir drops entries it cannot stat, so a listing could
 *   not tell a transient local error from a missing file
 * - [2026-12-28] type=feat - (user: 빈 틱 채우기) a day's file with the holes filled after the close (AutoBot g075,
 *   ticks/<date>/filled/<code>.csv, a full copy) is read instead of the collected one when it exists (looked for once a minute)
 * - [2026-12-29] type=feat owner=claude - (user: holes of today filled when the chart is looked at) the rows of ticks/<date>/live_fill/
 *   <code>.csv (AutoBot g075 --live) are merged with the growing collected file (shared/tickFill.ts); another version of that file =
 *   the bars are built again from the first print. recheck() = look for it now (prices.ts, after a fill)
 */

import type { FileHost } from './host';
import type { PriceFileCache } from './priceCache';
import type { Bar } from '../shared/price';
import { FillMerge, liveFillPath } from '../shared/tickFill';
import { R009Builder, parseCalendar, parseR009Line, r009Cols, r009Frame, regularHms, type R009Cols, type RegularHours } from '../shared/r009Ticks';

const CHUNK = 4 * 1024 * 1024;
const FP = 256;
const NL = 0x0a;
/** files kept (today's collected codes x a few days); the least recently used goes first */
const FEEDS_MAX = 160;
/** builders per file: one per tick size asked for (least recently used goes first) */
const SIZES_PER_FEED = 8;
/** tick sizes the background loop keeps warm: asked within this time (plus 60, the bot's size), the newest WARM_SIZES_MAX */
const HOT_MS = 30 * 60000;
const WARM_SIZES_MAX = 4;
/** sizes below this are built on demand only (a 1-tick builder keeps up to 30,000 bars per code) */
const WARM_MIN_N = 5;
const CAL_MS = 10 * 60000;
const CAL_FAIL_MS = 30000;

/** [2026-12-28] how long "there is a / no filled copy" is believed */
const FILLED_MS = 60000;

/** path of the g075 copy of a tick file */
export const filledTickPath = (path: string): string => path.replace(/\/((?:nxt\/)?[^/]+)$/, '/filled/$1');

/** the host has no such file / folder (local ENOENT, SFTP NO_SUCH_FILE = 2) */
const isMissing = (e: unknown) => {
  const c = (e as { code?: unknown })?.code;
  return c === 'ENOENT' || c === 2 || c === 'ENOTDIR';
};

class ResetError extends Error {
  constructor() {
    super('실행 위치가 바뀌었습니다.');
  }
}

interface Feed {
  key: string;
  path: string;
  /** host connection the bytes came from */
  hostKey: string;
  gen: string;
  /** bytes consumed (header + complete lines) */
  off: number;
  headerLen: number;
  cols: R009Cols | null;
  /** the FP bytes before off (a rewrite of the bytes already read is noticed) */
  tail: Buffer;
  size: number;
  mtime: number;
  builders: Map<number, R009Builder>;
  /** a past day read whole from the download cache (never refreshed) */
  frozen: boolean;
  usedAt: number;
  /** the live_fill rows used: size:mtime + text ('' = none), and their merge state */
  fillId: string;
  fillText: string;
  header: string;
  fill: FillMerge | null;
  /** an NXT file: only the pre / after market prints are used */
  nxt: boolean;
  /** session ('' = KRX file) and accumulated volume of the last print used, executed volume missing (NXT: inside the sessions) */
  last: { s: string; acml: number } | null;
  missing: number;
}

/** NXT session of a print (HHMMSS); '' = the KRX regular session (drawn from the KRX file) */
const nxtSession = (hms: string): '' | 'pre' | 'zafter' => (hms < '090000' ? 'pre' : hms > '153000' ? 'zafter' : '');
/** a session's first stored print this long after its start: the prints before it may be missing */
const NXT_LATE_MS = 60000;
const NXT_START = { pre: 8 * 3600000, zafter: 15 * 3600000 + 40 * 60000 };
const KST_MS = 9 * 3600000;

export type TickFeedAnswer =
  | { ok: true; bars: Bar[]; gen: string; regular: [string, string]; holes: boolean }
  | { ok: false; noFile?: boolean; error?: string };

let genSeq = 0;
const newGen = () => `${Date.now().toString(36)}${(++genSeq).toString(36)}`;

export class TickFeed {
  private feeds = new Map<string, Feed>();
  /** one read at a time per file (also the first one: two first requests must not build two feeds) */
  private chains = new Map<string, Promise<unknown>>();
  private hot = new Map<number, number>([[60, Infinity]]);
  private cal: { at: number; key: string; map: RegularHours | null } | null = null;
  private filled = new Map<string, { at: number; yes: boolean; fillId: string; fillText: string }>();
  private warming = false;
  /** a reset() since a read started: that read stores nothing */
  private resetGen = 0;
  /** the last bars() call (warm() works only while tick charts are in use) */
  private askedAt = 0;

  constructor(
    private host: FileHost,
    private root: () => string,
    /** past days of the remote host: their download cache (null = read the host) */
    private pastCache: (date: string) => PriceFileCache | null = () => null,
    /** the connection the reads go over (SSH session / local paths): another one = build again */
    private hostKey: () => string = () => '',
  ) {}

  reset(): void {
    this.resetGen++;
    this.feeds.clear();
    this.chains.clear();
    this.filled.clear();
    this.cal = null;
  }

  /** look for the filled files of a code at the next read (one was just written) */
  recheck(date: string, code: string): void {
    for (const k of [`${date}/${code}`, `${date}/nxt/${code}`]) {
      const f = this.filled.get(k);
      if (f) f.at = 0;
    }
  }

  private tickPath(date: string, code: string): string {
    return `${this.root()}/runtime/data/ticks/${date}/${code}.csv`;
  }

  /** r014 calendar of the host (the regular hours r017 filters with); null = unreadable -> 09:00 - 15:30 */
  private async calendar(): Promise<RegularHours | null> {
    const key = `${this.hostKey()}|${this.root()}`;
    const c = this.cal;
    if (c && c.key === key && Date.now() - c.at < (c.map ? CAL_MS : CAL_FAIL_MS)) return c.map;
    const rg = this.resetGen;
    let map: RegularHours | null = null;
    try {
      const path = `${this.root()}/real_trading_bot/AutoBot/live_trading/r014_market_calendar.txt`;
      const st = await this.host.stat(path);
      if (st) map = parseCalendar((await this.host.readRange(path, 0, st.size)).toString('utf8'));
    } catch {
      map = null;
    }
    if (rg === this.resetGen && key === `${this.hostKey()}|${this.root()}`) this.cal = { at: Date.now(), key, map };
    return map;
  }

  /** the bot's `n`-tick bars of the day (regular session + closing auction, like r017 `bars --kind tick`) */
  async bars(date: string, code: string, n: number, regularOnly = true): Promise<TickFeedAnswer> {
    if (!/^\d{8}$/.test(date) || !/^[0-9A-Z]{6}$/.test(code)) return { ok: false, error: '날짜/종목 코드 형식 오류' };
    const size = Math.max(1, Math.floor(n));
    this.askedAt = Date.now();
    this.hot.set(size, Math.max(this.hot.get(size) ?? 0, Date.now()));
    const r = await this.refresh(date, code, [size]);
    if (!r.ok) return r;
    const b = r.feed.builders.get(size);
    if (!b) return { ok: false, error: '틱봉 생성 실패' };
    const hours = regularHms(await this.calendar(), date);
    return { ok: true, bars: r009Frame(b, date, regularOnly ? hours : null), gen: r.feed.gen, regular: hours, holes: r.feed.missing > 0 };
  }

  /** [2026-12-29] the `n`-tick bars of the NXT pre / after market prints; holes = executions of these sessions are missing */
  async nxtBars(date: string, code: string, n: number): Promise<{ bars: Bar[]; holes: boolean; gen: string } | null> {
    if (!/^\d{8}$/.test(date) || !/^[0-9A-Z]{6}$/.test(code)) return null;
    const size = Math.max(1, Math.floor(n));
    const r = await this.refresh(date, `nxt/${code}`, [size]);
    const b = r.ok ? r.feed.builders.get(size) : undefined;
    return r.ok && b ? { bars: r009Frame(b, date, null), holes: r.feed.missing > 0, gen: r.feed.gen } : null;
  }

  /** background: every collected code of `date` (the ticks folder) read up to now for the hot tick sizes, one file at a time */
  async warm(date: string, stopped: () => boolean = () => false): Promise<number> {
    if (this.warming || !this.host.connected || Date.now() - this.askedAt > HOT_MS) return 0;
    this.warming = true;
    try {
      const now = Date.now();
      // 60 (Infinity) first, then the most recently asked
      const sizes = [...this.hot.entries()]
        .filter(([s, at]) => s >= WARM_MIN_N && now - at < HOT_MS)
        .sort((a, b) => b[1] - a[1])
        .slice(0, WARM_SIZES_MAX)
        .map(([s]) => s);
      let names: string[];
      try {
        names = (await this.host.readdir(`${this.root()}/runtime/data/ticks/${date}`))
          .filter((e) => !e.isDir && /^[0-9A-Z]{6}\.csv$/.test(e.name))
          .map((e) => e.name.slice(0, 6));
      } catch {
        return 0;
      }
      let done = 0;
      for (const code of names) {
        if (stopped() || !this.host.connected) break;
        await this.refresh(date, code, sizes);
        done++;
      }
      return done;
    } finally {
      this.warming = false;
    }
  }

  private evict(): void {
    if (this.feeds.size <= FEEDS_MAX) return;
    const old = [...this.feeds.values()].sort((a, b) => a.usedAt - b.usedAt);
    for (const f of old.slice(0, this.feeds.size - FEEDS_MAX)) this.feeds.delete(f.key);
  }

  /** serialised per file: the read and the builders' state change together */
  private refresh(date: string, code: string, sizes: number[]): Promise<{ ok: true; feed: Feed } | { ok: false; noFile?: boolean; error?: string }> {
    const key = `${date}/${code}`;
    const rg = this.resetGen;
    const hk = this.hostKey();
    const run = async () => {
      try {
        if (rg !== this.resetGen || hk !== this.hostKey()) throw new ResetError(); // queued before a reset / another connection
        return await this.update(date, code, key, sizes, rg, hk);
      } catch (e) {
        if (e instanceof ResetError) return { ok: false as const, error: e.message };
        return { ok: false as const, error: String((e as Error)?.message || e).split('\n')[0] };
      }
    };
    const job = (this.chains.get(key) ?? Promise.resolve()).then(run);
    const tail = job.then(() => undefined);
    this.chains.set(key, tail);
    void tail.then(() => {
      if (this.chains.get(key) === tail) this.chains.delete(key);
    });
    return job;
  }

  private fresh(key: string, path: string, hostKey: string): Feed {
    return {
      key,
      path,
      hostKey,
      gen: newGen(),
      off: 0,
      headerLen: 0,
      cols: null,
      tail: Buffer.alloc(0),
      size: 0,
      mtime: 0,
      builders: new Map(),
      frozen: false,
      usedAt: Date.now(),
      fillId: '',
      fillText: '',
      header: '',
      fill: null,
      nxt: key.includes('/nxt/'),
      last: null,
      missing: 0,
    };
  }

  private async update(
    date: string,
    code: string,
    key: string,
    sizes: number[],
    rg: number,
    hk: string,
  ): Promise<{ ok: true; feed: Feed } | { ok: false; noFile?: boolean; error?: string }> {
    const raw = this.tickPath(date, code);
    let path = raw;
    /** after every await: a reset or another host connection meanwhile ends this read (nothing stored) */
    const alive = () => {
      if (rg !== this.resetGen || hk !== this.hostKey()) throw new ResetError();
    };
    let feed = this.feeds.get(key);
    if (feed && feed.hostKey !== hk) feed = undefined;
    const want = new Set(sizes);
    if (feed) for (const s of sizes) this.touch(feed, s);

    // a past day of the remote host: the whole file from the download cache, once
    const fc = this.pastCache(date);
    if (fc) {
      const frozen = feed?.frozen ? feed : undefined;
      if (!frozen || sizes.some((s) => !frozen.builders.has(s))) {
        // the file is not held in memory: read again from the local copy when a new tick size is asked for
        const buf = (await fc.file(date, `ticks/filled/${code}.csv`, filledTickPath(raw))) ?? (await fc.file(date, `ticks/${code}.csv`, raw));
        alive();
        if (!buf) {
          this.feeds.delete(key);
          return { ok: false, noFile: true, error: 'tick collector file not found' };
        }
        if (!frozen) {
          feed = this.keep(this.fresh(key, path, hk), feed, want);
          feed.frozen = true;
          for (const s of sizes) if (!feed.builders.has(s)) this.addBuilder(feed, s, want);
          this.consume(feed, buf, 0);
          feed.size = buf.length;
        } else {
          for (const s of sizes) if (!frozen.builders.has(s)) this.replay(frozen, s, buf.subarray(frozen.headerLen, frozen.off), want);
        }
      }
      const f = (frozen ?? feed) as Feed;
      f.usedAt = Date.now();
      return { ok: true, feed: f };
    }

    let fl = this.filled.get(key);
    if (!fl || Date.now() - fl.at > FILLED_MS) {
      const has = !!(await this.host.stat(filledTickPath(raw)));
      alive();
      // a stat that fails for a moment does not take a copy already in use away
      const next = { at: Date.now(), yes: has || !!fl?.yes, fillId: fl?.fillId ?? '', fillText: fl?.fillText ?? '' };
      {
        const lp = liveFillPath(raw);
        const ls = await this.host.stat(lp);
        alive();
        const id = ls ? `${ls.size}:${ls.mtime}` : next.fillId;
        if (ls && id !== next.fillId) {
          try {
            next.fillText = (await this.readAll(lp, 0, ls.size)).toString('utf8');
            next.fillId = id;
          } catch {
            /* chart extra: the collected file alone */
          }
          alive();
        }
      }
      fl = next;
      this.filled.set(key, fl);
    }
    if (fl.yes) path = filledTickPath(raw);
    const fillId = fl.fillId;
    const start = (old: Feed | undefined): Feed => {
      const f = this.keep(this.fresh(key, path, hk), old, want);
      f.fillId = fillId;
      f.fillText = fillId ? fl!.fillText : '';
      return f;
    };
    if (feed && (feed.path !== path || feed.fillId !== fillId)) feed = start(feed);
    const st = await this.host.stat(path);
    alive();
    if (!st) {
      this.filled.delete(key);
      // null is also what a transient SFTP / I/O error gives: open the file - only "no such file" (ENOENT / SFTP 2) is no tick file
      try {
        await this.host.readRange(path, 0, 1);
        alive();
        return { ok: false, error: '틱 파일을 읽지 못했습니다 (일시 오류)' }; // it opens: the feed is kept
      } catch (e) {
        alive();
        if (!isMissing(e)) return { ok: false, error: `틱 파일 확인 실패: ${String((e as Error)?.message || e).split('\n')[0]}` };
      }
      this.feeds.delete(key);
      return { ok: false, noFile: true, error: 'tick collector file not found' };
    }
    if (!feed) feed = start(undefined);
    // shrank / replaced, or changed under what was read: from the first print again
    if (st.size < feed.off || (feed.off > 0 && (st.size !== feed.size || st.mtime !== feed.mtime) && !(await this.tailMatches(feed)))) {
      alive();
      feed = start(feed);
    }
    alive();
    // new tick sizes: their builders catch up on the bytes already read (before the new bytes, so all stay in step)
    const missing = sizes.filter((s) => !feed!.builders.has(s));
    if (missing.length && feed.off > feed.headerLen) {
      const old = await this.readAll(path, feed.headerLen, feed.off);
      alive();
      for (const s of missing) this.replay(feed, s, old, want);
    }
    for (const s of missing) if (!feed.builders.has(s)) this.addBuilder(feed, s, want);
    let again = false;
    for (let pos = feed.off; pos < st.size; ) {
      const end = Math.min(st.size, pos + CHUNK);
      const buf = await this.host.readRange(path, pos, end);
      alive();
      if (!buf.length) break;
      const used = this.consume(feed, buf, pos);
      if (used === 0) break; // no complete line yet (a tick line is ~200 bytes, never a whole chunk)
      pos += used;
      if (feed.fill?.conflict && !again) {
        // the collector wrote executions older than found rows already drawn: once more from the first print
        again = true;
        feed = start(feed);
        pos = 0;
      }
    }
    if (feed.fill) this.ingest([...feed.builders.values()], feed, feed.fill.tail(), true);
    feed.size = st.size;
    feed.mtime = st.mtime;
    feed.usedAt = Date.now();
    return { ok: true, feed };
  }

  /** replace the old feed of the key (when there was one) by `f` and keep the builders' sizes */
  private keep(f: Feed, old: Feed | undefined, want: Set<number>): Feed {
    if (old) for (const s of old.builders.keys()) this.addBuilder(f, s, want);
    this.feeds.set(f.key, f);
    this.evict();
    return f;
  }

  /** a size in use moves to the end of the map (the map order = least recently used first) */
  private touch(f: Feed, n: number): void {
    const b = f.builders.get(n);
    if (!b) return;
    f.builders.delete(n);
    f.builders.set(n, b);
  }

  /** a new builder; over SIZES_PER_FEED the least recently used one goes (never 60, never a size this read is for) */
  private addBuilder(f: Feed, n: number, want: Set<number>): R009Builder {
    const b = new R009Builder(n);
    f.builders.set(n, b);
    if (f.builders.size > SIZES_PER_FEED) {
      const first = [...f.builders.keys()].find((k) => k !== n && k !== 60 && !want.has(k));
      if (first !== undefined) f.builders.delete(first);
    }
    return b;
  }

  private async tailMatches(f: Feed): Promise<boolean> {
    const start = Math.max(0, f.off - FP);
    const now = await this.host.readRange(f.path, start, f.off);
    return now.equals(f.tail);
  }

  private async readAll(path: string, start: number, end: number): Promise<Buffer> {
    const parts: Buffer[] = [];
    for (let p = start; p < end; ) {
      const buf = await this.host.readRange(path, p, Math.min(end, p + CHUNK));
      if (!buf.length) break;
      parts.push(buf);
      p += buf.length;
    }
    return Buffer.concat(parts);
  }

  /** the lines of bytes that end just before a \n (\r of \r\n dropped) */
  private lines(bytes: Buffer): string[] {
    if (!bytes.length) return [];
    return bytes
      .toString('utf8')
      .split('\n')
      .map((l) => (l.endsWith('\r') ? l.slice(0, -1) : l));
  }

  /** a new builder fed with the complete lines already consumed */
  private replay(f: Feed, n: number, body: Buffer, want: Set<number>): void {
    const b = this.addBuilder(f, n, want);
    if (!f.cols) return;
    const end = body.lastIndexOf(NL);
    if (end < 0) return;
    const m = f.fillText ? new FillMerge(f.fillText, f.header) : null;
    const lines = this.lines(body.subarray(0, end));
    this.ingest([b], f, m ? [...m.push(lines), ...m.tail()] : lines);
  }

  /** executed volume missing before print t; atStart = when it is the first one of its session */
  private count(f: Feed, t: { acml: number; qty: number }, s: string, atStart: number): void {
    const last = f.last?.s === s ? f.last.acml : null;
    if (last !== null && t.acml <= last) return;
    f.missing += last === null ? atStart : Math.max(0, t.acml - last - Math.max(t.qty, 0));
    f.last = { s, acml: t.acml };
  }

  private ingest(builders: R009Builder[], f: Feed, lines: string[], first = false): void {
    if (!f.cols || !lines.length) return;
    for (const line of lines) {
      const t = parseR009Line(line, f.cols);
      if (t && f.nxt) {
        const inDay = (t.t + KST_MS) % 86400000;
        const s = nxtSession(new Date(inDay).toISOString().slice(11, 19).replace(/:/g, ''));
        if (!s) continue;
        t.day += s; // the builder's session key: print numbers of the two NXT sessions do not go on from each other
        if (first) this.count(f, t, s, inDay > NXT_START[s] + NXT_LATE_MS ? 1 : 0);
      } else if (t && first) this.count(f, t, '', Math.max(0, t.acml - Math.max(t.qty, 0)));
      if (t) for (const b of builders) b.ingest(t);
    }
    for (const b of builders) b.trim();
  }

  /**
   * Feed the complete lines of `buf` (read at byte `at` of the file) to every builder of the feed. Returns the bytes consumed: up
   * to the last \n - a line without \n waits for the next read (r017 does the same, also for a past day's last line).
   */
  private consume(f: Feed, buf: Buffer, at: number): number {
    const end = buf.lastIndexOf(NL);
    if (end < 0) return 0;
    let body = buf.subarray(0, end);
    let headerUsed = 0;
    if (!f.cols) {
      const nl = body.indexOf(NL);
      const headerBytes = nl < 0 ? body : body.subarray(0, nl);
      let h = headerBytes.toString('utf8');
      if (h.endsWith('\r')) h = h.slice(0, -1);
      f.cols = r009Cols(h);
      f.header = h;
      f.fill = f.fillText ? new FillMerge(f.fillText, h) : null;
      headerUsed = (nl < 0 ? body.length : nl) + 1;
      f.headerLen = at + headerUsed;
      body = nl < 0 ? Buffer.alloc(0) : body.subarray(nl + 1);
    }
    const lines = this.lines(body);
    const builders = [...f.builders.values()];
    if (body.length) this.ingest(builders, f, f.fill ? f.fill.push(lines) : lines, true);
    const used = end + 1;
    f.off = at + used;
    f.tail = used >= FP ? Buffer.from(buf.subarray(used - FP, used)) : Buffer.concat([f.tail, buf.subarray(0, used)]).subarray(-FP);
    return used;
  }
}
