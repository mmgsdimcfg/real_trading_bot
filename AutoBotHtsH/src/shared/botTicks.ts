// Update log
// - [2026-12-29] type=feat owner=claude - the answers carry the NXT pre / after market bars too: refresh every 2 s from 08:00 to 20:00
// - [2026-12-24] type=perf - the answers come from the app's r009 tick feed (botMain 'market:tickBars', same rows as r017);
//   refresh every 2 s in KRX hours (was 5 s)
// - [2026-12-22] type=feat (user 2026-12-22: chart window tick mode from the bot's tick file) the bot's N-tick bars of a g011 tick
//   file (r016 `bars --kind tick`, AutoBot r017 -> r009 TickBarBuilder: the bars the bot judges, exchange print number boundaries,
//   invalid flag). Rows t,o,h,l,c,v,t2,bad -> Bar (t2 = the bar's last print, bad = r009 invalid). A refresh asks the server from
//   the last bar held (--since-ts) and the answer replaces every held bar from that time on (the last bar may still be open)

import type { Bar } from './price';

const KST = 9 * 3600000;

/** r016 `bars --kind tick` answer (the part the chart window uses) */
export interface BotTickAnswer {
  ok: boolean;
  columns?: string[];
  bars?: (string | number)[][];
  count?: number;
  source?: string;
  error?: string;
}

/** "YYYY-MM-DDTHH:MM:SS" (KST, no zone - the server's bar times) -> epoch ms; NaN when it does not parse */
export function kstIsoToEpoch(s: unknown): number {
  const m = /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})/.exec(String(s ?? ''));
  if (!m) return NaN;
  return Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) - KST;
}

/** epoch ms -> "YYYY-MM-DDTHH:MM:SS" KST (the --since-ts argument) */
export function epochToKstIso(t: number): string {
  return new Date(t + KST).toISOString().slice(0, 19);
}

/** server rows -> bars (columns by name; an answer of an older server without t2 / bad gives bars without them) */
export function botTickRowsToBars(columns: string[] | undefined, rows: (string | number)[][] | undefined): Bar[] {
  if (!rows?.length) return [];
  const cols = columns?.length ? columns : ['t', 'o', 'h', 'l', 'c', 'v'];
  const ix = (k: string) => cols.indexOf(k);
  const [it, io, ih, il, ic, iv, i2, ib] = ['t', 'o', 'h', 'l', 'c', 'v', 't2', 'bad'].map(ix);
  if (it < 0 || io < 0 || ih < 0 || il < 0 || ic < 0) return [];
  const out: Bar[] = [];
  for (const r of rows) {
    const t = kstIsoToEpoch(r[it]);
    const b: Bar = { t, o: Number(r[io]), h: Number(r[ih]), l: Number(r[il]), c: Number(r[ic]), v: iv >= 0 ? Number(r[iv]) || 0 : 0 };
    if (!Number.isFinite(t) || !(b.o > 0 && b.h > 0 && b.l > 0 && b.c > 0)) continue;
    if (i2 >= 0) {
      const t2 = kstIsoToEpoch(r[i2]);
      if (Number.isFinite(t2)) b.t2 = t2;
    }
    if (ib >= 0 && Number(r[ib]) === 1) b.bad = true;
    out.push(b);
  }
  return out;
}

const sameBar = (a: Bar, b: Bar) => a.t === b.t && a.t2 === b.t2 && a.o === b.o && a.h === b.h && a.l === b.l && a.c === b.c && a.v === b.v && !a.bad === !b.bad;

/** the held bars before `since` + the refresh answer (bars from `since` on). An empty answer, or one equal to the held bars it
 *  replaces, returns `held` itself (nothing to redraw) */
export function spliceBotTicks(held: Bar[], fresh: Bar[], since: number): Bar[] {
  if (!fresh.length) return held;
  let k = held.length;
  while (k > 0 && held[k - 1].t >= since) k--;
  if (held.length - k === fresh.length && fresh.every((b, i) => sameBar(b, held[k + i]))) return held;
  return [...held.slice(0, k), ...fresh];
}

/** refresh of the file bars: 2 s after the answer while KRX or NXT trades (weekday 08:00 - 20:00), 60 s otherwise or while the window is minimised. [2026-12-24] 5 s -> 2 s: a refresh is the app's own builder reading
 *  the file's new bytes (main tickFeed, a few ms) - no Python run on the host any more */
export const BOT_TICK_POLL_MS = 2000;
export const BOT_TICK_IDLE_MS = 60000;
export function botTickPollMs(now: number, minimised: boolean): number {
  if (minimised) return BOT_TICK_IDLE_MS;
  const d = new Date(now + KST);
  const dow = d.getUTCDay();
  const hm = d.getUTCHours() * 60 + d.getUTCMinutes();
  return dow > 0 && dow < 6 && hm >= 8 * 60 && hm < 20 * 60 + 1 ? BOT_TICK_POLL_MS : BOT_TICK_IDLE_MS;
}

/** the next refresh asks from here: the last bar held (it may be unfinished, the server answers it again) */
export function botTickSince(held: Bar[]): string | undefined {
  return held.length ? epochToKstIso(held[held.length - 1].t) : undefined;
}
