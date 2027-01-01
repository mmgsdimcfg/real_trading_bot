// Update log
// - [2027-01-01] type=fix (차트+지수 minute bars drew no index line (user): KIS gives only the newest ~100 index minute bars and they end
//   at 15:30, while the stock's bars run to 20:00 (NXT) and days back - no common minute, no line. indexPoints joins the minute bars
//   with coarser ones and the daily closes in front of them, valueAt reads the last value known at a bar's end)
// - [2026-12-18] type=feat owner=copilot (차트+지수 intraday investor flows (user 2026-12-18): IntraFlow rows of the newest trading
//   day - 외국인 / 기관 추정가집계 (investor-trend-estimate, HHPTJ04160200) and 외국계 순매수추이 (frgnmem-pchs-trend, FHKST644400C0),
//   running totals by time - parsed by estimateRows / foreignMemberRows, merged by mergeIntra, read as of a bar's end by intraAt;
//   dayNets turns the daily gross volumes into per-day net buying)
import type { ChartKind } from './price';
/** `to`: when c is known (the end of the index bar), `span`: its length; without `to` the point is joined by period (D / W / M / Y) */
export type Point = {t:number; c:number; to?:number; span?:number; /** the day's closing value */ last?:boolean};
export type Flows = {date:string; gross?: {buy:number|null; sell:number|null}[]};
/** one time of the newest trading day: running net buying (shares) as of hms (HHMMSS, KST) */
export type IntraFlow = {hms:string; foreign?:number|null; institution?:number|null; global?:number|null};
export type ContextData = {ok:boolean; series:Point[][]; refs?:Point[][]; flows:Flows[]; errors:string[]; error?:string; intraday?:IntraFlow[]; /** when `intraday` was fetched (epoch ms) */ intradayAt?:number};
export type MarketSelection = {code:string; kind:ChartKind; n:number};
export type PaneProps = MarketSelection & {
  slots: {x:number; b:{t:number; t2?:number}}[]; cursor?:number; /** index of the cursor bar (tick bars can share a start second) */ cursorI?:number; mouseY?:number; left:number; width:number; top:number; height:number;
};
export function grossVolumes(row: Record<string, unknown>) {
  const read = (key: string) => {
    const raw = String(row[key] ?? '').replace(/,/g, '').trim();
    return /^\d+$/.test(raw) && Number.isSafeInteger(+raw) ? +raw : null;
  };
  return ['prsn','frgn','orgn'].map(id => ({buy: read(id+'_shnu_vol'), sell: read(id+'_seln_vol')}));
}

const dayMs = 86400000;
export function periodKey(t:number, kind:ChartKind, n=1) {
  const local = t + 9*3600000;
  if (kind==='min' || kind==='tick') return Math.floor(local / (60000*(kind==='tick'?1:n)));
  if (kind==='week') return Math.floor((local + 3*dayMs)/(7*dayMs));
  if (kind==='day') return Math.floor(local/dayMs);
  const date = new Date(local);
  return kind==='month' ? date.getUTCFullYear()*12+date.getUTCMonth() : date.getUTCFullYear();
}

export function flowMap(flows:Flows[],kind:ChartKind) {
  const totals = new Map<number, (number|null)[]>();
  const seen = new Set<string>();
  for (const {date,gross} of flows) {
    if (!gross || !/^\d{8}$/.test(date) || seen.has(date)) continue;
    seen.add(date);
    const key = periodKey(Date.UTC(+date.slice(0,4),+date.slice(4,6)-1,+date.slice(6),-9),kind==='tick'||kind==='min'?'day':kind);
    const values = gross.flatMap(g=>[g.buy,g.sell]);
    const prev = totals.get(key);
    totals.set(key,values.map((v,i)=>v==null || (prev && prev[i]==null) ? null : v+(prev?.[i]??0)));
  }
  return totals;
}

/** signed integer of a KIS field ('-1,234' -> -1234), null when it is not one */
export function signedQty(v: unknown): number|null {
  const raw = String(v ?? '').replace(/,/g, '').trim();
  return /^[+-]?\d+$/.test(raw) && Number.isSafeInteger(+raw) ? +raw : null;
}
/** input times of 추정가집계 by bsop_hour_gb (KIS: 외국인 09:30 / 11:20 / 13:20 / 14:30, 기관 10:00 / 11:20 / 13:20 / 14:30) */
export const ESTIMATE_HMS: Record<string,string> = {'1':'093000','2':'100000','3':'112000','4':'132000','5':'143000'};
const hmsOf = (v: unknown) => {
  const raw = String(v ?? '').trim();
  if (/^\d{4}$/.test(raw)) return raw+'00';
  return /^\d{6}$/.test(raw) ? raw : '';
};
/** 종목별 외인기관 추정가집계 output2 -> rows (a slot not entered yet comes as 0 / 0 and is left out) */
export function estimateRows(rows: Record<string, unknown>[]): IntraFlow[] {
  const out: IntraFlow[] = [];
  for (const r of rows) {
    const gb = String(r.bsop_hour_gb ?? '').trim();
    const hms = ESTIMATE_HMS[gb.replace(/^0+/, '')] ?? hmsOf(gb);
    const foreign = signedQty(r.frgn_fake_ntby_qty), institution = signedQty(r.orgn_fake_ntby_qty);
    if (!hms || (foreign == null && institution == null) || (!foreign && !institution)) continue;
    out.push({hms, foreign, institution});
  }
  return mergeIntra(out);
}
/** 종목별 외국계 순매수추이 output -> rows (glob_ntby_qty: 외국계 순매수 running total) */
export function foreignMemberRows(rows: Record<string, unknown>[]): IntraFlow[] {
  const out: IntraFlow[] = [];
  for (const r of rows) {
    const hms = hmsOf(r.bsop_hour), global = signedQty(r.glob_ntby_qty);
    if (hms && global != null) out.push({hms, global});
  }
  return mergeIntra(out);
}
/** rows of several sources in time order, one row per time (a later list fills the fields an earlier one lacks) */
export function mergeIntra(...lists: (IntraFlow[]|undefined)[]): IntraFlow[] {
  const map = new Map<string, IntraFlow>();
  for (const list of lists) for (const r of list ?? []) {
    const prev = map.get(r.hms) ?? {hms: r.hms};
    const next: IntraFlow = {...prev};
    for (const k of ['foreign','institution','global'] as const) if (r[k] != null) next[k] = r[k];
    map.set(r.hms, next);
  }
  return [...map.values()].sort((a, b) => (a.hms < b.hms ? -1 : a.hms > b.hms ? 1 : 0));
}
/** the running total of `field` as of hms (the last row at or before it), undefined before the first one */
export function intraAt(rows: IntraFlow[], hms: string, field: 'foreign'|'institution'|'global'): number|undefined {
  let v: number|undefined;
  for (const r of rows) {
    if (r.hms > hms) break;
    if (r[field] != null) v = r[field]!;
  }
  return v;
}
/** KST day number -> net buying 개인 / 외국인 / 기관 of that day (buy - sell), null where a side is missing */
export function dayNets(flows: Flows[]): Map<number, (number|null)[]> {
  const out = new Map<number, (number|null)[]>();
  for (const [day, v] of flowMap(flows, 'day')) out.set(day, [0,1,2].map(i => v[2*i] == null || v[2*i+1] == null ? null : v[2*i]! - v[2*i+1]!));
  return out;
}

const MIN = 60000;
const DAY_SPAN = 1440*MIN;
const kstMidnight = (t:number) => Math.floor((t+9*3600000)/dayMs)*dayMs-9*3600000;
/**
 * [2027-01-01] index bars of one size -> points that say when their close is known. Domestic: a bar that reaches past the close (the
 * 15:00 hour bar, a day bar) is known at 15:31, the end of the closing minute. The futures index (`futures`): a day row is the US trading
 * day, known at 07:00 KST of the next day (the later of the summer / winter closes - never before it is known).
 */
export function barPoints(bars:{t:number;c:number}[], n:number, unit:'min'|'day', futures=false): Point[] {
  const span = unit==='day' ? DAY_SPAN : Math.max(1,n)*MIN;
  return bars.filter(b=>b.c>0).map(({t,c})=>{
    let to = t+span, last = false;
    if (futures) { if (unit==='day') to = kstMidnight(t)+31*60*MIN; }
    else { const close = kstMidnight(t)+931*MIN; if (t<close && to>=close) { to = close; last = true; } }
    return last ? {t,c,to,span,last} : {t,c,to,span};
  });
}
/** the finest bars, with coarser ones only in front of them (lists from fine to coarse) */
export function indexPoints(...tiers:Point[][]): Point[] {
  let out:Point[] = [];
  for (const tier of tiers) {
    const first = out[0]?.t ?? Infinity;
    out = [...tier.filter(p=>(p.to??p.t)<=first).sort((a,b)=>a.t-b.t), ...out];
  }
  return out;
}
/** the end of a chart bar: a tick bar ends with its last trade */
export const slotEnd = (b:{t:number;t2?:number}, kind:ChartKind, n:number) =>
  kind==='tick' ? b.t2??b.t : b.t+Math.max(1,n)*MIN;
/** the newest point known at `end`. points: in time order with `to` */
export function pointAt(points:Point[], end:number): Point|undefined {
  let lo=0, hi=points.length;
  while (lo<hi) { const m=(lo+hi)>>1; if ((points[m].to??points[m].t)<=end) lo=m+1; else hi=m; }
  return points[lo-1];
}
/** the index did not trade up to `end` (after 15:30, a holiday, the delayed futures): the value is the day's close, or older
 *  than one of its own bars */
export const isHeld = (p:Point, end:number) => p.last ? end>(p.to??p.t) : end-(p.to??p.t) >= (p.span??0);
