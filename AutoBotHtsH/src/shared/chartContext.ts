import type { ChartKind } from './price';
export type Point = {t:number; c:number};
export type Flows = {date:string; gross?: {buy:number|null; sell:number|null}[]};
export type ContextData = {ok:boolean; series:Point[][]; flows:Flows[]; errors:string[]; error?:string};
export type MarketSelection = {code:string; kind:ChartKind; n:number};
export type PaneProps = MarketSelection & {
  slots: {x:number; b:{t:number}}[]; cursor?:number; left:number; width:number; top:number; height:number;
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
