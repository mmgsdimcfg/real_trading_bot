export type Point = { t: number; c: number };
export type Flows = { date: string; gross?: { buy: number | null; sell: number | null }[] };
export type ContextData = { ok: boolean; series: Point[][]; flows: Flows[]; errors: string[]; error?: string };
export function grossVolumes(row: Record<string, unknown>) {
  const read = (key: string) => {
    const raw = String(row[key] ?? '').replace(/,/g, '').trim();
    return /^\d+$/.test(raw) && Number.isSafeInteger(+raw) ? +raw : null;
  };
  return ['prsn','frgn','orgn'].map(id => ({buy: read(id+'_shnu_vol'), sell: read(id+'_seln_vol')}));
}

export function pointsOf(rows: Point[]) {
  const byTime = new Map<number, Point>();
  for (const p of rows) if (Number.isFinite(p.t) && p.t > 0 && Number.isFinite(p.c) && p.c > 0) byTime.set(p.t,p);
  return [...byTime.values()].sort((a,b) => a.t-b.t).slice(-100);
}
export function kst(t: number) {
  const s = new Date(t + 9 * 3600000).toISOString();
  return s.slice(5,10).replace('-', '/') + ' ' + s.slice(11,16);
}
