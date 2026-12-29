/**
 * Volume by price (매물대) of the bars on screen - display only.
 *
 * Update log
 * - [2026-12-29] type=feat (user) each bar's volume is spread evenly over its low..high (the prints inside a bar are not known), summed
 *   into equal price steps between the lowest low and the highest high; `poc` = the step with the most volume
 */
export interface ProfileBar {
  h: number;
  l: number;
  v: number;
}
export interface ProfileBin {
  lo: number;
  hi: number;
  v: number;
}
export interface VolumeProfile {
  bins: ProfileBin[];
  total: number;
  max: number;
  /** index of the bin with the most volume */
  poc: number;
}

/** null when there is nothing to draw (no bar with a volume, e.g. an index without volume data) */
export function volumeProfile(bars: ProfileBar[], count: number): VolumeProfile | null {
  const use = bars.filter((b) => Number.isFinite(b.l) && Number.isFinite(b.h) && b.h >= b.l && Number.isFinite(b.v) && b.v > 0);
  if (!use.length) return null;
  let lo = Infinity;
  let hi = -Infinity;
  for (const b of use) {
    if (b.l < lo) lo = b.l;
    if (b.h > hi) hi = b.h;
  }
  const n = hi > lo ? Math.max(1, Math.floor(count)) : 1;
  const size = (hi - lo) / n;
  const sums = new Array<number>(n).fill(0);
  const at = (p: number) => (size > 0 ? Math.min(n - 1, Math.max(0, Math.floor((p - lo) / size))) : 0);
  for (const b of use) {
    const a = at(b.l);
    const z = at(b.h);
    if (a === z) {
      sums[a] += b.v;
      continue;
    }
    const span = b.h - b.l;
    for (let k = a; k <= z; k++) {
      const part = Math.min(b.h, lo + size * (k + 1)) - Math.max(b.l, lo + size * k);
      if (part > 0) sums[k] += (b.v * part) / span;
    }
  }
  let poc = 0;
  let total = 0;
  sums.forEach((v, k) => {
    total += v;
    if (v > sums[poc]) poc = k;
  });
  return { bins: sums.map((v, k) => ({ lo: lo + size * k, hi: k === n - 1 ? hi : lo + size * (k + 1), v })), total, max: sums[poc], poc };
}

/** index of the step holding `price` (a shared edge belongs to the upper step), -1 outside the range */
export function stepAt(vp: VolumeProfile, price: number): number {
  const n = vp.bins.length;
  if (!(price >= vp.bins[0].lo && price <= vp.bins[n - 1].hi)) return -1;
  for (let k = n - 1; k > 0; k--) if (price >= vp.bins[k].lo) return k;
  return 0;
}
