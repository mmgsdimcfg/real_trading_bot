/*
 * Update log
 * - [2026-11-30] type=fix - (user 2026-11-30: fill labels of the timeline charts drawn over each other, e.g. "매수 ≈153,900 (주문가)"
 *   and "매도 ..." a few minutes apart) labels beside vertical lines laid out in lanes so none overlaps another
 */

/** rough text width in px (Hangul / wide ~ 1 em, the rest ~ 0.6 em) */
export function textWidth(s: string, fontSize = 11): number {
  let w = 0;
  for (const ch of s) w += (ch.codePointAt(0) || 0) >= 0x1100 ? fontSize : fontSize * 0.6;
  return Math.ceil(w);
}

export interface LanePlaced {
  /** text anchor x and its side of the line */
  x: number;
  anchor: 'start' | 'end';
  /** 0 = the first row */
  lane: number;
  /** the box the text takes */
  x0: number;
  x1: number;
}

/** each label `{ x: line position, w: text width }` goes right of its line (left of it when it would leave [left, right]), on the
 *  first lane where it does not touch a label already there (`gap` px apart); input order is kept in the output */
export function layoutLanes(items: { x: number; w: number }[], left: number, right: number, gap = 6, pad = 4): LanePlaced[] {
  const order = items.map((it, i) => ({ ...it, i })).sort((a, b) => a.x - b.x);
  const lanes: { x0: number; x1: number }[][] = [];
  const out: LanePlaced[] = new Array(items.length);
  const free = (lane: { x0: number; x1: number }[], x0: number, x1: number) => lane.every((b) => x1 + gap <= b.x0 || x0 >= b.x1 + gap);
  for (const it of order) {
    const rightSide = { x0: it.x + pad, x1: it.x + pad + it.w, anchor: 'start' as const, x: it.x + pad };
    const leftSide = { x0: it.x - pad - it.w, x1: it.x - pad, anchor: 'end' as const, x: it.x - pad };
    const sides = rightSide.x1 <= right ? [rightSide, leftSide] : [leftSide, rightSide];
    const ok = sides.filter((s) => s.x0 >= left - 1 && s.x1 <= right + 1);
    const tries = ok.length ? ok : [sides[0]];
    let placed: LanePlaced | null = null;
    for (let lane = 0; !placed; lane++) {
      if (!lanes[lane]) lanes[lane] = [];
      for (const s of tries) {
        if (free(lanes[lane], s.x0, s.x1)) {
          lanes[lane].push({ x0: s.x0, x1: s.x1 });
          placed = { x: s.x, anchor: s.anchor, lane, x0: s.x0, x1: s.x1 };
          break;
        }
      }
    }
    out[it.i] = placed;
  }
  return out;
}

/** [2026-12-29] centres of the tags of a column: each as close to its line (`ys`) as possible, `step` apart, inside [top, bottom], in the
 *  order of the lines; a column too short for them gets a smaller step. Input order is kept in the output */
export function stackTags(ys: number[], top: number, bottom: number, step: number): number[] {
  const n = ys.length;
  const st = Math.min(step, (bottom - top) / Math.max(1, n));
  const order = ys.map((_, i) => i).sort((a, b) => ys[a] - ys[b]);
  const pos = order.map((i) => Math.min(bottom - st / 2, Math.max(top + st / 2, ys[i])));
  for (let k = 1; k < n; k++) pos[k] = Math.max(pos[k], pos[k - 1] + st);
  if (n) pos[n - 1] = Math.min(pos[n - 1], bottom - st / 2);
  for (let k = n - 2; k >= 0; k--) pos[k] = Math.min(pos[k], pos[k + 1] - st);
  const out = new Array<number>(n);
  order.forEach((i, k) => (out[i] = pos[k]));
  return out;
}
