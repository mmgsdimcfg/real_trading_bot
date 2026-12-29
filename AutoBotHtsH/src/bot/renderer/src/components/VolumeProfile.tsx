/**
 * Update log
 * - [2026-12-29] type=feat (user) 매물대: volume by price of the bars on screen, bars from the left edge of the price pane behind the
 *   candles. Shared by the HtsH chart and the bot charts
 * - [2026-12-29] type=feat (user: too short, one fixed value, unlike an MTS) MTS style: ~12 price steps, the largest one takes 60 % of
 *   the candles' width (was capped at 200 px), the share written on every step, the step of the current price outlined; the summary
 *   strip shows the step under the cursor, without a cursor the largest one (profileAt)
 */
import { useMemo } from 'react';
import { stepAt, volumeProfile, type ProfileBar, type VolumeProfile as Profile } from '../../../shared/volumeProfile';

/** height of one price step (px) and the limits of the number of steps */
const STEP_PX = 26;
const MIN_STEPS = 6;
const MAX_STEPS = 12;
/** the largest step's share of the candles' width */
const MAX_SHARE = 0.6;

/** the profile of the drawn bars; null when `slots` is null (switched off) or no bar has a volume */
export function useVolumeProfile(slots: { b: ProfileBar }[] | null, height: number): Profile | null {
  const steps = Math.min(MAX_STEPS, Math.max(MIN_STEPS, Math.round(height / STEP_PX)));
  return useMemo(() => (slots ? volumeProfile(slots.map((s) => s.b), steps) : null), [slots, steps]);
}

const share = (vp: Profile, k: number) => `${((vp.bins[k].v / vp.total) * 100).toFixed(1)}%`;

/** summary strip: the step holding `price` (the cursor), else the largest step */
export function profileAt(vp: Profile, price: number | null, fmt: (p: number) => string): { name: string; text: string } {
  const at = price === null ? -1 : stepAt(vp, price);
  const k = at < 0 ? vp.poc : at;
  return { name: at < 0 ? '매물대 최다' : '매물대', text: `${fmt(vp.bins[k].lo)}~${fmt(vp.bins[k].hi)} (${share(vp, k)})` };
}

/** `last` = the current price; `part`: the bars go behind the candles, the shares over them */
export function VolumeProfile({ vp, sy, x, width, last, part }: { vp: Profile; sy: (p: number) => number; x: number; width: number; last?: number; part: 'bars' | 'text' }) {
  const cur = last === undefined ? -1 : stepAt(vp, last);
  return (
    <g pointerEvents="none">
      {vp.bins.map((b, k) => {
        if (b.v <= 0) return null;
        const top = sy(b.hi);
        const h = sy(b.lo) - top;
        if (part === 'text') {
          return h < 11 ? null : (
            <text key={k} x={x + 4} y={top + h / 2 + 3.5} className={k === vp.poc ? 'pc-vp-text poc' : 'pc-vp-text'}>
              {share(vp, k)}
            </text>
          );
        }
        return <rect key={k} x={x} y={top + 0.5} width={Math.max(1, (b.v / vp.max) * width * MAX_SHARE)} height={Math.max(1.5, h - 1)} className={`pc-vp${k === vp.poc ? ' poc' : ''}${k === cur ? ' cur' : ''}`} />;
      })}
    </g>
  );
}
