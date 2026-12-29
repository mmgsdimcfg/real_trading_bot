/**
 * Update log
 * - [2026-12-29] type=feat (user) 매물대: volume by price of the bars on screen, faint bars from the left edge of the price pane behind
 *   the candles; the step with the most volume is darker, its price range and share stand in the
 *   summary strip above the chart (profileText). Shared by the HtsH chart and the bot charts
 */
import { useMemo } from 'react';
import { volumeProfile, type ProfileBar, type VolumeProfile as Profile } from '../../../shared/volumeProfile';

/** height of one price step (px) and the limits of the number of steps */
const STEP_PX = 16;
const MIN_STEPS = 8;
const MAX_STEPS = 24;

/** the profile of the drawn bars; null when `slots` is null (switched off) or no bar has a volume */
export function useVolumeProfile(slots: { b: ProfileBar }[] | null, height: number): Profile | null {
  const steps = Math.min(MAX_STEPS, Math.max(MIN_STEPS, Math.round(height / STEP_PX)));
  return useMemo(() => (slots ? volumeProfile(slots.map((s) => s.b), steps) : null), [slots, steps]);
}

/** price range and share of the largest step */
export function profileText(vp: Profile, fmt: (p: number) => string): string {
  const b = vp.bins[vp.poc];
  return `${fmt(b.lo)}~${fmt(b.hi)} (${((b.v / vp.total) * 100).toFixed(1)}%)`;
}

export function VolumeProfile({ vp, sy, x, width }: { vp: Profile; sy: (p: number) => number; x: number; width: number }) {
  const maxW = Math.min(200, width * 0.25);
  return (
    <g pointerEvents="none">
      {vp.bins.map((b, k) => {
        if (b.v <= 0) return null;
        const top = sy(b.hi);
        return <rect key={k} x={x} y={top + 0.5} width={Math.max(1, (b.v / vp.max) * maxW)} height={Math.max(1.5, sy(b.lo) - top - 1)} className={k === vp.poc ? 'pc-vp poc' : 'pc-vp'} />;
      })}
    </g>
  );
}
