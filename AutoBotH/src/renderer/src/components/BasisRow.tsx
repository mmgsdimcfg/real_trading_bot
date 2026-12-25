// [2026-12-25] (user dual-basis-swing-20261225 step 2) "봉 기준 [1분봉] [60틱봉]" row of a method card (rule / Edge AI / VWAP /
// VRM): the server's r001 <M>_BASIS_1M / _60T (shared/barBasis.ts). Locked like the method switches while r003 runs; one write at a
// time (methodWriteLock); r016 refuses both on before the method's dual runners and both off.
import { useStore } from '../store';
import { methodLock } from './MethodCards';
import { runMethodWrite, useMethodWriteBusy } from './methodWriteLock';
import { basisClickPlan, basisLabel, BASIS_DUAL_READY, BASIS_DUAL_STEP, BASIS_KO, type BasisMethod, type BasisSide } from '../../../shared/barBasis';

export function BasisRow({ m, botRunning, disabled }: { m: BasisMethod; botRunning: boolean | null; disabled: boolean }) {
  const st = useStore((s) => s.control.barBasis?.[m]);
  const bumpHistory = useStore((s) => s.bumpHistory);
  const saving = useMethodWriteBusy();
  if (!st) return null;                       // an older server without the keys
  const lock = methodLock(botRunning);
  const off = disabled || saving || !!lock;
  const pending = st.m1.pending || st.t60.pending;
  const running = basisLabel(st, 'running');
  const effective = basisLabel(st, 'effective');
  const click = async (side: BasisSide) => {
    const plan = basisClickPlan(m, st, side);
    if ('refuse' in plan) return void window.alert(plan.refuse);
    if (!window.confirm(plan.confirm)) return;
    await runMethodWrite(async () => {
      const r = await window.api.ctlSet(plan.set, { quick: true });
      const rej: Record<string, string> = r.data?.rejected || {};
      if (!r.ok || Object.keys(rej).length) {
        const lines = Object.entries(rej).map(([k, v]) => `${k}: ${v}`).join('\n');
        window.alert(`봉 기준을 바꾸지 못했습니다.\n\n${lines || r.error || '알 수 없는 오류'}`);
      } else bumpHistory();
    });
  };
  const dualNote = BASIS_DUAL_READY.includes(m) ? '' : ` · 두 기준 동시는 ${BASIS_DUAL_STEP[m]} 이후`;
  return (
    <div className="mc-row mc-basis-row">
      <span className="mc-lbl">봉 기준</span>
      <span className="mc-basis">
        {(['m1', 't60'] as BasisSide[]).map((side) => (
          <label key={side} className={off ? 'dis' : ''} title={lock || `매수 판정 봉 (r003 다음 시작부터 적용)${dualNote}`}>
            <input type="checkbox" checked={st[side].effective} disabled={off} onChange={() => void click(side)} /> {BASIS_KO[side]}
          </label>
        ))}
        {pending && running && running !== effective && <span className="mc-basis-run" title="실행 중인 봇이 쓰는 봉 기준">실행 중: {running} · 재시작 후 적용</span>}
      </span>
    </div>
  );
}
