// [2026-12-25] (user dual-basis-swing-20261225 step 2) "봉 기준 [1분봉] [60틱봉]" row of a method card (rule / Edge AI / VWAP /
// VRM): the server's r001 <M>_BASIS_1M / _60T (shared/barBasis.ts). Locked like the method switches while r003 runs; one write at a
// time (methodWriteLock); r016 refuses both on before the method's dual runners and both off.
import { useStore } from '../store';
import { methodLock } from './MethodCards';
import { runMethodWrite, useMethodWriteBusy } from './methodWriteLock';
import { basisClickPlan, basisLabel, BASIS_DUAL_READY, BASIS_DUAL_STEP, BASIS_KO, EDGE_BOTH_KO, EDGE_BOTH_SET, type BasisMethod, type BasisSide } from '../../../shared/barBasis';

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
        window.alert(`판정 봉을 바꾸지 못했습니다.\n\n${lines || r.error || '알 수 없는 오류'}`);
      } else bumpHistory();
    });
  };
  if (m === 'edge') {                         // [2026-12-31] (user) on / off only: both bases always run together
    const both = st.m1.effective && st.t60.effective;
    const fix = async () => {
      if (!window.confirm(`Edge AI 매매를 ${EDGE_BOTH_KO} 동시 판정으로 바꿉니다 (가상매매). r003 다음 시작부터 적용됩니다. 바꿀까요?`)) return;
      await runMethodWrite(async () => {
        const r = await window.api.ctlSet(EDGE_BOTH_SET, { quick: true });
        if (!r.ok) window.alert(`판정 봉을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
        else bumpHistory();
      });
    };
    return (
      <div className="mc-row mc-basis-row">
        <span className="mc-lbl">판정 봉</span>
        <span className="mc-basis">
          {both ? <span>{EDGE_BOTH_KO} 동시</span> : (
            <>
              <span className="badge-warn">지금은 {effective}만</span>
              <button type="button" className="chip link" disabled={off} title={lock || '두 기준을 함께 켭니다'} onClick={() => void fix()}>둘 다 켜기</button>
            </>
          )}
          {pending && running && running !== effective && <span className="mc-basis-run" title="실행 중인 봇이 쓰는 판정 봉">실행 중: {running} · 재시작 후 적용</span>}
        </span>
      </div>
    );
  }
  const dualNote = BASIS_DUAL_READY.includes(m) ? '' : ` · 두 기준 동시는 ${BASIS_DUAL_STEP[m]} 이후`;
  return (
    <div className="mc-row mc-basis-row">
      <span className="mc-lbl">판정 봉</span>
      <span className="mc-basis">
        {(['m1', 't60'] as BasisSide[]).map((side) => (
          <label key={side} className={off ? 'dis' : ''} title={lock || `매수 판정 봉 (r003 다음 시작부터 적용)${dualNote}`}>
            <input type="checkbox" checked={st[side].effective} disabled={off} onChange={() => void click(side)} /> {BASIS_KO[side]}
          </label>
        ))}
        {pending && running && running !== effective && <span className="mc-basis-run" title="실행 중인 봇이 쓰는 판정 봉">실행 중: {running} · 재시작 후 적용</span>}
      </span>
    </div>
  );
}
