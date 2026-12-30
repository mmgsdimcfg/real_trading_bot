// [2026-12-30] (user "각 매매에 손절 on/off 설정가능하도록 수정해") "손절 [켜짐]" row of a method card (shared/stopLoss.ts). Can be stored while
// r003 runs (stopping the bot only for this would leave the holdings without any exit); applied at its next start.
import { useStore } from '../store';
import { runMethodWrite, useMethodWriteBusy } from './methodWriteLock';
import type { BasisMethod } from '../../../shared/barBasis';
import { STOP_KEYS, stopLossPending, stopLossPlan, stopLossText, stopMethodOf } from '../../../shared/stopLoss';

export function StopLossRow({ m, disabled }: { m: BasisMethod; disabled: boolean }) {
  const key = stopMethodOf(m);
  const st = useStore((s) => s.control.stopLoss?.[key]);
  const last = useStore((s) => s.control.stopLoss?.last);
  const bumpHistory = useStore((s) => s.bumpHistory);
  const saving = useMethodWriteBusy();
  if (!st) return null;                       // an older server without the keys
  const off = disabled || saving;
  const pending = stopLossPending(st);
  const text = stopLossText(st, last);
  const click = async () => {
    const plan = stopLossPlan(key, st, last);
    if (!window.confirm(plan.confirm)) return;
    await runMethodWrite(async () => {
      const r = await window.api.ctlSet(plan.set, { quick: true });
      const rej = r.data?.rejected?.[STOP_KEYS[key]];
      if (!r.ok || rej) window.alert(`손절 설정을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
      else bumpHistory();
    });
  };
  return (
    <div className="mc-row mc-basis-row">
      <span className="mc-lbl">손절</span>
      <span className="mc-basis">
        <label className={off ? 'dis' : ''} title="끄면 평소 손절 기준에서 팔지 않고 최후 손절선에서만 팝니다. 익절 · 트레일링 · 본전 보호는 그대로입니다. r003 다음 시작부터 적용. 최후 손절선 값은 VWAP 매매 카드 > 세부 설정 > 손실 방지에서 바꿉니다 (모든 방식 공통)">
          <input type="checkbox" checked={st.effective} disabled={off} onChange={() => void click()} /> {text.state}
        </label>
        {text.note && <span className="mc-basis-run">{text.note}</span>}
        {(m === 'vrm' || m === 'vwap') && <span className="mc-basis-run">{m === 'vrm' ? 'VWAP 매매와 공유' : 'VRM 매매와 공유'}</span>}
        {pending && (
          <span className="mc-basis-run" title="실행 중인 봇이 쓰는 값">실행 중: {st.effective ? '꺼짐' : '켜짐'} · 재시작 후 적용</span>
        )}
      </span>
    </div>
  );
}
