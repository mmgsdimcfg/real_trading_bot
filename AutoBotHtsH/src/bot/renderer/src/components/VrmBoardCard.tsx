// [2026-12-20] (user "vwap 회복 모멘텀에도 다른 것과 같이 on/off 설정과, 실전매매 항목도 추가") the VWAP 회복 모멘텀 card of the
// control tab's method board: the same look as the rule / Edge AI / VWAP cards (banner, 자동매매 switch, 매매 가상 / 실전), the same
// lock (only while r003 is stopped). Writes r001 VRM_ENABLED / VRM_MODE through r016 set; the server checks them again
// (validate_vrm: a stop loss), r003 decides at its start whether the real orders may go out (live_orders.vrm / vrm_refused).
// [2026-12-25] (user dual-basis-swing-20261225 step 1) real orders only: the switch turns VRM on in 실전, the 가상 / 실전 picker is gone.
import { useStore } from '../store';
import { methodLock } from './MethodCards';
import { BasisRow } from './BasisRow';
import { StopLossRow } from './StopLossRow';
import { methodWriteBusy, runMethodWrite, useMethodWriteBusy } from './methodWriteLock';
import { vrmLiveWarning1, VRM_LIVE_WARNING_2, VRM_ON_WARNING, vrmBoard, vrmLeaveLiveNote, vrmOffNote, vrmSwitchChanges, type VrmBoard, type VrmMode, type VrmState } from '../../../shared/vrm';

/** (Codex VRM live review 27 / 52) the shared VRM / VWAP switch write lock (methodWriteLock) under the names the tests use */
export const vrmWriteBusy = methodWriteBusy;
export const runVrmWrite = runMethodWrite;

/** [2026-12-20] (user "vwap 회복 모멘텀도 가상/실정 부분도 다른 매매 방식과 같도록") the on / off and 가상 / 실전 switching of the
 *  board card, shared with the detail card's 실행 대상 options (ControlView VrmCard): the same confirms, the same lock */
/** [2026-12-21] (user: 제어 창 VRM 실전인데 타임라인은 가상) the VRM banner state from the control store - the board card and the
 *  timeline's VRM badge read the same (vrmBoard with the same inputs); null without VRM values */
export function useVrmBoard(st: VrmState | null | undefined, botRunning: boolean | null): VrmBoard | null {
  const status = useStore((s) => s.control.status);
  const liveOrders = botRunning === true ? status?.snapshot?.live_orders : status?.last_run?.live_orders;
  const vwapSell = useStore((s) => s.control.strategySell?.vwap);
  const strategy = useStore((s) => s.control.strategy);
  const dryOfRun = botRunning === true ? status?.dry_run === true : status?.desired?.dry_run === true;
  if (!st) return null;
  return vrmBoard(st, botRunning, liveOrders, dryOfRun, vwapSell?.mode ? vwapSell.mode.effective : null, strategy ? strategy.effective : null);
}

export function useVrmSwitch(st: VrmState, botRunning: boolean | null, disabled: boolean, onChanged: () => void) {
  const status = useStore((s) => s.control.status);
  const vwapLive = useStore((s) => s.control.vwapLive);
  const vwapMode = useStore((s) => s.control.vwapMode);
  const exitWhenOff = useStore((s) => s.control.exitWhenOff);
  const saving = useMethodWriteBusy();
  const liveOrders = botRunning === true ? status?.snapshot?.live_orders : status?.last_run?.live_orders;
  const vwapSell = useStore((s) => s.control.strategySell?.vwap);
  const strategy = useStore((s) => s.control.strategy);
  // (Codex VRM live review 21 / 26) the next start's dry-run and the stored VWAP sell mode
  // (Codex VRM live review 29) and the stored TRADING_STRATEGY_MODE (VRM live orders only in normal)
  // (Codex VRM live review 33) while it runs: the running run's dry_run (a config refusal can hide it in vrm_refused)
  const dryOfRun = botRunning === true ? status?.dry_run === true : status?.desired?.dry_run === true;
  const b = vrmBoard(st, botRunning, liveOrders, dryOfRun, vwapSell?.mode ? vwapSell.mode.effective : null,
    strategy ? strategy.effective : null);
  const lock = methodLock(botRunning);
  const off = disabled || saving || !!lock || !!st.stale;
  // (Codex live review 2) leaving 실전: the VWAP live book's exits stop when the VWAP live switch is off and its EXIT_WHEN_OFF is false
  const vwapOn = !vwapLive || !vwapMode ? null : vwapLive.effective === 'true' && vwapMode.effective === 'paper';
  const keep = exitWhenOff?.vwap ? exitWhenOff.vwap.effective === 'true' : null;
  const nextDry = status?.desired?.dry_run === true;
  const sellMode = vwapSell?.mode ? vwapSell.mode.effective : null;   // (Codex VRM live review 24) all / stop_only / off
  const leaveNote = b.on && b.mode === 'live' ? vrmLeaveLiveNote(vwapOn, keep, nextDry, sellMode) : '';
  // (Codex VRM live review 22) the VWAP sell scope (stored; the switch changes only while r003 is stopped)
  const scopeAll = vwapSell?.scope ? vwapSell.scope.effective === 'all' : null;
  const send = async (target: 'off' | VrmMode) => {
    if (vrmWriteBusy()) return;                      // (Codex VRM live review 27) the other card is writing
    if (target === 'off') {
      if (!window.confirm('VRM 자동매매를 끕니다. 신규 매수를 하지 않고, 오늘 가상 보유분은 청산만 합니다 (다시 켜면 실전으로 시작). '
        + `실전으로 산 보유분은 VWAP 실전 장부의 청산 설정대로 처리됩니다.${leaveNote} r003 재시작 후 적용됩니다. 끌까요?`)) return;
    } else if (target === 'live') {
      // (Codex VRM live review 19) the switch changes only while r003 is stopped: the next start's dry-run setting
      if (!window.confirm(vrmLiveWarning1(nextDry, scopeAll, sellMode, strategy ? strategy.effective : null))) return;
      if (!window.confirm(VRM_LIVE_WARNING_2)) return;
    } else if (!b.on) {
      if (!window.confirm(VRM_ON_WARNING)) return;
    } else if (!window.confirm(`VRM 매매를 가상 매매로 바꿉니다 (이 방식의 신규 실전 매수 없음).${leaveNote} r003 재시작 후 적용됩니다. 바꿀까요?`)) return;
    await runVrmWrite(async () => {
      const changes = vrmSwitchChanges(target);
      const r = await window.api.ctlSet(changes, { quick: true });
      const rej: Record<string, string> = r.data?.rejected || {};
      const acc = Object.keys(r.data?.accepted || {});
      if (!r.ok || Object.keys(rej).length) {
        const lines = Object.entries(rej).map(([k, v]) => `${k}: ${v}`).join('\n');
        window.alert(`VRM 매매 설정을 ${acc.length ? '일부만 ' : ''}바꾸지 못했습니다.\n\n${lines || r.error || '알 수 없는 오류'}`
          + (acc.length ? `\n\n저장됨: ${acc.join(', ')}` : ''));
      }
      if (acc.length) onChanged();
    });
  };
  const title = lock || (st.stale ? '서버 값을 읽지 못했습니다 - 다시 읽을 때까지 바꿀 수 없음' : '');
  return { b, off, title, send };
}

export function VrmBoardCard({ st, botRunning, disabled, onChanged }: {
  st: VrmState;
  botRunning: boolean | null;
  /** busy / not connected / another switch running / the last read failed */
  disabled: boolean;
  onChanged: () => void;
}) {
  const { b, off, title, send } = useVrmSwitch(st, botRunning, disabled, onChanged);
  return (
    <div className={`unit-card m-vrm method-card mc-tone-${b.tone}${b.on ? ' on' : ''}${b.tone === 'live' ? ' live' : ''}${b.pending ? ' pending' : ''}`}>
      <div className="mc-banner" title="실행 중인 봇이 알려 준 값 기준 (스위치는 저장된 설정)">
        <div className="mc-eyebrow">{b.eyebrow}</div>
        <div className="mc-headline">{b.headline}</div>
        <div className="mc-sub">{b.sub}</div>
      </div>
      <div className="mc-body">
        <div className="mc-row mc-toggle-row">
          <span className="mc-lbl">자동매매</span>
          <button
            type="button"
            role="switch"
            aria-checked={b.on}
            aria-label="VRM 자동매매"
            className={`mc-pill-sw${b.on ? ' on' : ''}${off ? ' dis' : ''}`}
            disabled={off}
            title={title || '켜기 / 끄기 (r003 다음 시작부터 적용) · 켜면 실전 매매 (확인 창 2회)'}
            onClick={() => void send(b.on ? 'off' : 'live')}
          >
            <span className="mc-pill-txt">{b.on ? '켜짐' : '꺼짐'}</span>
            <span className="mc-pill-knob" aria-hidden="true" />
          </button>
        </div>
        {/* [2026-12-25] (user dual-basis-swing-20261225 step 1) VRM = real orders only: no 가상 / 실전 picker */}
        {b.on && (
          <div className="mc-row">
            <span className="mc-lbl">매매</span>
            <span>실전 고정</span>
          </div>
        )}
        {/* [2026-12-25] (user dual-basis-swing-20261225 step 2) 1분봉 / 60틱봉 */}
        <BasisRow m="vrm" botRunning={botRunning} disabled={disabled || !!st.stale} />
        <StopLossRow m="vrm" disabled={disabled || !!st.stale} />
        {/* (Codex VRM live review 46) stale settings: nothing claimed; a run still buying (live / paper) is off only after a restart */}
        {vrmOffNote(b, botRunning, st.stale === true) && <p className="mc-off-note">{vrmOffNote(b, botRunning, st.stale === true)}</p>}
      </div>
    </div>
  );
}
