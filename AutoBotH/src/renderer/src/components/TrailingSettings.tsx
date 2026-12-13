import { useCallback, useEffect, useState } from 'react';
import { useStore } from '../store';

const KEY = 'RULE_TRAIL_CONFIG';
const defaults = {
  enabled: false, rsi: 70, bollinger: true, profit: 1.5, mode: 'standard', atr: 1.5,
  timing: 'confirmed', seconds: 3, drawdown: 1.2, cost: 0.25, rsi_signal: 6, logic: 'and',
  conditions: ['trend', 'momentum'],
};
const predicates = Object.entries({
  trend: '추세 이탈', momentum: '모멘텀 둔화', ma5: 'MA5 이탈', tenkan: '전환선 이탈',
  macd: 'MACD 약화', rsi: 'RSI 약화', bollinger: '밴드 재진입', atr: 'ATR 방어선', sar: 'SAR 반전',
});
const ranges = {
  rsi: ['RSI 과열', 1, 100, 0.1], profit: ['활성화 수익률 %', 0.01, 50, 0.01],
  atr: ['ATR 배수', 0.1, 20, 0.1], seconds: ['유지 시간 (초)', 1, 300, 1],
  drawdown: ['고점 대비 최대 낙폭 %', 0.01, 30, 0.01], cost: ['본전 방어 비용 %', 0, 10, 0.01],
} as const;
const phase: Record<string, string> = { HOLDING: '보유', ARMED: '과열 확인', EXIT_TRIGGERED: '청산 발동' };
const won = (n: number | null | undefined) => (n === null || n === undefined) ? '—' : Math.round(n).toLocaleString('ko-KR') + '원';

export function TrailingSettings() {
  const connection = useStore((s) => s.status.conn);
  const status = useStore((s) => s.control.status);
  const [draft, setDraft] = useState(defaults);
  const [available, setAvailable] = useState(false);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState('');

  const loadSchema = useCallback(async (isActive?: () => boolean) => {
    try {
      const r = await window.api.ctlSchema(true);
      const key = r.data?.keys.find((k) => k.key === KEY);
      if ((isActive && !isActive()) || !key) return;
      let parsed: Record<string, unknown> = {};
      try {
        const raw = JSON.parse(String(key.has_override ? key.override : key.base));
        if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
          parsed = raw as Record<string, unknown>;
        } else {
          setMessage('저장된 트레일링 설정 형식이 올바르지 않아 기본값을 표시합니다.');
        }
      } catch {
        setMessage('저장된 트레일링 설정을 해석하지 못해 기본값을 표시합니다.');
      }
      setDraft({ ...defaults, ...parsed });
      setAvailable(true);
    } catch {
      if (!isActive || isActive()) setMessage('설정을 읽지 못했습니다.');
    }
  }, []);

  useEffect(() => {
    let active = true;
    setAvailable(false);
    void loadSchema(() => active);
    return () => { active = false; };
  }, [connection, loadSchema]);

  const change = <K extends keyof typeof defaults,>(key: K, value: (typeof defaults)[K]) =>
    setDraft((d) => ({ ...d, [key]: value }));

  const save = async () => {
    if (!window.confirm('규칙매매 조건을 저장합니다. 다음 r003 시작부터 보유 종목에도 적용됩니다.')) return;
    setSaving(true);
    try {
      const payload = { ...draft, seconds: Math.round(draft.seconds) };
      const result = await window.api.ctlSet({ [KEY]: JSON.stringify(payload) }, { quick: true });
      if (result.data?.accepted?.[KEY] !== undefined) {
        setMessage('저장했습니다. 다음 r003 시작부터 적용됩니다.');
        await loadSchema();
      } else {
        setMessage(result.data?.rejected?.[KEY] || result.error || '저장하지 못했습니다.');
      }
    } catch (e) {
      setMessage(String(e));
    } finally {
      setSaving(false);
    }
  };

  const trailingStatus = status?.rule_trailing;
  const rows = Object.values(trailingStatus?.rows ?? {});
  return (
    <details className="card">
      <summary>과열 확인 후 추세 이탈 매도</summary>
      <p className="muted">규칙매매 Normal·Extended · 자동 매도 전체 모드에서 적용 (고정 손절·ATR 손절·보유시간 청산은 독립 유지, 공통 익절 대신 트레일링 적용)</p>
      {!available ? <p className="muted">연결된 AutoBot에서 설정을 읽을 수 없습니다.</p> : (
        <form onSubmit={(e) => { e.preventDefault(); void save(); }}>
          <fieldset disabled={saving}>
            <div className="toolbar">
              <label><input type="checkbox" checked={draft.enabled} onChange={(e) => change('enabled', e.currentTarget.checked)} /> 전략 사용</label>
              <label><input type="checkbox" checked={draft.bollinger} onChange={(e) => change('bollinger', e.currentTarget.checked)} /> 볼린저 상단 돌파로 활성화</label>
              <label>매도 모드 <select value={draft.mode} onChange={(e) => change('mode', e.currentTarget.value)}>
                <option value="standard">추세 + 모멘텀</option><option value="atr">ATR</option><option value="sar">Parabolic SAR</option><option value="custom">커스텀</option>
              </select></label>
              <label>발동 타이밍 <select value={draft.timing} onChange={(e) => change('timing', e.currentTarget.value)}>
                <option value="confirmed">확정 1분봉</option><option value="tick">실시간 시세</option><option value="sustain">이탈 지속</option>
              </select></label>
            </div>
            {draft.timing === 'sustain' && (
              <p className="muted">참고: r003 기본 시세 스캔 간격은 약 10초입니다.</p>
            )}
            <div className="toolbar">
              {Object.entries(ranges).map(([key, [label, min, max, step]]) => {
                const k = key as keyof typeof ranges;
                return <label key={key}>{label} <input type="number" required min={min} max={max} step={step}
                  value={Number.isFinite(draft[k]) ? draft[k] : ''} onChange={(e) => change(k, e.currentTarget.valueAsNumber)} /></label>;
              })}
              <label>RSI 시그널 <select value={draft.rsi_signal} onChange={(e) => change('rsi_signal', Number(e.currentTarget.value))}>
                <option value={6}>6봉</option><option value={9}>9봉</option>
              </select></label>
            </div>
            {draft.mode === 'custom' && <div className="toolbar">
              <label>조합 <select value={draft.logic} onChange={(e) => change('logic', e.currentTarget.value)}>
                <option value="and">모두 충족 (AND)</option><option value="or">하나 이상 (OR)</option>
              </select></label>
              {predicates.map(([key, label]) => <label key={key}><input type="checkbox" checked={draft.conditions.includes(key)}
                onChange={(e) => change('conditions', e.currentTarget.checked ? [...draft.conditions, key] : draft.conditions.filter((c) => c !== key))} /> {label}</label>)}
            </div>}
            <button type="submit" disabled={draft.mode === 'custom' && !draft.conditions.length}>저장</button>
          </fieldset>
        </form>
      )}
      {message && <p role="status">{message}</p>}
      {trailingStatus?.updated_at && (
        <p className="muted">최근 갱신 {String(trailingStatus.updated_at).slice(11, 19) || trailingStatus.updated_at}</p>
      )}
      <ul aria-label="종목별 트레일링 상태">
        {rows.map((r) => <li key={r.book + r.code}>
          {r.code} {r.name} · {r.book === 'live' ? '실전' : r.book === 'paper-normal' ? '가상 Normal' : '가상 Extended'} ·
          {' '}<b className="tag">{phase[r.phase] ?? r.phase}</b> · 최고가 {won(r.peak)} · 방어선 {won(r.line)} · 평가 {(r.observed_at || '').slice(11, 19) || '—'}
        </li>)}
      </ul>
    </details>
  );
}
