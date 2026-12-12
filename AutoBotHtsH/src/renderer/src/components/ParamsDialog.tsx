// Update log
// - [2026-11-30] type=refactor (The indicator period dialog moved here from windows/ChartWindow.tsx unchanged - the index window
//   uses it too)
// - [2026-12-12] type=feat (user) moving-average lines to draw: 5/20/60/120/200/300/400 check boxes (default 5/20/60/200)
import { useState } from 'react';
import { FloatPop } from './FloatPop';
import { FRACTION_PARAMS, HTS_PARAMS, MA_PERIODS, MA_WIDTH_MAX, normalizeParams, type CalcMethod, type IndicatorParams } from '../../../shared/indicators';

type NumParam = { [K in keyof IndicatorParams]: IndicatorParams[K] extends number ? K : never }[keyof IndicatorParams];
type MethodParam = { [K in keyof IndicatorParams]: IndicatorParams[K] extends CalcMethod ? K : never }[keyof IndicatorParams];
const PARAM_FIELDS: [NumParam, string][] = [
  ['bbPeriod', '볼린저 기간'],
  ['bbMult', '볼린저 배수(σ)'],
  ['rsiPeriod', 'RSI 기간'],
  ['rsiSignal', 'RSI 시그널'],
  ['macdFast', 'MACD 단기'],
  ['macdSlow', 'MACD 장기'],
  ['macdSignal', 'MACD 시그널'],
  ['adxPeriod', 'ADX 기간'],
  ['stochK', '스토캐스틱 %K'],
  ['stochD', '스토캐스틱 %D'],
  ['williamsR', 'Williams %R'],
  ['williamsD', 'Williams %D'],
  ['mfiPeriod', 'MFI 기간'],
  ['obvMa', 'OBV 이동평균'],
  ['ichiTenkan', '일목 전환선'],
  ['ichiKijun', '일목 기준선'],
  ['ichiSenkouB', '일목 선행스팬B'],
  ['ichiShift', '일목 선행 이동'],
  ['envPeriod', '엔벨로프 기간'],
  ['envPct', '엔벨로프 폭(%)'],
  ['donchian', '가격채널 기간'],
  ['sarStep', 'SAR 가속'],
  ['sarMax', 'SAR 최대'],
  ['cciPeriod', 'CCI 기간'],
  ['atrPeriod', 'ATR 기간'],
  ['rocPeriod', 'ROC 기간'],
  ['rocSignal', 'ROC 시그널'],
  ['trixPeriod', 'TRIX 기간'],
  ['trixSignal', 'TRIX 시그널'],
  ['disparity', '이격도 기간'],
  ['psyPeriod', '심리도 기간'],
];
/** fractional parameters (step / minimum) */
const FRACTION: Partial<Record<NumParam, number>> = FRACTION_PARAMS;
const METHOD_FIELDS: [MethodParam, string][] = [
  ['rsiMethod', 'RSI 계산'],
  ['adxMethod', 'ADX 계산'],
];

export function ParamsDialog({ value, onSave, onClose }: { value: IndicatorParams; onSave: (p: IndicatorParams) => void; onClose: () => void }) {
  const [p, setP] = useState<IndicatorParams>(() => normalizeParams(value)); // [2026-12-12] a saved set without maPeriods gets the default
  return (
    <FloatPop tag="div" className="popover params" onMouseDown={(e) => e.stopPropagation()}>
      <h4>지표 기간 설정</h4>
      <div className="params-ma">
        <span>이동평균선</span>
        {MA_PERIODS.map((n) => (
          <span key={n} className="ma-item">
            <label>
              <input
                type="checkbox"
                checked={p.maPeriods.includes(n)}
                onChange={(e) => setP({ ...p, maPeriods: e.target.checked ? [...p.maPeriods, n].sort((a, b) => a - b) : p.maPeriods.filter((x) => x !== n) })}
              />
              {n}
            </label>
            {/* [2026-12-12] (user) the line's thickness, 1 = the normal line */}
            <select
              title={`MA${n} 선 두께`}
              value={p.maWidths[String(n)] ?? 1}
              disabled={!p.maPeriods.includes(n)}
              onChange={(e) => setP({ ...p, maWidths: { ...p.maWidths, [String(n)]: Number(e.target.value) } })}
            >
              {Array.from({ length: MA_WIDTH_MAX }, (_, i) => i + 1).map((w) => (
                <option key={w} value={w}>
                  {w}
                </option>
              ))}
            </select>
          </span>
        ))}
      </div>
      <div className="params-grid">
        {PARAM_FIELDS.map(([k, label]) => (
          <label key={k}>
            {label}
            <input type="number" min={FRACTION[k] ?? 1} step={FRACTION[k] ?? 1} value={p[k]} onChange={(e) => setP({ ...p, [k]: Math.max(FRACTION[k] ?? 1, Number(e.target.value) || (FRACTION[k] ?? 1)) })} />
          </label>
        ))}
        {METHOD_FIELDS.map(([k, label]) => (
          <label key={k}>
            {label}
            <select value={p[k]} onChange={(e) => setP({ ...p, [k]: e.target.value as CalcMethod })}>
              <option value="mts">MTS 방식</option>
              <option value="wilder">Wilder (봇)</option>
            </select>
          </label>
        ))}
      </div>
      <div className="actions">
        <button className="primary" onClick={() => (onSave(normalizeParams(p)), onClose())}>
          적용
        </button>
        <button onClick={() => setP(normalizeParams(undefined))}>기본값</button>
        <button onClick={onClose}>닫기</button>
      </div>
    </FloatPop>
  );
}
