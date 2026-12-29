/*
 * Update log
 * - [2026-11-09] type=fix - RSI / ADX tooltips name the calculation method (MTS / Wilder) and the ADX guide line (MTS 20, Wilder 25)
 * - [2026-11-06] type=feat - Indicator check boxes shared by the timeline price chart and the chart tab: overlays (MA, Bollinger,
 *   Ichimoku, VWAP - intraday only) and panes (RSI, MACD, ADX, stochastic, Williams %R, MFI, OBV); tooltips name the bot constants
 *   whose periods are used
 * - [2026-11-06] type=feat - (HtsH copy) tooltips from the chart's current indicator periods (no bot wording)
 * - [2026-11-06] type=feat - (HtsH) tooltips of the new indicators (Envelope, price channel, Parabolic SAR, CCI, ATR, ROC, TRIX,
 *   disparity, psychological line)
 * - [2026-11-20] type=feat - 투자자 누적 (개인 / 외국인 / 기관 cumulative net buying; day / week / month / year charts only)
 * - [2026-11-21] type=feat - 거래량 check box (props volume / onVolume) at the head of the pane group: the volume area on / off
 * - [2026-11-30] type=feat - titles: tooltips that replace the default ones (the index window's 투자자 누적 is in 억원)
 * - [2026-11-30] type=feat - 등락 종목 (the index window's rising / falling stock counts, recorded by the app)
 * - [2026-11-30] type=feat - 상한·하한 / 신고·신저 / ADR (index window, recorded by the app; ADR day..year only); intradayOk: keys
 *   that stay enabled on minute charts although they are day-only elsewhere (the index window's 투자자 누적 = today's recorded totals)
 * - [2026-11-30] type=feat - 프로그램 (the index window's program trading net buying: day..year cumulative, minute charts today's running total)
 */

import { DAY_ONLY_PANES, HTS_PARAMS, INDICATOR_LABEL, MA_DEFAULT, OSCILLATORS, OVERLAYS, type IndicatorKey, type IndicatorParams } from '../../../shared/indicators';
import type { ChartKind } from '../../../shared/price';

export function indicatorTitle(k: IndicatorKey, P: IndicatorParams = HTS_PARAMS): string {
  switch (k) {
    case 'ma': { // [2026-12-12] (Antigravity) an older params object without maPeriods = the default periods
      const ma = P.maPeriods ?? MA_DEFAULT;
      return `이동평균선 ${ma.length ? ma.join('/') : '(선택 없음)'} (단순, 지표 설정에서 기간 선택)`;
    }
    case 'bb': return `볼린저 밴드 ${P.bbPeriod}, ${P.bbMult}σ`;
    case 'ichimoku': return `일목균형표 전환 ${P.ichiTenkan} / 기준 ${P.ichiKijun} / 선행B ${P.ichiSenkouB}, 선행 ${P.ichiShift}봉`;
    case 'vwap': return 'VWAP - 당일 누적 (종가×거래량) / 거래량 (분봉·틱봉만)';
    case 'vprofile': return '매물대 - 화면에 보이는 봉의 거래량을 가격대별로 합친 막대 (봉 안에서는 저가~고가에 고르게 나눈 추정값). 가장 두꺼운 가격대는 진하게, 비중과 함께 표시';
    case 'rsi': return P.rsiMethod === 'wilder' ? `RSI ${P.rsiPeriod} (Wilder), 시그널 ${P.rsiSignal} (단순평균)` : `RSI ${P.rsiPeriod} (MTS 방식 - 단순평균), 시그널 ${P.rsiSignal} (지수평균), 시그널선 교차 = 매수/매도`;
    case 'macd': return `MACD ${P.macdFast}/${P.macdSlow}/${P.macdSignal}`;
    case 'adx': return `ADX ${P.adxPeriod} + DI+/DI- (${P.adxMethod === 'wilder' ? 'Wilder' : 'MTS 방식 - 지수평균'}), 기준선 ${P.adxMethod === 'wilder' ? 25 : 20}`;
    case 'stoch': return `스토캐스틱 %K ${P.stochK} / %D ${P.stochD}`;
    case 'williams': return `Williams %R ${P.williamsR} / %D ${P.williamsD}`;
    case 'mfi': return `MFI ${P.mfiPeriod}`;
    case 'obv': return `OBV - 당일(세션) 누적, MA ${P.obvMa}`;
    case 'env': return `엔벨로프 ${P.envPeriod}일 이동평균 ±${P.envPct}%`;
    case 'donchian': return `가격채널 - 직전 ${P.donchian}봉 최고가 / 최저가`;
    case 'sar': return `Parabolic SAR 가속 ${P.sarStep} / 최대 ${P.sarMax} (상승 추세 빨강 점, 하락 추세 파랑 점)`;
    case 'cci': return `CCI ${P.cciPeriod}, 기준선 ±100`;
    case 'atr': return `ATR ${P.atrPeriod} (Wilder) - 변동성`;
    case 'roc': return `ROC ${P.rocPeriod}봉 변화율(%), 시그널 ${P.rocSignal}`;
    case 'trix': return `TRIX ${P.trixPeriod} (3중 지수이동평균 변화율), 시그널 ${P.trixSignal}`;
    case 'disparity': return `이격도 - 종가 / ${P.disparity}일 이동평균 × 100`;
    case 'psy': return `심리도 - 최근 ${P.psyPeriod}봉 중 상승 봉 비율(%), 기준 25 / 75`;
    case 'investor': return '투자자 누적 순매수(주) - 개인 / 외국인 / 기관, 1개월·3개월·6개월·1년 중 선택 (일·주·월·년봉만)';
    case 'funds': return '증시자금 (억원) - 고객예탁금 / 신용융자 잔고, 일별 (KIS 국내 증시자금 종합, 2~3 영업일 늦게 발표). 일·주·월·년봉만';
    case 'amount': return '거래대금 (억원) - 이 지수 시장의 일별 거래대금 합 (최근 약 300 거래일, 오늘은 지금까지). 일·주·월·년봉만';
    case 'basis': return '베이시스 - 코스피200 선물 - 코스피200 지수 (양수 콘탱고, 음수 백워데이션)';
    case 'limits': return '상한가 · 하한가 종목 수 - 앱이 켜진 동안 기록한 값 (분봉은 오늘, 일·주·월·년봉은 기록한 날)';
    case 'highlow': return '신고가 · 신저가 종목 수 (KIS 신고·신저 근접 순위, 거래 있는 종목) - 한 번에 30개까지라 30 은 30개 이상. 앱이 기록한 값';
    case 'adr': return 'ADR 등락비율 - 최근 20 거래일 상승 종목 수 합 / 하락 종목 수 합 x 100 (120 이상 과열, 75 이하 침체). 앱이 기록한 날이 20일 쌓여야 표시 (일·주·월·년봉만)';
    case 'breadth': return '등락 종목 수 - 상승 / 하락 / 차이(상승-하락). KIS 는 지금 값만 주므로 앱이 켜진 동안 기록한 값 (분봉은 오늘, 일·주·월·년봉은 기록한 날만)';
    case 'program': return '프로그램 순매수(억원) - 전체 / 비차익 / 차익. 일·주·월·년봉은 1개월·3개월·6개월·1년 누적, 분봉은 오늘 장중 누계';
  }
}

export function IndicatorToggles({ value, onChange, kind, keys, params, volume, onVolume, titles, intradayOk }: { value: IndicatorKey[]; onChange: (v: IndicatorKey[]) => void; kind: ChartKind; keys?: IndicatorKey[]; params?: IndicatorParams; volume?: boolean; onVolume?: (on: boolean) => void; titles?: Partial<Record<IndicatorKey, string>>; intradayOk?: IndicatorKey[] }) {
  const order = [...OVERLAYS, ...OSCILLATORS].filter((k) => !keys || keys.includes(k));
  const intraday = kind === 'tick' || kind === 'min';
  return (
    <span className="ind-toggles">
      {order.map((k, j) => {
        const firstPane = j > 0 && OSCILLATORS.includes(k) && OVERLAYS.includes(order[j - 1]);
        const item = (
        <label key={k} className={`check ${firstPane && !onVolume ? 'sep' : ''}`} title={titles?.[k] ?? indicatorTitle(k, params)}>
          <input
            type="checkbox"
            disabled={(k === 'vwap' && !intraday) || (DAY_ONLY_PANES.includes(k) && intraday && !intradayOk?.includes(k))}
            checked={value.includes(k)}
            onChange={(e) => onChange(e.target.checked ? order.filter((x) => x === k || value.includes(x)) : value.filter((x) => x !== k))}
          />{' '}
          {INDICATOR_LABEL[k]}
        </label>
        );
        if (!firstPane || !onVolume) return item;
        return [
          <label key="volume" className="check sep" title="거래량 칸 - 가격 칸 아래 (칸 사이 경계를 끌어 높이 조절)">
            <input type="checkbox" checked={volume ?? true} onChange={(e) => onVolume(e.target.checked)} /> 거래량
          </label>,
          item,
        ];
      })}
    </span>
  );
}
