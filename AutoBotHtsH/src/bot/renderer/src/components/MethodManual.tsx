// [2026-12-21] (user "각 매매 방식에 대해서 전체적으로 설명서를 추가하자. 설정 부분에 위치") the trading-method manual in the
// bot settings view: what each of the four methods does, where its target symbols come from (the watchlist tabs), the 09:30
// re-evaluation, paper / live and where each is set. Text only - nothing here reads or changes the bot.
// [2026-12-25] (Antigravity agy1 P3) the watchlist tabs are AutoBotHtsH's: in the AutoBotH window (staysHere() false) they are named
// as AutoBotHtsH's, the per-method "관심종목 탭" tag is not shown
import { useState } from 'react';
import { staysHere } from '../showCode';

interface Method {
  name: string;
  aka?: string;
  tab: string;
  what: string[];
  targets: string;
  where: string;
}

const METHODS: Method[] = [
  {
    name: '규칙 매매',
    tab: 'Select',
    what: [
      '봇 설정(r001)의 규칙 매수 조건이 모두 맞으면 매수하고, 매도 조건 · 손절 · 익절 설정대로 청산합니다.',
      '규칙 Normal / Extended 중 하나가 돌고, 가상 매매와 실제 매매 중 하나만 씁니다 (실제 매매 중에는 가상 신규 매수 없음).',
    ],
    targets: '장 마감 후 선별 작업(g002)이 고른 종목 중 앞쪽 최대 25개 + 직접 추가한 종목',
    where: '제어 탭 → 규칙 매매 카드 (켜기 · 실행 대상 · 매매 시간 · 조건값)',
  },
  {
    name: 'Edge AI 매매',
    tab: 'EdgeAI',
    what: [
      '장 마감 후 학습한 모델(Edge AI)이 종목별 상승 확률을 매기고, 기준을 넘는 종목을 매수합니다.',
      '청산 방식도 과거 데이터로 학습한 값을 씁니다. 가상 매매는 적응형 청산 엔진으로 청산합니다.',
    ],
    targets: '선별 작업(g060)의 Edge AI 순위 앞쪽 최대 50개',
    where: '제어 탭 → Edge AI 매매 카드 · 작업 탭 (학습)',
  },
  {
    name: 'VWAP 매매',
    tab: 'VWAP',
    what: [
      '당일 거래량 가중 평균가(VWAP)를 기준으로, VWAP 위 추세(또는 설정에 따라 VWAP 아래 저점 반등)에서 매수합니다.',
      '청산은 VWAP 매도 설정을 따르고, 실전 보유분은 적응형 청산 엔진이 청산합니다. 하루 매수 횟수와 실전 주문 한도가 있습니다.',
    ],
    targets:
      '선별 작업(g060)의 VWAP 조건 통과 종목. 통과 종목이 적으면 조건 일부만 조금 못 미친 종목(VWAP 위 비율 50% 이상, 종가 > VWAP)으로 최대 20개까지 채움 (보고서에 "보충" 표시)',
    where: '제어 탭 → VWAP 매매 카드',
  },
  {
    name: 'VRM 매매',
    aka: 'VWAP 회복 모멘텀',
    tab: 'VRM',
    what: [
      'VRM = VWAP 회복 모멘텀. 1분봉에서 가격이 VWAP 근처로 회복하고 MA5 · MA20 · MA60, 일목 구름, RSI, MACD 전환 신호가 함께 맞으면 매수합니다.',
      '실제 매매로 두면 VWAP 실전 장부 · 주문 한도 · 청산 설정을 VWAP 매매와 함께 씁니다.',
      '과거 117일 백테스트에서 거래당 평균 -0.62% 였습니다 (12-20). 실전 전환은 사용자 승인으로만 합니다.',
    ],
    targets: '기본: VWAP 대상 목록을 그대로 따라감 + VRM 탭에 직접 추가한 종목 - VRM 탭에서 뺀 종목. 따라가기를 끄면 VRM 탭 종목만',
    where: '제어 탭 → VRM 매매 카드 (켜기 · 실행 대상 · 대상 종목 따라가기 · 조건값)',
  },
];

export function MethodManual() {
  const [open, setOpen] = useState(false);
  return (
    <section className="method-manual">
      <details open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
        <summary>
          <h3 className="inline">매매 방식 설명서 (규칙 · Edge AI · VWAP · VRM)</h3>
        </summary>
        <h4>공통</h4>
        <ul>
          <li>
            대상 종목은 <b>전 거래일 데이터</b>로 장 마감 후 고르고(선별 작업), 구성 적용 때 각 방식 목록과 감시목록에 저장합니다.{' '}
            {staysHere() ? '앱의' : 'AutoBotHtsH 의'} 관심종목 탭: 규칙 매매 = <b>Select</b>, Edge AI 매매 = <b>EdgeAI</b>, VWAP 매매 = <b>VWAP</b>, VRM 매매 = <b>VRM</b>.
          </li>
          <li>
            방식마다 <b>예비 종목</b>(최대 10개)도 감시목록 뒤쪽에 함께 넣습니다. 예비 종목은 매수 대상이 아니며, 09:30 재평가 때만 씁니다.
          </li>
          <li>
            <b>09:30 재평가</b>: 당일 09:30까지의 거래량(20일 평균 대비), 종목 등락 - 시장 등락, 종목이 속한 테마의 강도, 시장 방향(KODEX
            200 / 코스닥150)으로 대상과 예비 종목을 다시 점수 매기고, 기준보다 약한 대상을 더 나은 예비 종목으로 바꿉니다 (방식별 최대 30%,
            직접 추가한 종목은 빼지 않음). 봇 재시작 없이 바로 적용되며 결과는 runtime/data/&lt;날짜&gt;/_&lt;날짜&gt;_open_reeval.md 에
            남습니다. 점수의 가중치는 과거 데이터로 검증되지 않았습니다. 끄기: 봇 설정 OPEN_REEVAL_ENABLED.
          </li>
          <li>방식마다 가상 매매와 실제 매매 중 하나만 씁니다. 실제 매매 중인 방식은 가상 신규 매수를 하지 않습니다.</li>
          <li>앱은 직접 주문하지 않습니다. 설정은 서버(r016)를 통해서만 바뀌고, 대부분은 r003 다음 시작부터 적용됩니다.</li>
        </ul>
        {METHODS.map((m) => (
          <div key={m.name} className="mm-method">
            <h4>
              {m.name}
              {m.aka ? ` (${m.aka})` : ''} {staysHere() && <span className="muted small">관심종목 탭: {m.tab}</span>}
            </h4>
            <ul>
              {m.what.map((t) => (
                <li key={t}>{t}</li>
              ))}
              <li>
                <b>대상 종목</b>: {m.targets}
              </li>
              <li>
                <b>설정 위치</b>: {m.where}
              </li>
            </ul>
          </div>
        ))}
      </details>
    </section>
  );
}
