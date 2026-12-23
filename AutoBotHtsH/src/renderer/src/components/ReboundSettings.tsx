// Update log
// - [2026-12-24] type=feat owner=antigravity - [안 1] 상단 4탭(기본·감시대상 / 반등 유형 / 필수·추세·가점 / 시스템·지표) +
//   반등 유형 2×2 카드형 아코디언, MA5 각도 % 환산 미리보기, 가점 5항목 배점표, 전일 분봉 이어붙임 안내,
//   저점 낮아짐 RSI 상승 다이버전스 예외(lowerLow.divExempt), 마지막 순회 소요시간(passMs) 및 조회 최소 대기 추정 표시
// - [2026-12-21] type=feat owner=claude (user) the history tab's chart = the chart window (embed); its settings in opts.chart
// - [2026-12-09] type=feat (user 2026-12-09: 팝업 유지 시간 = 계속 유지 / N 초, default 10 s - alert.autoCloseSec 0 = 계속 유지)
// - [2026-12-04] type=feat (추가 유형: 모멘텀 전환 (참고) - on / off (default off), bars, MACD zero distance, RSI cap, popup option)
// - [2026-11-21] type=feat (☰ > 반등 감시 설정 (user 2026-11-21): the rebound watcher is set here instead of editing config.json by hand -
//   on / off, the watchlist tab to watch (pick one or make it), the symbols of that tab (add / remove, same list as the watchlist
//   window), every threshold of the detector, the alert, polling and session hours, the indicator periods. 저장 writes
//   %APPDATA%\<app>\rebound\config.json through the main process (values out of range fall back to the defaults there); the
//   watcher uses it from the next minute. Also: defaults, test popup, open the folder)
// - [2026-11-22] type=feat (Tabs: 설정 / 히스토리 (alerts shown so far, ReboundPanels.HistoryTab) / 카카오톡 (send alerts to the user's own
//   KakaoTalk, ReboundPanels.KakaoTab). "팝업 유지 시간" = alert.autoCloseSec)
// - [2026-11-23] type=feat (user 2026-11-23: shown as a normal MDI window (ReboundWindow, window type 'rebound') like the other windows
//   instead of a dialog over the whole app - the tab is kept in the window options; 닫기 closes the window)
// - [2026-11-24] type=feat (section "고점 낮아짐 (우하향) 확인": lowerHigh.block (default off = shown only), divExempt, pivotBars,
//   rangeBars, minDropPct, minTicks)

import { useEffect, useMemo, useState } from 'react';
import { newGroupId, useStore, WATCH_MAX, type Win } from '../store';
import { SymbolSearch } from './SymbolSearch';
import { BONUS_KEYS, BONUS_LABEL, REBOUND_DEFAULTS, type BonusKey, type ReboundConfig } from '../../../shared/rebound';
import type { ReboundStatus } from '../../../preload/index';
import { HistoryTab, KakaoTab, type ReboundChart } from './ReboundPanels';

type Tab = 'settings' | 'history' | 'kakao';
type SubTab = 'basic' | 'setups' | 'rules' | 'system';

type Kind = 'num' | 'bool' | 'method' | 'hold';
interface Field {
  path: string;
  label: string;
  hint?: string;
  kind?: Kind;
  unit?: string;
}
interface Section {
  title: string;
  desc?: string;
  note?: string;
  toggle?: string;
  fields: Field[];
}
interface SetupCardDef {
  key: 'vTurn' | 'pullback' | 'vwapHold' | 'momentum';
  title: string;
  desc: string;
  note: string;
  toggle: string;
  core: Field[];
  detail: Field[];
}

const SUB_TABS: [SubTab, string][] = [
  ['basic', '기본·감시대상'],
  ['setups', '반등 유형'],
  ['rules', '필수·추세·가점'],
  ['system', '시스템·지표'],
];

const ALERT_FIELDS: Field[] = [
  { path: 'alert.autoCloseSec', label: '팝업 유지 시간', kind: 'hold', hint: '자동으로 닫힌 알람은 히스토리에 미확인으로 남습니다' },
  { path: 'alert.cooldownMin', label: '같은 종목 다시 알림까지', unit: '분' },
  { path: 'alert.sound', label: '알림음', kind: 'bool' },
  { path: 'alert.maxPopups', label: '화면에 두는 팝업 수', unit: '개' },
  { path: 'alert.requireAboveVwap', label: '현재가가 VWAP 위일 때만 알림', kind: 'bool', hint: '켜면 실시간 현재가 ≥ VWAP 일 때만 알림(미만·시세실패 차단). 끄면 바닥 반등 초입·V자 반전 등 VWAP 아래 반등도 알림 (VWAP 지지 반등은 봉 조건에서 이미 VWAP 위 확인)' },
];

const SETUP_CARDS: SetupCardDef[] = [
  {
    key: 'vTurn',
    title: 'V자 반전',
    desc: '거래량 터진 저점 봉 뒤 고가·MA5 위 회복',
    note: '거래량이 터진 장중 저점 봉 뒤, 그 봉 고가와 MA5 위로 종가 회복. 기본 꺼짐.',
    toggle: 'setups.vTurn.on',
    core: [
      { path: 'setups.vTurn.bars', label: '저점 봉 뒤 회복 기한', unit: '봉 안' },
      { path: 'setups.vTurn.volMult', label: '저점 봉 거래량 배수', unit: '배 이상', hint: '앞 봉 평균 대비, 그리고 앞 20봉 중 최대' },
      { path: 'setups.vTurn.minFallPct', label: '저점까지 낙폭', unit: '% 이상', hint: '앞 30봉 최고가 -> 저점 봉 저가' },
    ],
    detail: [
      { path: 'setups.vTurn.minBouncePct', label: '저점 대비 반등', unit: '% 이상' },
      { path: 'setups.openSkipMin', label: '장 시작 직후 저점 봉 제외', unit: '분' },
    ],
  },
  {
    key: 'pullback',
    title: '눌림목 반등',
    desc: '상승 뒤 20~50% 눌림 후 MA5·MA20 회복',
    note: '상승 뒤 20~50% 되돌림(VWAP 위 유지, MA5 가 MA20 까지 내려옴, 눌림 구간 거래량 감소) 후 종가가 MA5·MA20 회복.',
    toggle: 'setups.pullback.on',
    core: [
      { path: 'setups.pullback.legMinPct', label: '앞선 상승폭', unit: '% 이상' },
      { path: 'setups.pullback.retraceMin', label: '되돌림 하한', unit: '비율' },
      { path: 'setups.pullback.retraceMax', label: '되돌림 상한', unit: '비율' },
      { path: 'setups.pullback.trigVolMult', label: '회복 봉 거래량', unit: '배 이상 (0=끔)', hint: '앞 봉 평균 대비. 데드캣 방지를 위해 1.2~1.5배 권장' },
    ],
    detail: [
      { path: 'setups.pullback.legWindow', label: '상승·눌림 탐색 범위', unit: '봉' },
      { path: 'setups.pullback.minBars', label: '고점 뒤 최소 경과', unit: '봉' },
      { path: 'setups.pullback.vwapTolPct', label: 'VWAP 아래 허용', unit: '%', hint: 'VWAP 지지 반등(0.6%)보다 좁게 유지해 추세 훼손 눌림을 배제' },
      { path: 'setups.pullback.volDryMax', label: '눌림 구간 거래량', unit: '배 이하 (0=끔)', hint: '상승 구간 평균 거래량 대비 - 눌림이 상승보다 조용해야 합니다' },
    ],
  },
  {
    key: 'vwapHold',
    title: 'VWAP 지지 반등',
    desc: 'VWAP 를 건드린 뒤 다시 VWAP·MA5 위 마감',
    note: 'VWAP 위에 있던 주가가 거래량과 함께 VWAP 를 건드리고 다시 VWAP·MA5 위로 마감.',
    toggle: 'setups.vwapHold.on',
    core: [
      { path: 'setups.vwapHold.sessionAboveMin', label: '당일 종가 중 VWAP 위', unit: '이상 (0~1)', hint: '장 시작부터 건드리기 전까지, 0=끔. 횡보 후 돌파도 포함하려면 0.65~0.70 검토' },
      { path: 'setups.vwapHold.volMult', label: '이탈 봉 거래량 배수', unit: '배 이상', hint: '1분봉에서 3배는 엄격하므로 필요 시 2.0배 내외 검토' },
      { path: 'setups.vwapHold.trigVolMult', label: '회복 봉 거래량', unit: '배 이상 (0=끔)', hint: '앞 봉 평균 대비' },
    ],
    detail: [
      { path: 'setups.vwapHold.aboveWindow', label: '직전 확인 범위', unit: '봉' },
      { path: 'setups.vwapHold.aboveMin', label: '그중 VWAP 위 비율', unit: '이상 (0~1)' },
      { path: 'setups.vwapHold.dipBars', label: '건드린 뒤 회복 기한', unit: '봉 안' },
      { path: 'setups.vwapHold.maxUnderPct', label: '아래로 이탈 허용', unit: '% 이하' },
    ],
  },
  {
    key: 'momentum',
    title: '모멘텀 전환 (참고)',
    desc: 'VWAP 회복·접근 또는 MA5·MA20 상향 교차',
    note: '완료 봉 종가가 VWAP 허용 범위에 있을 때 감지합니다. 참고용 알람이며 카카오톡은 보내지 않습니다 (팝업은 옵션).',
    toggle: 'setups.momentum.on',
    core: [
      { path: 'setups.momentum.rsiMax', label: 'RSI 상한', unit: '이하' },
      { path: 'setups.momentum.maxVwapPct', label: 'VWAP 위 최대 이격', unit: '% 이하' },
      { path: 'setups.momentum.popup', label: '팝업도 띄우기', kind: 'bool', hint: '끄면 히스토리에만 남습니다 (소리 · 카카오톡 없음)' },
    ],
    detail: [
      { path: 'setups.momentum.bars', label: 'MA 교차용 MACD 돌파 기한', unit: '봉 안' },
      { path: 'setups.momentum.zeroPct', label: 'MA 교차용 MACD 0선 거리', unit: '% 이내' },
      { path: 'setups.momentum.maxBelowVwapPct', label: 'VWAP 아래 최대 이격', unit: '% 이하', hint: '0이면 VWAP 아래 종가를 제외합니다' },
    ],
  },
];

const PLUNGE_SECTION: Section = {
  title: '급락 선행',
  desc: '거래량 실린 급락 봉 또는 갭 하락',
  fields: [
    { path: 'plunge.window', label: '찾는 범위', unit: '봉', hint: '최근 몇 봉 안에서 급락 봉을 찾을지' },
    { path: 'plunge.dropPct', label: '1봉 하락률', unit: '% 이하', hint: '전봉 종가 대비 (음수)' },
    { path: 'plunge.wickRatio', label: '아랫꼬리 / 몸통', unit: '배 이상', hint: '하락률 대신 인정하는 긴 아랫꼬리' },
    { path: 'plunge.wickMinPct', label: '아랫꼬리 최소 길이', unit: '% (가격 대비)' },
    { path: 'plunge.volMult', label: '거래량 배수', unit: '배 이상', hint: '앞 봉들의 평균 거래량 대비' },
    { path: 'plunge.volWindow', label: '평균 거래량 범위', unit: '봉' },
    { path: 'plunge.maxFallPct', label: '낙폭 한도 (악재성 급락 제외)', unit: '% (0 = 제한 없음)', hint: '급락 봉 앞 최고가 -> 급락 봉 저가 낙폭이 이보다 크면 감지하지 않음' },
    { path: 'plunge.fallWindow', label: '낙폭을 재는 범위', unit: '봉' },
    { path: 'plunge.gapPct', label: '갭 하락 시가 인정', unit: '% 이하 (0 = 끔)', hint: '급락 봉이 없을 때, 당일 첫 봉 시가가 전봉 종가보다 이만큼 낮게 시작했으면 급락 선행으로 인정 (음수). 급락 봉은 시가 이후 최저가 봉' },
  ],
};

const CROSS_SECTION: Section = {
  title: '상향 돌파 · 골든크로스',
  desc: 'RSI · MACD · DI+ 돌파, MA5/MA20 골든크로스',
  fields: [
    { path: 'lookback', label: '돌파 인정 범위', unit: '봉', hint: 'RSI / MACD / DI / MA5-MA20 돌파가 최근 몇 봉 안에 있어야 하는지' },
    { path: 'recent', label: '유지 확인 범위', unit: '봉' },
    { path: 'recentMin', label: '그중 위에 있어야 하는 봉 수', unit: '봉 이상', hint: 'RSI > 시그널, DI+ > DI-' },
    { path: 'requireCurrentAbove', label: '현재 봉도 위에 있어야 함', kind: 'bool' },
    { path: 'rsi.min', label: 'RSI 하한', hint: '바닥 초입을 더 일찍 잡으려면 30~35 검토 (기본 45)' },
    { path: 'rsi.max', label: 'RSI 상한', hint: '과매수 전' },
    { path: 'macd.oscRising', label: 'MACD 오실레이터 연속 확대', unit: '봉' },
    { path: 'minBars', label: '판정에 필요한 봉 수', unit: '봉', hint: '지표 안정화 (실전·조회 일수 2일 이상일 때 전일 분봉 포함)' },
  ],
};

const ANGLE_SECTION: Section = {
  title: 'MA5 각도',
  desc: 'MA5 기울기 = atan(1봉당 % 변화 × K)',
  fields: [
    { path: 'angle.min', label: 'MA5 각도', unit: '° 이상' },
    { path: 'angle.k', label: '각도 배율 K', hint: '각도 = atan(1봉당 % 변화 × K)' },
    { path: 'angle.lag', label: '각도 비교 간격', unit: '봉 전' },
  ],
};

const BONUS_ITEMS: { key: BonusKey; desc: string }[] = [
  { key: 'adxTurn', desc: '최근 구간 ADX 저점이 앞 고점보다 하락폭 이상 낮고 반등 (DI+ > DI- 일 때만)' },
  { key: 'maLong', desc: '종가가 MA60/MA120 근접(%) 이내이거나 최근 돌파 후 위 유지' },
  { key: 'bbSqueeze', desc: '볼린저 밴드 폭이 급락 봉 시점보다 축소되고 종가 ≥ 중심선' },
  { key: 'ichimoku', desc: '일목 전환선 > 기준선이고 종가가 구름대 하단 이상' },
  { key: 'macdZero', desc: '|MACD| ≤ 주가×기준% 또는 최근 N봉 내 0선 상향 돌파 유지' },
];

const BONUS_SECTION: Section = {
  title: '가점 기준',
  desc: '5개 중 기준 점수 이상이면 알림 (각 1점, 총 5점 만점)',
  fields: [
    { path: 'bonus.minScore', label: '알림 기준 점수', unit: '점 이상 (5점 만점)' },
    { path: 'bonus.adxTroughBars', label: 'ADX 바닥 인정 범위', unit: '봉 안' },
    { path: 'bonus.adxDropMin', label: 'ADX 앞 고점 대비 하락폭', unit: '이상' },
    { path: 'bonus.maNearPct', label: 'MA60 / MA120 근접', unit: '% 이내', hint: '1분봉 호가 노이즈를 고려해 0.4~0.5% 완화 검토 (기본 0.2%)' },
    { path: 'bonus.macdZeroPct', label: 'MACD 0선 근처', unit: '% (가격 대비)' },
    { path: 'bonus.macdZeroBars', label: 'MACD 0선 돌파 인정 범위', unit: '봉 안' },
  ],
};

const TREND_SECTIONS: Section[] = [
  {
    title: '고점 낮아짐',
    desc: 'H1 > H2 > 현재 고점이면 표시',
    fields: [
      { path: 'lowerHigh.block', label: '고점 낮아짐이면 알림 안 보냄', kind: 'bool', hint: '끄면 표시만 합니다 (기본)' },
      { path: 'lowerHigh.divExempt', label: 'RSI 상승 다이버전스면 그래도 알림', kind: 'bool', hint: '급락 저점이 H1~H2 사이 저점보다 낮은데 RSI 는 더 높을 때' },
      { path: 'lowerHigh.pivotBars', label: '전고점 판정', unit: '봉 (좌우)', hint: '좌우로 이만큼의 봉보다 높은 봉을 전고점으로 봅니다' },
      { path: 'lowerHigh.rangeBars', label: '전고점 찾는 범위', unit: '봉 (같은 날·같은 장)' },
      { path: 'lowerHigh.minDropPct', label: '낮아짐으로 보는 최소 차이', unit: '% 이상', hint: 'H1 -> H2, H2 -> 현재 고점 각각' },
      { path: 'lowerHigh.minTicks', label: '그리고 최소 호가 차이', unit: '틱 이상' },
      { path: 'lowerHigh.spikeCut', label: '한 봉만 튄 꼬리(돌출)는 고점·저점에서 제외', kind: 'bool', hint: '꼬리가 자기 몸통과 앞뒤 봉의 고가(저가)를 모두 넘으면 그 셋 중 가장 높은(낮은) 값으로 봅니다' },
    ],
  },
  {
    title: '저점 낮아짐',
    desc: 'L1 > L2 > 현재 저점이면 표시 - 전저점 판정·범위·최소 차이는 위와 같음',
    fields: [
      { path: 'lowerLow.block', label: '저점 낮아짐이면 알림 안 보냄', kind: 'bool', hint: '켜면 감지 기록에만 남깁니다 (기본, 재알림 대기 시간도 쓰지 않음)' },
      { path: 'lowerLow.divExempt', label: 'RSI 상승 다이버전스면 그래도 알림', kind: 'bool', hint: '현재 저점이 전저점(L2)보다 낮은데 RSI 는 더 높을 때 (쌍바닥 언더슈팅 예외)' },
    ],
  },
];

const STAGE_SECTION: Section = {
  title: '단계 판단 표시',
  desc: '① 낌새 → ② 확인 → ③ 추세',
  toggle: 'stage.on',
  fields: [
    { path: 'stage.on', label: '단계 판단 표시', kind: 'bool' },
    { path: 'stage.bars', label: '낌새 · 확인을 찾는 범위', unit: '봉 (당일)' },
    { path: 'stage.volMult', label: '낌새: 거래량 급증', unit: '배 이상 (0 = 끔)', hint: '앞 봉들의 평균 거래량 대비 (평균 범위는 급락 선행의 "평균 거래량 범위")' },
    { path: 'stage.require', label: '바닥 반등 초입은 3단계 모두 충족일 때만 알림', kind: 'bool', hint: '끄면 표시만 합니다 (기본). 추가 유형에는 적용하지 않습니다' },
  ],
};

const SYSTEM_SECTIONS: Section[] = [
  {
    title: '장 경계 제외',
    desc: '시간대 처음·끝 구간은 감지 안 함',
    note: '각 운영 시간대의 처음 / 마지막 구간은 감지하지 않고 급락 봉으로도 치지 않습니다 (0 = 끔). KRX 는 연속매매가 끝나는 15:20 기준으로 세고, 15:20~15:30 동시호가는 0 이어도 항상 제외합니다.',
    fields: [
      { path: 'edge.openMin', label: '시작 후', unit: '분' },
      { path: 'edge.closeMin', label: '끝나기 전', unit: '분' },
      { path: 'edge.preOpenMin', label: 'NXT 프리마켓 시작 후', unit: '분', hint: '프리마켓(08:00~08:50)은 짧아서 따로 둡니다' },
      { path: 'edge.preCloseMin', label: 'NXT 프리마켓 끝나기 전', unit: '분' },
    ],
  },
  {
    title: 'API 조회 · 재시도',
    desc: '분봉 조회 시점 · 간격 · 재시도',
    fields: [
      { path: 'poll.delaySec', label: '매분 조회 시점', unit: '초', hint: 'KIS 1분봉 확정 지연을 고려해 누락 시 3~4초 검토' },
      { path: 'poll.days', label: '분봉 조회 일수', unit: '일', hint: '전일 분봉으로 지표를 안정시킴 (2일 이상 권장)' },
      { path: 'poll.gapMs', label: '종목 사이 간격', unit: 'ms', hint: 'KIS 클라이언트 초당 한도(실전 8req/s, 모의 2req/s)와 별도로 추가 대기' },
      { path: 'poll.tabReloadSec', label: '탭 다시 읽기', unit: '초마다' },
      { path: 'poll.retries', label: '조회 재시도', unit: '회' },
      { path: 'poll.backoffMs', label: '재시도 첫 대기', unit: 'ms (매번 2배)' },
    ],
  },
  {
    title: '차트 공통 지표 (필수·가점 핵심)',
    desc: 'RSI · MACD · DMI/ADX - 차트 지표 설정과 같게',
    fields: [
      { path: 'indicator.rsiPeriod', label: 'RSI 기간' },
      { path: 'indicator.rsiSignal', label: 'RSI 시그널' },
      { path: 'indicator.rsiMethod', label: 'RSI 방식', kind: 'method' },
      { path: 'indicator.macdFast', label: 'MACD 단기' },
      { path: 'indicator.macdSlow', label: 'MACD 장기' },
      { path: 'indicator.macdSignal', label: 'MACD 시그널' },
      { path: 'indicator.adxPeriod', label: 'DMI / ADX 기간' },
      { path: 'indicator.adxMethod', label: 'DMI / ADX 방식', kind: 'method' },
    ],
  },
  {
    title: '가점 전용 지표 (볼린저 · 일목균형표)',
    desc: '차트 표시뿐 아니라 가점(bbSqueeze · ichimoku) 계산에 사용됩니다',
    note: '볼린저 밴드는 "볼린저 폭 축소 + 중심선 위" 가점에, 일목균형표는 "전환선>기준선 + 구름 안/위" 가점에 실제 사용됩니다.',
    fields: [
      { path: 'indicator.bbPeriod', label: '볼린저 기간' },
      { path: 'indicator.bbMult', label: '볼린저 배수' },
      { path: 'indicator.ichiTenkan', label: '일목 전환선' },
      { path: 'indicator.ichiKijun', label: '일목 기준선' },
      { path: 'indicator.ichiSenkouB', label: '일목 선행스팬 B' },
      { path: 'indicator.ichiShift', label: '일목 선행 이동', unit: '봉' },
    ],
  },
];

const SUB_TAB_PATHS: Record<SubTab, string[]> = {
  basic: ['tab', 'sessions.krx', 'sessions.nxtPre', 'sessions.nxtAfter', ...ALERT_FIELDS.map((f) => f.path)],
  setups: ['setups.enabled', ...SETUP_CARDS.flatMap((c) => [c.toggle, ...c.core.map((f) => f.path), ...c.detail.map((f) => f.path)])],
  rules: [
    ...PLUNGE_SECTION.fields.map((f) => f.path),
    ...CROSS_SECTION.fields.map((f) => f.path),
    ...ANGLE_SECTION.fields.map((f) => f.path),
    ...BONUS_SECTION.fields.map((f) => f.path),
    ...TREND_SECTIONS.flatMap((s) => s.fields.map((f) => f.path)),
    ...STAGE_SECTION.fields.map((f) => f.path),
  ],
  system: SYSTEM_SECTIONS.flatMap((s) => s.fields.map((f) => f.path)),
};

/** [2026-12-04] a small on / off switch (the settings cards) */
function Switch({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      className={`rb-switch ${on ? 'on' : ''}`}
      onClick={(e) => (e.preventDefault(), onChange(!on))}
    >
      <i />
    </button>
  );
}

type Obj = Record<string, unknown>;
const getAt = (o: unknown, path: string): unknown => path.split('.').reduce<unknown>((a, k) => (a && typeof a === 'object' ? (a as Obj)[k] : undefined), o);
function setAt<T>(o: T, path: string, v: unknown): T {
  const keys = path.split('.');
  const out = { ...(o as Obj) };
  let cur = out;
  keys.slice(0, -1).forEach((k) => {
    cur[k] = { ...(cur[k] as Obj) };
    cur = cur[k] as Obj;
  });
  cur[keys[keys.length - 1]] = v;
  return out as T;
}

const STATE: Record<ReboundStatus['state'], string> = { off: '꺼짐', rest: '장 시간 밖 (대기)', login: 'KIS 로그인 대기', notab: '탭 없음', run: '감시 중' };
const SESSION_LABEL: Record<'krx' | 'nxtPre' | 'nxtAfter', string> = { krx: 'KRX 정규장', nxtPre: 'NXT 프리마켓', nxtAfter: 'NXT 애프터마켓' };

function Names({ codes, onRemove }: { codes: string[]; onRemove: (code: string) => void }) {
  const [names, setNames] = useState<Record<string, string>>({});
  useEffect(() => {
    let live = true;
    void Promise.all(codes.map((c) => window.hts.symbol(c).then((m) => [c, m?.name || ''] as const))).then((r) => live && setNames(Object.fromEntries(r)));
    return () => {
      live = false;
    };
  }, [codes.join()]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!codes.length) return <p className="muted small">종목이 없습니다. 아래에서 추가하세요.</p>;
  return (
    <div className="rb-codes">
      {codes.map((c) => (
        <span key={c} className="rb-code">
          {names[c] || c} <i>{c}</i>
          <button type="button" title="이 탭에서 빼기" onClick={() => onRemove(c)}>
            ×
          </button>
        </span>
      ))}
    </div>
  );
}

/** [2026-11-23] the MDI window 'rebound' */
export function ReboundWindow({ win }: { win: Win }) {
  const setOpts = useStore((s) => s.setOpts);
  const close = useStore((s) => s.close);
  const tab = (['settings', 'history', 'kakao'] as Tab[]).includes(win.opts.tab as Tab) ? (win.opts.tab as Tab) : 'settings';
  const focus = typeof win.opts.histFocus === 'string' ? `${win.opts.histFocus}@${String(win.opts.histFocusAt ?? '')}` : '';
  // [2026-12-21] the history tab's chart (the chart window inside this window): its settings are kept with this window
  const chart: ReboundChart = {
    opts: win.opts.chart && typeof win.opts.chart === 'object' ? (win.opts.chart as Record<string, unknown>) : undefined,
    put: (o) => setOpts(win.id, { chart: o }),
  };
  return <ReboundSettings tab={tab} setTab={(t) => setOpts(win.id, { tab: t })} onClose={() => close(win.id)} focus={focus} chart={chart} />;
}

export function ReboundSettings({ onClose, tab, setTab, focus = '', chart }: { onClose: () => void; tab: Tab; setTab: (t: Tab) => void; focus?: string; chart?: ReboundChart }) {
  const [bandsEl, setBandsEl] = useState<HTMLElement | null>(null); // the tab row slot of the history tab's probability chips
  const watch = useStore((s) => s.watch);
  const setWatch = useStore((s) => s.setWatch);
  const [cfg, setCfg] = useState<ReboundConfig | null>(null);
  const [saved, setSaved] = useState('');
  const [st, setSt] = useState<ReboundStatus | null>(null);
  const [msg, setMsg] = useState('');
  const [changing, setChanging] = useState(false);
  const [subTab, setSubTab] = useState<SubTab>('basic');
  const [watchOpen, setWatchOpen] = useState(false);
  const [openDetails, setOpenDetails] = useState<Record<string, boolean>>({});

  useEffect(() => {
    void window.hts.reboundConfig().then((c) => (setCfg(c), setSaved(JSON.stringify({ ...c, enabled: false }))));
    void window.hts.reboundStatus().then(setSt);
    const off = window.hts.onReboundStatus(setSt);
    return () => void off();
  }, []);
  const tabName = cfg?.tab.trim() || '';
  const group = useMemo(() => watch.find((g) => g.name.trim().toLowerCase() === tabName.toLowerCase()), [watch, tabName]);
  if (!cfg) return null;
  const dirty = JSON.stringify({ ...cfg, enabled: false }) !== saved;
  const set = (path: string, v: unknown) => (setCfg(setAt(cfg, path, v)), setMsg(''));

  const enable = async (on: boolean) => {
    setChanging(true);
    try {
      setSt(await window.hts.reboundEnable(on));
      setMsg('');
    } catch {
      setMsg('반등 알림을 바꾸지 못했습니다.');
    } finally {
      setChanging(false);
    }
  };
  const save = async () => {
    const draft = { ...cfg, enabled: st?.enabled ?? cfg.enabled };
    setChanging(true);
    try {
      const r = await window.hts.reboundSaveConfig(draft);
      setCfg(r.config);
      setSaved(JSON.stringify({ ...r.config, enabled: false }));
      setSt(r.status);
      setMsg(JSON.stringify(r.config) === JSON.stringify(draft) ? '저장했습니다. 다음 분부터 적용됩니다.' : '저장했습니다. 범위를 벗어난 값은 기본값으로 바뀌었습니다.');
    } catch {
      setMsg('반등 감시 설정을 저장하지 못했습니다.');
    } finally {
      setChanging(false);
    }
  };
  // the symbol list is the watchlist tab itself: changes are kept at once (like the watchlist window)
  const editCodes = (codes: string[]) => {
    if (!group) return;
    setWatch(watch.map((g) => (g.id === group.id ? { ...g, codes } : g)));
    void window.hts.reboundRefresh();
  };
  const makeTab = () => {
    if (!tabName) return;
    setWatch([...watch, { id: newGroupId(), name: tabName, codes: [] }]);
    void window.hts.reboundRefresh();
  };

  const input = (f: Field) => {
    const v = getAt(cfg, f.path);
    if (f.kind === 'bool') return <Switch on={!!v} onChange={(x) => set(f.path, x)} />;
    if (f.kind === 'hold') {
      // alert.autoCloseSec: 0 = 계속 유지, N > 0 = N 초 뒤 닫힘 (empty while typing = NaN -> the default on save)
      const n = v as number;
      const keep = Number.isFinite(n) && n <= 0;
      return (
        <span className="rb-hold">
          <select id="rb-popup-mode" value={keep ? 'keep' : 'sec'} onChange={(e) => set(f.path, e.target.value === 'keep' ? 0 : n > 0 ? n : REBOUND_DEFAULTS.alert.autoCloseSec)}>
            <option value="keep">계속 유지</option>
            <option value="sec">초 지정</option>
          </select>
          {!keep && (
            <>
              <input aria-label="팝업 유지 시간(초)" type="number" min={1} step={1} value={Number.isFinite(n) ? n : ''} onChange={(e) => set(f.path, e.target.value === '' ? NaN : Number(e.target.value))} />
              <span className="muted">초</span>
            </>
          )}
        </span>
      );
    }
    if (f.kind === 'method')
      return (
        <select value={String(v)} onChange={(e) => set(f.path, e.target.value)}>
          <option value="mts">MTS 방식 (차트 기본)</option>
          <option value="wilder">Wilder 방식</option>
        </select>
      );
    const n = v as number;
    return <input type="number" step="any" value={Number.isFinite(n) ? n : ''} onChange={(e) => set(f.path, e.target.value === '' ? NaN : Number(e.target.value))} />;
  };
  const changed = (f: Field) => getAt(cfg, f.path) !== getAt(REBOUND_DEFAULTS, f.path);
  const pathChanged = (path: string) => JSON.stringify(getAt(cfg, path)) !== JSON.stringify(getAt(REBOUND_DEFAULTS, path));
  const subTabChanged = (k: SubTab) => SUB_TAB_PATHS[k].some(pathChanged);
  const toggleDetail = (key: string) => setOpenDetails((prev) => ({ ...prev, [key]: !prev[key] }));

  const renderField = (f: Field) => (
    <label key={f.path} className={`rb-field2 ${changed(f) ? 'changed' : ''}`} title={`${f.hint ? `${f.hint}\n` : ''}기본값: ${String(getAt(REBOUND_DEFAULTS, f.path))}`}>
      <span>{f.label}</span>
      {input(f)}
      <em>{f.unit || ''}</em>
    </label>
  );

  const renderCard = (s: Section, extra?: React.ReactNode) => {
    const rest = s.fields.filter((f) => f.path !== s.toggle);
    const off = !!s.toggle && !getAt(cfg, s.toggle);
    return (
      <div key={s.title} className={`rb-card ${off ? 'off' : ''}`}>
        <div className="rb-card-head" title={s.note}>
          {s.toggle && <Switch on={!off} onChange={(v) => set(s.toggle!, v)} />}
          <b className={s.toggle && changed({ path: s.toggle, label: '' }) ? 'changed' : ''}>{s.title}</b>
          <span className="muted small">{off ? `꺼져 있음 · 설정 ${rest.length}개` : s.desc || ''}</span>
        </div>
        {!off && (
          <>
            {rest.length > 0 && <div className="rb-grid2">{rest.map(renderField)}</div>}
            {extra}
          </>
        )}
      </div>
    );
  };

  // MA5 각도 live % 환산
  const angleMin = cfg.angle.min;
  const angleK = cfg.angle.k;
  const angleLag = cfg.angle.lag;
  const angleValid = Number.isFinite(angleMin) && Number.isFinite(angleK) && angleK > 0 && Number.isFinite(angleLag) && angleLag > 0;
  const perBarPct = angleValid ? Math.tan((angleMin * Math.PI) / 180) / angleK : NaN;
  const lagTotalPct = angleValid ? perBarPct * angleLag : NaN;
  const fmtPct = (x: number) => (Number.isFinite(x) ? `${x >= 0 ? '+' : ''}${x.toFixed(3)}%` : '-');

  // 조회 최소 대기 추정
  const watchCount = group ? group.codes.length : st?.codes ?? 0;
  const gapMs = Number.isFinite(cfg.poll.gapMs) && cfg.poll.gapMs > 0 ? cfg.poll.gapMs : 0;
  const minFloorSec = (watchCount * gapMs) / 1000;

  return (
    <div className="rb-dialog rb-win">
      <nav className="rb-tabs">
        <span className="seg">
          {([['settings', '설정'], ['history', '히스토리'], ['kakao', '카카오톡']] as [Tab, string][]).map(([k, label]) => (
            <button key={k} type="button" className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>
              {label}
            </button>
          ))}
        </span>
        {tab === 'history' ? <span className="rb-tab-extra" ref={setBandsEl} /> : <span className="muted small rb-sub">감지·알림 전용 - 주문은 내지 않습니다</span>}
      </nav>
      {tab === 'history' && <HistoryTab focus={focus} bandsEl={bandsEl} chart={chart} />}
      {tab === 'kakao' && <KakaoTab enabled={cfg.alert.kakao} onEnabled={(on) => set('alert.kakao', on)} />}
      <div className="rb-body" style={tab === 'settings' ? undefined : { display: 'none' }}>
        <section className="rb-top">
          <label className="check rb-onoff">
            <input type="checkbox" role="switch" checked={st?.enabled ?? cfg.enabled} disabled={!st || changing} onChange={(e) => void enable(e.target.checked)} /> <b>반등 알림</b>
          </label>
          <span className="muted small">즉시 적용</span>
          <span className="muted">
            현재 상태: <b>{st ? STATE[st.enabled ? st.state : 'off'] : '-'}</b>
            {st?.state === 'run' ? ` · ${st.codes}종목` : ''}
            {st?.lastPass ? ` · 마지막 순회 ${new Date(st.lastPass).toLocaleTimeString('ko-KR', { hour12: false })}${st.passMs !== undefined ? ` (${(st.passMs / 1000).toFixed(1)}초)` : ''}` : ''}
            {st ? ` · 알림 ${st.alerts}회` : ''}
          </span>
          {st?.note && <span className="rb-warn">{st.note}</span>}
        </section>

        <nav className="rb-subtabs" aria-label="반등감시 설정 분류">
          {SUB_TABS.map(([k, label]) => (
            <button key={k} type="button" className={subTab === k ? 'on' : ''} onClick={() => setSubTab(k)}>
              {label}
              {subTabChanged(k) && <i className="rb-subtab-dot" title="기본값에서 변경된 설정이 있습니다" />}
            </button>
          ))}
        </nav>

        {subTab === 'basic' && (
          <>
            <section className="rb-group">
              <h3>감시 대상</h3>
              <div className="rb-cards">
                <div className="rb-card rb-watch-bar">
                  <div className="rb-watch-summary">
                    {group ? (
                      <span>
                        <b>{group.name}</b> {group.codes.length}/{WATCH_MAX}종목 감시 중
                      </span>
                    ) : (
                      <span className="rb-warn">
                        관심종목에 "{tabName}" 탭이 없습니다. 탭을 고르거나 만들어야 감시가 시작됩니다.
                      </span>
                    )}
                    <select aria-label="감시할 관심종목 탭 선택" value={group ? group.name : ''} onChange={(e) => e.target.value && set('tab', e.target.value)}>
                      <option value="">{group ? '' : '(없는 탭)'}</option>
                      {watch.map((g) => (
                        <option key={g.id} value={g.name}>
                          {g.name} ({g.codes.length})
                        </option>
                      ))}
                    </select>
                    {!group && tabName && (
                      <button type="button" onClick={makeTab} title="관심종목에 이 이름의 빈 탭을 만듭니다">
                        "{tabName}" 탭 만들기
                      </button>
                    )}
                    <button type="button" className="rb-card-detail-btn" onClick={() => setWatchOpen((v) => !v)}>
                      {watchOpen ? '접기' : '목록 펼치기 / 편집'}
                    </button>
                  </div>
                  {watchOpen && (
                    <div className="rb-card-detail">
                      <p className="muted small">아래에서 고른 관심종목 탭을 감시합니다. ALARM에는 오늘 반등 알림이 발생한 종목이 자동으로 모입니다.</p>
                      <div className="rb-row">
                        <label>
                          관심종목 탭 이름
                          <input type="text" value={cfg.tab} maxLength={20} onChange={(e) => set('tab', e.target.value)} />
                        </label>
                      </div>
                      {group && (
                        <>
                          <p className="muted small">
                            "{group.name}" 탭의 종목 {group.codes.length}/{WATCH_MAX} - 여기서 바꾸면 관심(목록) 창에도 바로 반영됩니다.
                            {group.src ? ` 이 탭은 ${group.src} 파일에서 만든 탭이라 파일이 바뀌면 목록이 다시 맞춰집니다.` : ''}
                          </p>
                          <Names codes={group.codes} onRemove={(c) => editCodes(group.codes.filter((x) => x !== c))} />
                          <div className="rb-add">
                            <SymbolSearch compact placeholder="종목 추가: 종목명 / 코드 / 초성" onPick={(c) => !group.codes.includes(c) && group.codes.length < WATCH_MAX && editCodes([...group.codes, c])} />
                          </div>
                        </>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </section>

            <section className="rb-group">
              <h3>운영 시간 (평일, KST)</h3>
              <div className="rb-cards">
                <div className="rb-card">
                  <div className="rb-row">
                    {(['krx', 'nxtPre', 'nxtAfter'] as const).map((k) => {
                      const w = cfg.sessions[k];
                      return (
                        <label key={k} className="rb-session">
                          <span>
                            {k !== 'krx' && <input type="checkbox" checked={!!w} onChange={(e) => set(`sessions.${k}`, e.target.checked ? REBOUND_DEFAULTS.sessions[k] : null)} />} {SESSION_LABEL[k]}
                          </span>
                          {w ? (
                            <span>
                              <input type="time" value={w[0].padStart(5, '0')} onChange={(e) => e.target.value && set(`sessions.${k}`, [e.target.value, w[1]])} /> ~{' '}
                              <input type="time" value={w[1].padStart(5, '0')} onChange={(e) => e.target.value && set(`sessions.${k}`, [w[0], e.target.value])} />
                            </span>
                          ) : (
                            <span className="muted">감시 안 함</span>
                          )}
                        </label>
                      );
                    })}
                  </div>
                  <p className="muted small">NXT 시간에는 NXT 거래 종목만 조회합니다.</p>
                </div>
              </div>
            </section>

            <section className="rb-group">
              <h3>알림 · 팝업</h3>
              <div className="rb-cards">
                <div className="rb-card">
                  <div className="rb-grid2">{ALERT_FIELDS.map(renderField)}</div>
                  <p className="muted small">팝업 유지 시간 기본 {REBOUND_DEFAULTS.alert.autoCloseSec}초 · 자동으로 닫힌 알람은 히스토리에 미확인으로 남습니다.</p>
                </div>
              </div>
            </section>
          </>
        )}

        {subTab === 'setups' && (
          <section className="rb-group">
            <h3>추가 유형 (정규장 전용)</h3>
            <p className="muted small">바닥 반등 초입(필수 조건 + 가점)에 해당하지 않아도 아래 유형 중 하나면 감지합니다. 알림 쿨다운은 종목·유형별로 따로 셉니다.</p>
            <div className="rb-cards">
              <div className={`rb-card ${!cfg.setups.enabled ? 'off' : ''}`}>
                <div className="rb-card-head">
                  <Switch on={cfg.setups.enabled} onChange={(v) => set('setups.enabled', v)} />
                  <b className={changed({ path: 'setups.enabled', label: '' }) ? 'changed' : ''}>추가 유형 감지</b>
                  <span className="muted small">{cfg.setups.enabled ? '켜짐 · 끄면 바닥 반등 초입만 감지' : '꺼져 있음 · 바닥 반등 초입만 감지'}</span>
                </div>
              </div>
              <div className={`rb-setup-grid ${!cfg.setups.enabled ? 'disabled' : ''}`}>
                {SETUP_CARDS.map((card) => {
                  const on = !!getAt(cfg, card.toggle);
                  const expanded = !!openDetails[card.key];
                  const totalFields = card.core.length + card.detail.length;
                  return (
                    <div key={card.key} className={`rb-card ${!on ? 'off' : ''}`}>
                      <div className="rb-card-head" title={card.note}>
                        <Switch on={on} onChange={(v) => set(card.toggle, v)} />
                        <b className={changed({ path: card.toggle, label: '' }) ? 'changed' : ''}>{card.title}</b>
                        <span className="muted small">{on ? card.desc : `꺼져 있음 · 설정 ${totalFields}개`}</span>
                      </div>
                      {on && (
                        <>
                          <div className="rb-setup-fields">{card.core.map(renderField)}</div>
                          <div className="rb-card-detail-bar">
                            <button type="button" className="rb-card-detail-btn" onClick={() => toggleDetail(card.key)}>
                              {expanded ? `상세 접기` : `상세 (${card.detail.length})`}
                            </button>
                          </div>
                          {expanded && <div className="rb-card-detail rb-setup-fields">{card.detail.map(renderField)}</div>}
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </section>
        )}

        {subTab === 'rules' && (
          <>
            <section className="rb-group">
              <h3>필수 조건 (바닥 반등 초입)</h3>
              <p className="muted small">아래가 모두 맞고 가점이 기준 점수 이상이면 바닥 반등 초입으로 감지합니다.</p>
              <div className="rb-cards">
                {renderCard(PLUNGE_SECTION)}
                {renderCard(
                  CROSS_SECTION,
                  <>
                    <p className="rb-info-banner">
                      판정 필요 봉 수({cfg.minBars}봉)는 실전 서버·조회 일수 ≥ 2일 기준 전일 분봉을 이어 붙여 계산합니다. 모의투자 또는 1일 설정 시 장 초반(09:00~12:20) 판정이 불가합니다.
                    </p>
                    {cfg.poll.days < 2 && cfg.minBars > 60 && (
                      <p className="rb-warn small">현재 분봉 조회 일수가 {cfg.poll.days}일이라 오전 중 봉 수 부족({cfg.minBars}봉 미만)으로 감지되지 않습니다.</p>
                    )}
                  </>,
                )}
                {renderCard(
                  ANGLE_SECTION,
                  <div className="rb-angle-preview">
                    환산: 1봉당 <b>{fmtPct(perBarPct)}</b> · {angleLag}봉 누적 <b>{fmtPct(lagTotalPct)}</b> 이상{' '}
                    <span className="muted small">(호가 단위가 큰 종목은 1틱만 올라도 충족될 수 있습니다)</span>
                  </div>,
                )}
              </div>
            </section>

            <section className="rb-group">
              <h3>가점 기준 (5점 만점)</h3>
              <div className="rb-cards">
                {renderCard(
                  BONUS_SECTION,
                  <div className="rb-bonus-table">
                    {BONUS_ITEMS.map((item) => (
                      <div key={item.key} className="rb-bonus-row">
                        <span className="rb-bonus-name">{BONUS_LABEL[item.key]}</span>
                        <span className="muted small">{item.desc}</span>
                        <b>+1점</b>
                      </div>
                    ))}
                  </div>,
                )}
              </div>
            </section>

            <section className="rb-group">
              <h3>추세 구조 (고점·저점 낮아짐 확인)</h3>
              <p className="muted small">급락 전 두 전고점/전저점과 현재 고점/저점이 차례로 낮으면 표시합니다. "알림 안 보냄"을 켜면 기록에만 남기고 재알림 대기 시간을 쓰지 않습니다.</p>
              <div className="rb-cards">{TREND_SECTIONS.map((s) => renderCard(s))}</div>
            </section>

            <section className="rb-group">
              <h3>단계 판단 (낌새 → 확인 → 추세)</h3>
              <p className="muted small">① 낌새: 거래량 급증 + RSI·MACD 상향 돌파 → ② 확인: MA5/MA20 골든크로스 유지 → ③ 추세: 종가 VWAP 위. 모든 감지의 팝업·히스토리에 표시합니다.</p>
              <div className="rb-cards">{renderCard(STAGE_SECTION)}</div>
            </section>
          </>
        )}

        {subTab === 'system' && (
          <section className="rb-group">
            <h3>시스템 · 지표 설정</h3>
            <div className="rb-cards">
              {SYSTEM_SECTIONS.map((s) =>
                renderCard(
                  s,
                  s.title === 'API 조회 · 재시도' ? (
                    <p className="rb-info-banner">
                      현재 감시 {watchCount}종목 × 간격 {gapMs}ms = 최소 대기 <b>{minFloorSec.toFixed(1)}초</b> (+ 네트워크·재시도 지연)
                      {st?.passMs !== undefined ? ` · 직전 실제 순회 ${(st.passMs / 1000).toFixed(1)}초` : ''}
                    </p>
                  ) : undefined,
                ),
              )}
            </div>
          </section>
        )}
      </div>
      <footer>
        <button type="button" onClick={() => void window.hts.reboundOpenDir()} title="config.json 과 감지 기록(detections_YYYYMMDD.csv)이 있는 폴더">
          설정·기록 폴더
        </button>
        <button type="button" onClick={() => void window.hts.reboundTest()} title="예시 팝업을 띄웁니다">
          알람 테스트
        </button>
        <button type="button" onClick={() => (setCfg({ ...REBOUND_DEFAULTS, enabled: cfg.enabled, tab: cfg.tab }), setMsg('기본값을 불러왔습니다. 저장을 눌러야 적용됩니다.'))} title="탭 이름과 켜기/끄기는 그대로 두고 나머지를 기본값으로">
          기본값으로
        </button>
        <span className="rb-msg">{msg || (dirty ? '저장하지 않은 변경이 있습니다.' : '')}</span>
        <button type="button" className="primary" disabled={!dirty || changing} onClick={() => void save()}>
          저장
        </button>
        <button type="button" onClick={onClose}>
          닫기
        </button>
      </footer>
    </div>
  );
}
