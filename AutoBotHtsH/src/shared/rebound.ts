/*
 * Update log
 * - [2026-11-21] type=feat - "바닥 반등 초입" (bottom-rebound start) detector on 1-minute bars (user 2026-11-21): a plunge bar on heavy
 *   volume whose low holds, then RSI / MACD / DMI / MA5-MA20 crossing up in the last N bars with MA5 rising at an angle, plus a score
 *   of six optional conditions. detectRebound() is a pure function of the completed bars and the config (no API, no GUI) - the
 *   poller (main/reboundPoller.ts), the replay (main/reboundReplay.ts) and the tests call the same function. Indicators come from
 *   shared/indicators.ts, the code the chart draws with, so the values equal the chart's for the same parameters. Detection and
 *   alert only: there is no order code
 * - [2026-11-21] type=feat - Two more rules after a random replay check (user 2026-11-21): (1) requireCurrentAbove - RSI > signal and
 *   DI+ > DI- must also hold on the judged bar itself (a bar that had already turned down still passed "3 of the last 5");
 *   (2) edge - the first edge.openMin and the last edge.closeMin minutes of each session window are left out: a plunge bar there
 *   does not count and a bar there is not detected (opening / closing volume passes the "3x volume" test by itself -
 *   161390 09:13 from a 09:02 bar, 236200 15:42 across the close)
 * - [2026-11-21] type=feat - plunge.maxFallPct / fallWindow (user 2026-11-21): a crash is not a "plunge before a rebound" - when
 *   the fall from the highest high of the fallWindow bars up to the plunge bar down to its low is deeper than maxFallPct,
 *   condition A fails (003010 혜인 2026-11-13: -17 % in 12 minutes, detected at 11:38, went on falling).
 * - [2026-11-23] type=feat - plunge.gapPct (user 2026-11-23: 008770 호텔신라 opened 2.4 % under the previous close at 08:00 and
 *   rebounded, nothing was detected - an overnight gap is no single plunge bar): when no plunge bar is found and the day's first
 *   bar opened gapPct or more under the previous bar's close and is still within plunge.window, the gap counts as the plunge -
 *   its bar is the lowest low since the open (findGapPlunge). No volume test (the opening bar is always heavy) and the session
 *   edge does not exclude it; the crash limit (maxFallPct) and the edge rule for the judged bar still apply. 0 = off
 * - [2026-11-23] type=feat - edge.preOpenMin / preCloseMin (user 2026-11-23): the NXT pre-market window (08:00 - 08:50) has its own,
 *   shorter edges (5 / 5 minutes) - with 15 / 15 only 08:15 - 08:35 of its 50 minutes was judged. KRX and the after-market keep
 *   edge.openMin / closeMin
 * - [2026-11-22] type=feat - alert.kakao (send each alert's summary to the user's own KakaoTalk, off by default), alertSummary()
 *   (the text of that message, at most 200 characters), alert.autoCloseSec default 0 -> 60 (-> 10 on 2026-12-09, user): a popup that closes by itself leaves
 *   the alert unread and the title bar counts it Default 8 %: of 36 sampled alerts the next deepest falls were -6.8 / -5.4 / -5.2 %. 0 = no limit
 * - [2026-11-24] type=feat - Lower highs (downtrend) check (user 2026-11-24, Codex review "수정 후 채택"): lowerHighs() - the last two
 *   swing highs before the plunge bar (H1, H2) and the high of the rebound since it (Hc). H1 > H2 > Hc, each step at least
 *   lowerHigh.minDropPct % and minTicks KRX ticks lower = 'lh' (the rebound is still under a falling sequence of highs).
 *   Swing high = a run of equal highs (the last bar of the run stands for it) higher than pivotBars bars on each side, all of them in
 *   the judged bar's own KST day and session window, centred within rangeBars bars; fewer than two = 'na'. Also: RSI bullish
 *   divergence (the plunge low under the lowest low between H1 and H2 while RSI on the plunge bar is higher). Always computed and
 *   shown (popup / history / CSV); res.lowerHigh.blocked only when lowerHigh.block (default off) - the poller then logs the detection
 *   without an alert. hit itself is unchanged
 * - [2026-11-25] type=feat - Three more setups beside the classic "바닥 반등 초입" (user 2026-11-25, 377300 카카오페이 chart: 09:15 /
 *   09:41 / 12:07 were not detected - none of them is a plunge followed by five indicator crossings): detectSetups() -
 *   vTurn "V자 반전" (a climax-volume bar makes the session's low, a bar within setups.vTurn.bars closes above that bar's high and
 *   MA5), pullback "눌림목 반등" (a leg up, a 20-62 % pullback that holds above VWAP and brings MA5 down to MA20, then the first
 *   close back above MA5 and MA20), vwapHold "VWAP 지지 반등" (price above VWAP dips to / under it on heavy volume and closes back
 *   above VWAP and MA5). res.setups holds every check, res.setup the one that made the hit when the classic detector did not.
 *   The judged bar still must not be in a session edge; the climax bar of vTurn may be (after setups.openSkipMin minutes).
 *   Alert cooldown is per kind (cooldownKey) - 09:15 V and 09:41 pullback of one symbol are both alerted
 * - [2026-11-25] type=feat - pullback made stricter (user 2026-11-25: too many alerts - 0.56 per symbol-day of the 66 cached symbols):
 *   legMinPct 2 -> 3, retraceMax 0.62 -> 0.5, and two volume tests - volDryMax (mean volume of the pullback bars at most 0.8 x that
 *   of the leg bars: the pullback is quieter than the rise) and trigVolMult (the recovery bar's volume at least 1 x the mean of the
 *   plunge.volWindow bars before it). 0 switches either off. The same replay gives 0.07 per symbol-day; 377300 09:41 still passes
 * - [2026-11-25] type=feat - vwapHold made stricter (user 2026-11-25; 0.37 per symbol-day, the most frequent kind): sessionAboveMin
 *   (of the session's closes before the dip at least 85 % above VWAP - VWAP was support all day, not a line the price keeps
 *   crossing) and trigVolMult (the recovery bar's volume at least 1.5 x the mean of the plunge.volWindow bars before it). 0 switches
 *   either off. The same replay gives 0.07 per symbol-day; 377300 12:07 still passes (92 %, 3.4 x)
 * - [2026-12-09] type=fix - momentum uses the VWAP reclaim or MA5/MA20 cross bar and requires the close above VWAP.
 * - [2026-12-04] type=feat - momentum "모멘텀 전환 (참고)" (user 2026-12-04, 122640 예스티 09:14: RSI / MACD / DI+ all crossed up
 *   with no plunge before, then +7 %): RSI > signal, MACD > signal and DI+ > DI- each crossed within setups.momentum.bars bars and
 *   all hold on the judged bar, the MACD cross within zeroPct % of the price from the zero line, RSI <= rsiMax, close > MA5 > MA20,
 *   MA5 angle >= angle.min. A REFERENCE kind, off by default: the replay of 643 symbol-days (11-18 ~ 12-03) gave 1.56 per symbol-day
 *   with no edge over a random bar (30-minute best +0.69 % vs +0.75 %), so a hit is only kept in the history - no popup unless
 *   setups.momentum.popup, never KakaoTalk (isReference). Lowest priority: another kind of the same bar wins
 * - [2026-12-06] type=fix - popup review (user 2026-12-06, two 모멘텀 전환 / V자 반전 popups): (1) no plunge -> the RSI / MACD / DI /
 *   MA notes, 볼린저 and 추세 구조 say "급락 없음 - 판단 안 함" (they said "돌파 없음" / "급락 뒤 봉 없음" while 모멘텀 showed the crossings);
 *   (2) a re-cross is labelled "(재돌파, 첫 돌파 HH:MM)" (conds, 모멘텀) and 단계 판단 shows "첫 돌파" plus the last one; (3) the MACD zero
 *   line notes name their base (모멘텀: the cross bar, setups.momentum.zeroPct; 가점: now, bonus.macdZeroPct) - two settings, not one
 *   rule; (4) fall / volume figures name their window (fallWindow / volWindow), VWAP 지지 shows the dip bar's own VWAP;
 *   (5) 눌림목 deeper than the leg = "상승 시작점 아래로 하락"; (6) stageSummary ("2/3 - ③ 추세 미충족").
 *   Decisions: (7) inEdge - KRX continuous trading ends 15:20: the closing edge counts back from 15:20 and 15:20 - 15:30 (closing
 *   auction) is edge (a 15:15 bar was judged); (8) ADX 바닥 후 반등 only while DI+ > DI- (ADX has no direction); (9) 반등 구간 거래량
 *   감소 removed (compared with the plunge bar, itself >= plunge.volMult x the mean - nearly always met) and bonus.minScore 3 -> 2
 *   (a saved setting keeps its value); (10) MA60/120 label "MA60 또는 MA120 돌파·근접" (what it measures)
 */

import { adx, bollinger, ichimoku, macd, normalizeParams, rsi, sma, vwap, HTS_PARAMS, type CalcMethod, type IndicatorParams, type Series } from './indicators';
import type { Bar } from './price';

export interface ReboundConfig {
  /** master switch of the watcher */
  enabled: boolean;
  /** name of the watchlist tab to watch (case and outer spaces ignored) */
  tab: string;
  /** indicator parameters - the chart's defaults (HTS_PARAMS); change them together with the chart settings */
  indicator: {
    rsiPeriod: number;
    rsiSignal: number;
    /** 'mts' = the chart default (Korean MTS / HTS), 'wilder' = Wilder smoothing + simple-mean signal */
    rsiMethod: CalcMethod;
    macdFast: number;
    macdSlow: number;
    macdSignal: number;
    adxPeriod: number;
    adxMethod: CalcMethod;
    bbPeriod: number;
    bbMult: number;
    ichiTenkan: number;
    ichiKijun: number;
    ichiSenkouB: number;
    ichiShift: number;
  };
  /** completed bars needed before anything is judged (indicator warm-up) */
  minBars: number;
  /** N: the crossings must have happened within the last N bars */
  lookback: number;
  /** M and the count: of the last M bars at least `recentMin` keep RSI > signal / DI+ > DI- */
  recent: number;
  recentMin: number;
  /** RSI > signal and DI+ > DI- must hold on the judged bar too */
  requireCurrentAbove: boolean;
  /** minutes left out at the start / end of each session window (0 = none): no plunge bar and no detection there */
  /** [2026-11-23] preOpenMin / preCloseMin: the same for the NXT pre-market window (sessions.nxtPre) */
  edge: { openMin: number; closeMin: number; preOpenMin: number; preCloseMin: number };
  plunge: {
    /** the plunge bar is within the last `window` bars */
    window: number;
    /** close vs the previous close, percent (<= this) ... */
    dropPct: number;
    /** ... or lower wick >= wickRatio x body, the wick being at least wickMinPct of the price */
    wickRatio: number;
    wickMinPct: number;
    /** volume >= volMult x the mean volume of the `volWindow` bars before it */
    volWindow: number;
    volMult: number;
    /** the fall into the plunge bar (highest high of the `fallWindow` bars up to it -> its low), percent; deeper than maxFallPct = a crash, not judged (0 = no limit) */
    fallWindow: number;
    maxFallPct: number;
    /** [2026-11-23] gap-down open: the day's first bar opening this much (percent, negative) or more under the previous close counts as
     *  the plunge when there is no plunge bar (0 = off) */
    gapPct: number;
  };
  rsi: { min: number; max: number };
  macd: {
    /** the oscillator (MACD - signal) grew on each of the last `oscRising` bars */
    oscRising: number;
  };
  /** MA5 angle: slope = (MA5 - MA5[lag]) / MA5[lag] * 100 / lag (% per bar), angle = atan(slope * k) in degrees */
  angle: { lag: number; k: number; min: number };
  bonus: {
    /** alert when the score reaches this */
    minScore: number;
    /** ADX: its low of the last N bars is within the last `adxTroughBars` bars, at least adxDropMin below the high before it */
    adxTroughBars: number;
    adxDropMin: number;
    /** close within maNearPct % of MA60 / MA120 */
    maNearPct: number;
    /** |MACD| <= macdZeroPct % of the price, or MACD crossed above 0 within macdZeroBars bars */
    macdZeroPct: number;
    macdZeroBars: number;
  };
  poll: {
    /** seconds after the minute turns (the previous bar is complete) */
    delaySec: number;
    /** trading days of minutes to load (the previous day warms the indicators up) */
    days: number;
    /** pause between two symbols, ms (the KIS client itself keeps the per-second limit) */
    gapMs: number;
    /** re-read the watchlist tab every this many seconds */
    tabReloadSec: number;
    /** tries per symbol and the first back-off (doubled each time) */
    retries: number;
    backoffMs: number;
  };
  /** [2026-11-24] lower highs (downtrend) check - always shown; block = no alert for 'lh' (detection still logged) */
  lowerHigh: {
    block: boolean;
    /** with block: an 'lh' detection with an RSI bullish divergence is still alerted */
    divExempt: boolean;
    /** swing high = higher than this many completed bars on each side */
    pivotBars: number;
    /** swing highs centred within this many bars before the judged bar */
    rangeBars: number;
    /** each step (H1 -> H2, H2 -> Hc) at least this % lower ... */
    minDropPct: number;
    /** ... and at least this many KRX ticks lower */
    minTicks: number;
    /** [2026-12-14] a single bar's wick sticking out above its own body and both neighbours is cut (cutSpikes) before the highs
     *  (and the lows of lowerLow) are compared */
    spikeCut: boolean;
  };
  /** [2026-12-14] lower lows check (same swing rule, window and steps as lowerHigh): block = no alert for 'll' (detection logged) */
  lowerLow: {
    block: boolean;
    /** [2026-12-24] with block: an 'll' detection with an RSI bullish divergence (Lc < L2 while RSI is higher) is still alerted */
    divExempt: boolean;
  };
  /** [2026-11-25] the extra setups (see the update log); enabled = master switch, each has its own `on` */
  setups: {
    enabled: boolean;
    /** vTurn: a climax bar in the first minutes of a session window is not taken (opening volume) */
    openSkipMin: number;
    vTurn: {
      on: boolean;
      /** the climax bar is within this many bars before the judged bar */
      bars: number;
      /** its volume >= volMult x the mean of plunge.volWindow bars before it, and the highest of the peakBars bars before it */
      volMult: number;
      peakBars: number;
      /** its low is the lowest of the lowWindow bars before it (same session) */
      lowWindow: number;
      /** fall into it (highest high of fallWindow bars -> its low) at least this %, at most plunge.maxFallPct */
      fallWindow: number;
      minFallPct: number;
      /** judged close at least this % above the climax low */
      minBouncePct: number;
    };
    pullback: {
      on: boolean;
      /** the leg (low -> high) and the pullback lie in the last legWindow bars; the leg rises at least legMinPct % */
      legWindow: number;
      legMinPct: number;
      /** pullback depth as a fraction of the leg */
      retraceMin: number;
      retraceMax: number;
      /** bars from the leg high to the judged bar, at least */
      minBars: number;
      /** the pullback low may be this % under VWAP at most */
      vwapTolPct: number;
      /** mean volume of the pullback bars (after the leg high, before the judged bar) <= this x the leg's mean volume (0 = off) */
      volDryMax: number;
      /** the judged bar's volume >= this x the mean of plunge.volWindow bars before it (0 = off) */
      trigVolMult: number;
    };
    vwapHold: {
      on: boolean;
      /** of the aboveWindow bars before the dip at least aboveMin (fraction) closed above VWAP */
      aboveWindow: number;
      aboveMin: number;
      /** the dip (a low at / under VWAP) is within the last dipBars bars, at most maxUnderPct % under VWAP */
      dipBars: number;
      maxUnderPct: number;
      /** a dip bar's volume >= volMult x the mean of plunge.volWindow bars before the dip */
      volMult: number;
      /** of all the session's closes before the dip at least this fraction was above VWAP (0 = off) */
      sessionAboveMin: number;
      /** the judged bar's volume >= this x the mean of plunge.volWindow bars before it (0 = off) */
      trigVolMult: number;
    };
    /** [2026-12-04] 모멘텀 전환 (참고) - off by default, see the update log */
    momentum: {
      on: boolean;
      /** recent MACD up-cross window for the MA5/MA20 entry */
      bars: number;
      /** MACD cross for the MA5/MA20 entry at most this % of price away from zero */
      zeroPct: number;
      /** Maximum close above VWAP in percent */
      maxVwapPct: number;
      /** Maximum close below VWAP in percent */
      maxBelowVwapPct: number;
      /** RSI on the judged bar at most this */
      rsiMax: number;
      /** show a popup too (default: history only) - never KakaoTalk */
      popup: boolean;
    };
  };
  /** [2026-12-04] (user 2026-12-04) 단계 판단: 낌새 (volume surge + RSI and MACD crossed up) -> 확인 (MA5/MA20 golden cross after it)
   *  -> 추세 (close above VWAP). Shown on every detection; require = the classic 바닥 반등 초입 needs all three too */
  stage: {
    on: boolean;
    /** the crossings of 낌새 / 확인 are searched in the last `bars` bars of the KST day */
    bars: number;
    /** 낌새 also needs a bar in that window with volume >= volMult x the mean of plunge.volWindow bars before it (0 = off) -
     *  the watcher reads 1-minute bars only, so this stands in for the tick chart's burst of trades */
    volMult: number;
    require: boolean;
  };
  /** KST "HH:MM" windows; outside all of them (and on weekends) the watcher rests */
  sessions: { krx: [string, string]; nxtPre: [string, string] | null; nxtAfter: [string, string] | null };
  alert: {
    /** the same symbol is not alerted again within this many minutes */
    cooldownMin: number;
    sound: boolean;
    /** close a popup by itself after this many seconds (0 = stays until closed); closed that way the alert stays "unread" */
    autoCloseSec: number;
    /** send a summary of each alert to the user's own KakaoTalk (needs the Kakao login of the settings dialog) */
    kakao: boolean;
    /** popups kept on screen (the oldest closes) */
    maxPopups: number;
    /** [2026-12-24] suppress alert when live quote < VWAP (or quote/VWAP unavailable); off allows classic/V-turn/momentum-below-VWAP alerts */
    requireAboveVwap: boolean;
  };
}

export const REBOUND_DEFAULTS: ReboundConfig = {
  enabled: true,
  tab: 'TEST',
  indicator: {
    rsiPeriod: HTS_PARAMS.rsiPeriod,
    rsiSignal: HTS_PARAMS.rsiSignal,
    rsiMethod: HTS_PARAMS.rsiMethod,
    macdFast: HTS_PARAMS.macdFast,
    macdSlow: HTS_PARAMS.macdSlow,
    macdSignal: HTS_PARAMS.macdSignal,
    adxPeriod: HTS_PARAMS.adxPeriod,
    adxMethod: HTS_PARAMS.adxMethod,
    bbPeriod: HTS_PARAMS.bbPeriod,
    bbMult: HTS_PARAMS.bbMult,
    ichiTenkan: HTS_PARAMS.ichiTenkan,
    ichiKijun: HTS_PARAMS.ichiKijun,
    ichiSenkouB: HTS_PARAMS.ichiSenkouB,
    ichiShift: HTS_PARAMS.ichiShift,
  },
  minBars: 200,
  lookback: 25,
  recent: 5,
  recentMin: 3,
  requireCurrentAbove: true,
  edge: { openMin: 15, closeMin: 15, preOpenMin: 5, preCloseMin: 5 },
  plunge: { window: 40, dropPct: -0.8, wickRatio: 2, wickMinPct: 0.3, volWindow: 60, volMult: 3, fallWindow: 60, maxFallPct: 8, gapPct: -1.5 },
  rsi: { min: 45, max: 68 },
  macd: { oscRising: 3 },
  angle: { lag: 3, k: 10, min: 14 },
  bonus: { minScore: 2, adxTroughBars: 4, adxDropMin: 2, maNearPct: 0.2, macdZeroPct: 0.05, macdZeroBars: 3 },
  lowerHigh: { block: false, divExempt: true, pivotBars: 5, rangeBars: 150, minDropPct: 0.2, minTicks: 2, spikeCut: true },
  lowerLow: { block: true, divExempt: false }, // [2026-12-14] (user 2026-12-14) lower lows -> no rebound alert; [2026-12-24] opt-in divExempt
  poll: { delaySec: 2, days: 2, gapMs: 150, tabReloadSec: 300, retries: 3, backoffMs: 500 },
  setups: {
    enabled: true, // [2026-12-04] (user 2026-12-04) the extra setups on; of the kinds only V자 반전 is off by default
    openSkipMin: 5,
    vTurn: { on: false, bars: 4, volMult: 4, peakBars: 20, lowWindow: 60, fallWindow: 30, minFallPct: 1.5, minBouncePct: 0.6 },
    pullback: { on: true, legWindow: 40, legMinPct: 3, retraceMin: 0.2, retraceMax: 0.5, minBars: 5, vwapTolPct: 0.2, volDryMax: 0.8, trigVolMult: 1 },
    vwapHold: { on: true, aboveWindow: 30, aboveMin: 0.8, dipBars: 6, maxUnderPct: 0.6, volMult: 3, sessionAboveMin: 0.85, trigVolMult: 1.5 },
    momentum: { on: true, bars: 4, zeroPct: 0.15, maxVwapPct: 1, maxBelowVwapPct: 0.2, rsiMax: 70, popup: false },
  },
  stage: { on: true, bars: 30, volMult: 2, require: false },
  sessions: { krx: ['09:00', '15:30'], nxtPre: ['08:00', '08:50'], nxtAfter: ['15:40', '20:00'] },
  alert: { cooldownMin: 30, sound: true, autoCloseSec: 5, kakao: false, maxPopups: 6, requireAboveVwap: true },
};

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

/** a saved config over the defaults: unknown keys are dropped, a value of the wrong type keeps the default */
export function mergeConfig(saved: unknown, base: ReboundConfig = REBOUND_DEFAULTS): ReboundConfig {
  const walk = (def: unknown, got: unknown): unknown => {
    if (isObj(def)) {
      const out: Record<string, unknown> = {};
      for (const k of Object.keys(def)) out[k] = walk(def[k], isObj(got) ? got[k] : undefined);
      return out;
    }
    if (got === undefined) return def;
    if (Array.isArray(def) || def === null) {
      // a session window: ["HH:MM", "HH:MM"] or null (off)
      if (got === null) return null;
      return Array.isArray(got) && got.length === 2 && got.every((x) => typeof x === 'string' && /^\d{1,2}:\d{2}$/.test(x)) ? got : def;
    }
    if (typeof def === 'number') return typeof got === 'number' && Number.isFinite(got) ? got : def;
    if (typeof def === 'boolean') return typeof got === 'boolean' ? got : def;
    if (typeof def === 'string') return typeof got === 'string' && got.trim() ? got : def;
    return def;
  };
  const c = walk(base, saved) as ReboundConfig;
  if (c.indicator.rsiMethod !== 'mts' && c.indicator.rsiMethod !== 'wilder') c.indicator.rsiMethod = base.indicator.rsiMethod;
  if (c.indicator.adxMethod !== 'mts' && c.indicator.adxMethod !== 'wilder') c.indicator.adxMethod = base.indicator.adxMethod;
  return c;
}

export type CondKey = 'plunge' | 'rsi' | 'macd' | 'dmi' | 'ma' | 'angle';
export type BonusKey = 'adxTurn' | 'maLong' | 'bbSqueeze' | 'ichimoku' | 'macdZero';

export const COND_LABEL: Record<CondKey, string> = {
  plunge: '급락 선행',
  rsi: 'RSI 상향 돌파',
  macd: 'MACD 상향 돌파',
  dmi: 'DI+ 상향 돌파',
  ma: 'MA5/MA20 골든크로스',
  angle: 'MA5 각도',
};
export const BONUS_LABEL: Record<BonusKey, string> = {
  adxTurn: 'ADX 바닥 후 반등',
  maLong: 'MA60 또는 MA120 돌파·근접',
  bbSqueeze: '볼린저 폭 축소 + 중심선 위',
  ichimoku: '전환선>기준선 + 구름 안/위',
  macdZero: 'MACD 0선 근처·돌파',
};
/** [2026-12-04] 단계 판단 (user 2026-12-04): 낌새 -> 확인 -> 추세 */
export type StageKey = 'sign' | 'confirm' | 'trend';
export const STAGE_LABEL: Record<StageKey, string> = { sign: '① 낌새 - 거래량 · RSI · MACD', confirm: '② 확인 - MA5/MA20 골든크로스', trend: '③ 추세 - VWAP 위' };
export const STAGE_KEYS = Object.keys(STAGE_LABEL) as StageKey[];
/** "충족 2/3" for a section title */
export const stageCount = (st: Record<StageKey, Check> | undefined): string => (st ? `${STAGE_KEYS.filter((k) => st[k].ok).length}/${STAGE_KEYS.length}` : '');
/** [2026-12-06] the section title: the count, and "③ 추세 미충족" when the trend stage fails (2/3 must not read as nearly there) */
export const stageSummary = (st: Record<StageKey, Check> | undefined): string =>
  st ? `${stageCount(st)}${st.trend.ok ? '' : ' - ③ 추세 미충족'}` : '';
/** [2026-11-25] the extra setups */
export type SetupKind = 'vTurn' | 'pullback' | 'vwapHold' | 'momentum';
/** [2026-12-04] momentum last: the lowest priority when several kinds hold on one bar */
export const SETUP_LABEL: Record<SetupKind, string> = { vTurn: 'V자 반전', pullback: '눌림목 반등', vwapHold: 'VWAP 지지 반등', momentum: '모멘텀 전환 (참고)' };
export const SETUP_KEYS = Object.keys(SETUP_LABEL) as SetupKind[];
/** [2026-12-04] reference kinds: kept in the history only (no KakaoTalk; a popup only when the kind's own popup option is on) */
export const isReference = (res: { setup?: SetupKind } | null | undefined): boolean => res?.setup === 'momentum';

/** the kinds a result has checks for (a history item from before a kind was added has none for it) */
export const setupKeysOf = (setups: Partial<Record<SetupKind, Check>> | undefined): SetupKind[] => (setups ? SETUP_KEYS.filter((k) => !!setups[k]) : []);
export const CLASSIC_LABEL = '바닥 반등 초입';
/** title of a detection: the setup that made it, or the classic name */
export const kindLabel = (res: { setup?: SetupKind } | null | undefined): string => (res?.setup ? SETUP_LABEL[res.setup] : CLASSIC_LABEL);
/** alert cooldown key: one per symbol and kind */
export const cooldownKey = (code: string, res: { setup?: SetupKind }): string => (res.setup ? `${code}|${res.setup}` : code);
export const COND_KEYS = Object.keys(COND_LABEL) as CondKey[];
export const BONUS_KEYS = Object.keys(BONUS_LABEL) as BonusKey[];

export interface Check {
  ok: boolean;
  /** what was measured, for the popup / the replay table */
  note: string;
}

export interface ReboundSnapshot {
  /** epoch ms of the judged (last completed) bar */
  t: number;
  close: number;
  ma5: number;
  ma20: number;
  ma60: number;
  ma120: number;
  rsi: number;
  rsiSignal: number;
  macd: number;
  macdSignal: number;
  macdOsc: number;
  diPlus: number;
  diMinus: number;
  adx: number;
  /** degrees */
  angle: number;
  vwap: number;
  /** close vs VWAP, percent (information only) */
  vwapPct: number;
  /** [2026-11-27] completed bars in a row, up to the judged bar and inside its KST day, whose close is on the same side of VWAP:
   *  + above, - below, 0 = on the line / no VWAP (information only; missing in older history items) */
  vwapHold?: number;
  bbMid: number;
  bbWidthPct: number;
  /** epoch ms / low / volume of the plunge bar (NaN when there is none) */
  plungeT: number;
  plungeLow: number;
  plungeVol: number;
  /** fall into the plunge bar: highest high of the plunge.fallWindow bars up to it -> its low, percent (negative) */
  plungeFallPct: number;
  /** [2026-11-23] gap of the day's open vs the previous close, percent - set only when the gap-down open is the plunge */
  plungeGapPct?: number;
}

/** [2026-11-24] lower highs check of a detection */
export interface LowerHigh {
  /** 'lh' H1 > H2 > Hc (downtrend), 'no' not lower, 'na' not judged (fewer than two swing highs, no bar after the plunge) */
  state: 'lh' | 'no' | 'na';
  /** epoch ms / price of the two swing highs (older first) */
  h1t?: number;
  h1?: number;
  h2t?: number;
  h2?: number;
  /** highest high from the bar after the plunge to the judged bar */
  hc?: number;
  /** RSI bullish divergence: plunge low under the lowest low between H1 and H2, RSI higher */
  div: boolean;
  /** lowerHigh.block is on and this one is not alerted ('lh', no divergence exemption) */
  blocked: boolean;
  note: string;
}

/** [2026-12-14] lower lows check of a detection */
export interface LowerLow {
  /** 'll' L1 > L2 > Lc (lows still falling), 'no' not lower, 'na' not judged (fewer than two swing lows, no plunge) */
  state: 'll' | 'no' | 'na';
  /** epoch ms / price of the two swing lows before the plunge (older first) */
  l1t?: number;
  l1?: number;
  l2t?: number;
  l2?: number;
  /** lowest low from the plunge bar to the judged bar */
  lc?: number;
  /** [2026-12-24] RSI bullish divergence: current low under L2 while RSI is higher than at L2 */
  div?: boolean;
  /** lowerLow.block is on and this one is not alerted ('ll') */
  blocked: boolean;
  note: string;
}

export interface ReboundResult {
  /** every required condition holds, the score reaches bonus.minScore and the bar is not in a session edge */
  hit: boolean;
  /** the judged bar is in the first / last minutes of a session window (edge.*): never a detection */
  edge: boolean;
  /** every required condition holds */
  required: boolean;
  score: number;
  conds: Record<CondKey, Check>;
  bonus: Record<BonusKey, Check>;
  snap: ReboundSnapshot;
  /** [2026-11-24] lower highs check (missing in history items from before it) */
  lowerHigh?: LowerHigh;
  /** [2026-12-14] lower lows check (missing in history items from before it) */
  lowerLow?: LowerLow;
  /** [2026-12-04] 단계 판단 (missing in older history items / when stage.on is off) */
  stages?: Record<StageKey, Check>;
  /** [2026-11-25] the extra setups' checks (missing in older history items) */
  setups?: Record<SetupKind, Check>;
  /** [2026-11-25] the setup that made this a hit - unset when the classic conditions did (or there is no hit) */
  setup?: SetupKind;
  /** why nothing was judged (too few bars) */
  skip?: string;
}

const isNum = (x: number) => x === x && Number.isFinite(x);
const f1 = (x: number) => (isNum(x) ? x.toFixed(1) : '-');
const f2 = (x: number) => (isNum(x) ? x.toFixed(2) : '-');
const KST = 9 * 3600000;
/**
 * [2026-11-27] How long the close has stayed on one side of VWAP (user 2026-11-27; study vwap_indicator_review_20261126.md: the side
 * alone does not predict what follows - it is shown, never a condition). Counts the bars back from i while the close is on the side
 * of bar i and the bar is of the same KST day (the session VWAP starts again each day). + above, - below, 0 on the line / no VWAP
 */
export function vwapHoldBars(bars: Bar[], V: Series, i: number = bars.length - 1): number {
  if (i < 0 || i >= bars.length) return 0;
  const side = (k: number) => (isNum(V[k]) ? Math.sign(bars[k].c - V[k]) : 0);
  const s = side(i);
  if (!s) return 0;
  const day = Math.floor((bars[i].t + KST) / 86400000);
  let n = 0;
  for (let k = i; k >= 0 && side(k) === s && Math.floor((bars[k].t + KST) / 86400000) === day; k--) n++;
  return s * n;
}

/** "위 23분째" / "아래 5분째" / '' (1-minute bars: one bar = one minute) */
export function vwapHoldLabel(hold: number | undefined): string {
  return hold === undefined || !isNum(hold) || hold === 0 ? '' : `${hold > 0 ? '위' : '아래'} ${Math.abs(hold)}분째`;
}

/** epoch ms -> "HH:MM" (KST) */
export const hhmm = (t: number) => (isNum(t) ? new Date(t + KST).toISOString().slice(11, 16) : '-');

const BONUS_SHORT: Record<BonusKey, string> = { adxTurn: 'ADX 반등', maLong: 'MA60/120', bbSqueeze: '볼린저', ichimoku: '일목', macdZero: 'MACD 0선' };

/**
 * Summary of an alert for a text message (KakaoTalk: at most `max` characters). When it gets too long the VWAP, DI and RSI lines
 * are dropped first, the bonus list last. res = null gives the sample shown in the settings dialog.
 */
export function alertSummary(a: { code: string; name: string; price?: number; changePct?: number; res: ReboundResult | null }, max = 200): string {
  const n = (x: number | undefined, d = 1) => (x === undefined || !isNum(x) ? '-' : x.toFixed(d));
  const won = (x: number | undefined) => (x === undefined || !isNum(x) ? '-' : Math.round(x).toLocaleString('ko-KR'));
  const pct = a.changePct === undefined || !isNum(a.changePct) ? '' : ` (${a.changePct >= 0 ? '+' : ''}${a.changePct.toFixed(2)}%)`;
  const s = a.res?.snap;
  const su = a.res?.setup;
  const lines = s && su
    ? [
        `[${SETUP_LABEL[su]}] ${a.name}(${a.code})`,
        `${hhmm(s.t)} 봉 · ${won(a.price ?? s.close)}원${pct}`,
        a.res!.setups?.[su]?.note ?? '-',
        `RSI ${n(s.rsi)}/${n(s.rsiSignal)} · MACD ${n(s.macd)}/${n(s.macdSignal)}`,
        `VWAP ${isNum(s.vwapPct) && s.vwapPct >= 0 ? '+' : ''}${n(s.vwapPct, 2)}%${vwapHoldLabel(s.vwapHold) ? ` ${vwapHoldLabel(s.vwapHold)}` : ''} · MA5 ${won(s.ma5)} · MA20 ${won(s.ma20)}`,
      ]
    : s
    ? [
        `[바닥 반등 초입] ${a.name}(${a.code})`,
        // [2026-11-24] lower highs: a short tag on this line (a line of its own pushed the bonus line past 200 characters)
        `${hhmm(s.t)} 봉 · ${won(a.price ?? s.close)}원${pct} · 가점 ${a.res!.score}점${a.res!.lowerHigh?.state === 'lh' ? ` · 고점↓${a.res!.lowerHigh.div ? '(다이버전스)' : ''}` : ''}`,
        `RSI ${n(s.rsi)}/${n(s.rsiSignal)} · MACD ${n(s.macd)}/${n(s.macdSignal)}`,
        `DI ${n(s.diPlus)}/${n(s.diMinus)} · ADX ${n(s.adx)} · 각도 ${n(s.angle)}°`,
        `VWAP ${isNum(s.vwapPct) && s.vwapPct >= 0 ? '+' : ''}${n(s.vwapPct, 2)}%${vwapHoldLabel(s.vwapHold) ? ` ${vwapHoldLabel(s.vwapHold)}` : ''} · 급락 ${hhmm(s.plungeT)} (${n(s.plungeFallPct)}%)`,
        `가점: ${BONUS_KEYS.filter((k) => a.res!.bonus[k].ok).map((k) => BONUS_SHORT[k]).join(', ') || '-'}`,
      ]
    : [`[바닥 반등 초입] ${a.name}(${a.code})`, `14:55 봉 · ${won(a.price)}원${pct} · 가점 3점`, 'RSI 53.3/48.8 · MACD -40.3/-61.7', 'DI 32.2/12.6 · ADX 35.6 · 각도 14.6°', 'VWAP -3.29% · 급락 14:33 (-2.7%)', '가점: ADX 반등, 볼린저, 거래량 감소'];
  // [2026-11-24] (Codex) too long: the indicator lines go first (VWAP, DI, RSI), the bonus list last
  const kept = lines.map((text, k) => ({ text, k }));
  for (const drop of su ? [3, 4] : [4, 3, 2, 5]) {
    if (kept.map((x) => x.text).join('\n').length <= max) break;
    const at = kept.findIndex((x) => x.k === drop);
    if (at >= 0) kept.splice(at, 1);
  }
  return kept.map((x) => x.text).join('\n').slice(0, max);
}

/**
 * Which session `now` (epoch ms) falls in: 'krx' (regular hours - every symbol), 'nxt' (NXT pre / after market - NXT symbols only)
 * or null (weekend / outside every window: the watcher rests). Holidays are not known here; on one no new bar arrives, so nothing
 * is judged.
 */
export function sessionOf(cfg: ReboundConfig, now: number): 'krx' | 'nxt' | null {
  const d = new Date(now + KST);
  const dow = d.getUTCDay();
  if (dow === 0 || dow === 6) return null;
  const hm = d.toISOString().slice(11, 16);
  const pad = (s: string) => s.padStart(5, '0');
  const within = (w: [string, string] | null) => !!w && hm >= pad(w[0]) && hm <= pad(w[1]);
  if (within(cfg.sessions.krx)) return 'krx';
  if (within(cfg.sessions.nxtPre) || within(cfg.sessions.nxtAfter)) return 'nxt';
  return null;
}

/** KRX continuous trading ends 15:20 (minutes of the day) */
const KRX_CONT_END = 15 * 60 + 20;
/** the KRX closing auction runs to 15:30 */
const KRX_AUCTION_END = 15 * 60 + 30;

/** `t` (epoch ms) is within the first edge.openMin or the last edge.closeMin minutes of a session window */
export function inEdge(cfg: ReboundConfig, t: number): boolean {
  const d = new Date(t + KST);
  const m = d.getUTCHours() * 60 + d.getUTCMinutes();
  const min = (s: string) => +s.split(':')[0] * 60 + +s.split(':')[1];
  for (const w of [cfg.sessions.krx, cfg.sessions.nxtPre, cfg.sessions.nxtAfter]) {
    if (!w) continue;
    const s = min(w[0]);
    const e = min(w[1]);
    const pre = w === cfg.sessions.nxtPre;
    const open = pre ? cfg.edge.preOpenMin : cfg.edge.openMin;
    const close = pre ? cfg.edge.preCloseMin : cfg.edge.closeMin;
    // [2026-12-06] KRX: continuous trading ends at 15:20 (15:20 - 15:30 is the closing auction) - the closing edge counts back
    // from 15:20 and the auction minutes are edge too
    const krx = w === cfg.sessions.krx;
    const ce = krx ? Math.min(e, KRX_CONT_END) : e;
    if (krx && m >= s && m >= KRX_CONT_END && m <= KRX_AUCTION_END) return true; // also when sessions.krx ends before 15:30
    if ((m >= s && m < s + open) || (m <= ce && m > ce - close)) return true;
  }
  return false;
}

/** the bars whose minute is over at `now`: the bar of the running minute (still changing) is left out */
export function completedBars(bars: Bar[], now: number): Bar[] {
  const cut = Math.floor(now / 60000) * 60000;
  let n = bars.length;
  while (n > 0 && bars[n - 1].t >= cut) n--;
  return n === bars.length ? bars : bars.slice(0, n);
}

/** ms from `now` until `delaySec` seconds past the next minute */
export function msToNextPoll(now: number, delaySec: number): number {
  const d = Math.max(0, Math.min(50, delaySec)) * 1000;
  const next = Math.floor(now / 60000) * 60000 + d;
  return (next > now + 500 ? next : next + 60000) - now;
}

/** codes of the watchlist tab named `tab` (case and outer spaces ignored); null when there is no such tab */
export function tabCodes(groups: { name: string; codes: string[] }[], tab: string): string[] | null {
  const want = tab.trim().toLowerCase();
  const g = groups.find((x) => String(x.name || '').trim().toLowerCase() === want);
  return g ? [...new Set(g.codes.filter((c) => /^[0-9A-Z]{6}$/.test(c)))] : null;
}

export function indicatorParams(cfg: ReboundConfig): IndicatorParams {
  return normalizeParams(cfg.indicator, HTS_PARAMS);
}

/** MA angle in degrees: atan of the per-bar % change of the MA over `lag` bars, scaled by k */
export function maAngle(ma: Series, lag: number, k: number): Series {
  return ma.map((v, i) => {
    const p = i >= lag ? ma[i - lag] : NaN;
    if (!isNum(v) || !isNum(p) || p === 0) return NaN;
    return (Math.atan((((v - p) / p) * 100) / lag * k) * 180) / Math.PI;
  });
}

/** last index in [from, to] where a crosses above b (a[k-1] <= b[k-1], a[k] > b[k]); -1 when there is none */
export function lastCrossUp(a: Series, b: Series, from: number, to: number): number {
  for (let k = to; k >= Math.max(1, from); k--) {
    if (isNum(a[k]) && isNum(b[k]) && isNum(a[k - 1]) && isNum(b[k - 1]) && a[k] > b[k] && a[k - 1] <= b[k - 1]) return k;
  }
  return -1;
}

/** [2026-12-06] first index in [from, to] where a crosses above b; -1 when there is none */
export function firstCrossUp(a: Series, b: Series, from: number, to: number): number {
  for (let k = Math.max(1, from); k <= to; k++) {
    if (isNum(a[k]) && isNum(b[k]) && isNum(a[k - 1]) && isNum(b[k - 1]) && a[k] > b[k] && a[k - 1] <= b[k - 1]) return k;
  }
  return -1;
}

/** [2026-12-06] " (재돌파, 첫 돌파 HH:MM)" when a crossed above b earlier in [from, k - 1] too - the cross at k is a re-cross */
function reCrossNote(bars: Bar[], a: Series, b: Series, from: number, k: number): string {
  if (k < 0) return '';
  const f = firstCrossUp(a, b, from, k - 1);
  return f >= 0 ? ` (재돌파, 첫 돌파 ${hhmm(bars[f].t)})` : '';
}

const countAbove = (a: Series, b: Series, from: number, to: number) => {
  let n = 0;
  for (let k = Math.max(0, from); k <= to; k++) if (isNum(a[k]) && isNum(b[k]) && a[k] > b[k]) n++;
  return n;
};

/**
 * The plunge bar of the last `window` bars: a drop (or a long lower wick) on heavy volume whose low was not undercut afterwards.
 * Of several the earliest is taken - its low is the lowest (each later one held above it), so it is the bottom.
 */
export function findPlunge(bars: Bar[], cfg: ReboundConfig): number {
  const i = bars.length - 1;
  const p = cfg.plunge;
  let lowAfter = Infinity; // lowest low of the bars after j
  let found = -1;
  for (let j = i; j >= Math.max(1, i - p.window + 1); j--) {
    const b = bars[j];
    const pc = bars[j - 1].c;
    const drop = pc > 0 ? (b.c / pc - 1) * 100 : 0;
    const body = Math.abs(b.c - b.o);
    const wick = Math.min(b.o, b.c) - b.l;
    const shape = drop <= p.dropPct || (wick > 0 && wick >= p.wickRatio * body && (wick / b.c) * 100 >= p.wickMinPct);
    if (shape && lowAfter >= b.l && !inEdge(cfg, b.t)) {
      let s = 0;
      let n = 0;
      for (let k = Math.max(0, j - p.volWindow); k < j; k++) (s += bars[k].v), n++;
      if (n > 0 && b.v >= p.volMult * (s / n)) found = j;
    }
    lowAfter = Math.min(lowAfter, b.l);
  }
  return found;
}

const kstDayOf = (t: number) => Math.floor((t + KST) / 86400000);

/** KRX tick size of a price */
export function krxTick(p: number): number {
  return p < 2000 ? 1 : p < 5000 ? 5 : p < 20000 ? 10 : p < 50000 ? 50 : p < 200000 ? 100 : p < 500000 ? 500 : 1000;
}

/** the price `n` KRX ticks below `p`, each step with the tick of the price under it (5,000 -> 4,995 -> 4,990) */
export function ticksDown(p: number, n: number): number {
  // (Codex) a whole tick band at a time, so a huge minTicks costs at most 7 steps; below 0 = no price is that far below
  const LOWS = [500000, 200000, 50000, 20000, 5000, 2000, 0];
  let x = p;
  let left = Math.max(0, Math.round(n));
  while (left > 0) {
    if (x <= 0) return -Infinity;
    const t = krxTick(x - 1);
    const low = LOWS.find((l) => x - 1 >= l) ?? 0;
    const room = Math.ceil((x - low) / t); // ticks of size t until the band's low
    if (left <= room) return x - left * t;
    x -= room * t;
    left -= room;
  }
  return x;
}

/** index of the session window (krx 0, nxtPre 1, nxtAfter 2) `t` falls in, -1 outside all */
function sessionIdx(cfg: ReboundConfig, t: number): number {
  const d = new Date(t + KST);
  const m = d.getUTCHours() * 60 + d.getUTCMinutes();
  const min = (s: string) => +s.split(':')[0] * 60 + +s.split(':')[1];
  const ws = [cfg.sessions.krx, cfg.sessions.nxtPre, cfg.sessions.nxtAfter];
  for (let k = 0; k < ws.length; k++) {
    const w = ws[k];
    if (w && m >= min(w[0]) && m <= min(w[1])) return k;
  }
  return -1;
}

const won = (x: number) => Math.round(x).toLocaleString('ko-KR');

export function lowerHighLabel(x: LowerHigh | undefined): string {
  if (!x) return '-';
  return x.state === 'lh' ? '고점 낮아짐 (우하향)' : x.state === 'no' ? '고점 낮아짐 아님' : '고점 판정 불가';
}

export function lowerLowLabel(x: LowerLow | undefined): string {
  if (!x) return '-';
  return x.state === 'll' ? '저점 낮아짐 (우하향)' : x.state === 'no' ? '저점 낮아짐 아님' : '저점 판정 불가';
}

/**
 * [2026-12-14] (user 2026-12-14, 129920 12:59: "현재 10,890" was one bar's wick) Highs / lows with single-bar spikes cut, for
 * bars[0..i]: a bar whose high is above its own body (max(open, close)) and above the highs of the bar before and after it (bars[i]:
 * the bar before only - the next one is not there yet) counts with the highest of those instead; the same downwards for lows. No
 * threshold: only a lone wick sticking out of its neighbours is cut, a move that two bars make is kept.
 * (Codex 66) `from`: the first bar of the window looked at - its neighbours are taken inside the window only (the plunge bar's high
 * must not shield the first rebound bar's wick); bars before `from` are left raw, a bar with no neighbour in the window is not cut.
 */
export function cutSpikes(bars: Bar[], i: number, from = 0): { hi: number[]; lo: number[] } {
  const hi: number[] = [];
  const lo: number[] = [];
  for (let k = 0; k <= i; k++) {
    const b = bars[k];
    if (k < from || (k === from && k === i)) {
      hi.push(b.h);
      lo.push(b.l);
      continue;
    }
    const nh = [Math.max(b.o, b.c)];
    const nl = [Math.min(b.o, b.c)];
    if (k > from) {
      nh.push(bars[k - 1].h);
      nl.push(bars[k - 1].l);
    }
    if (k < i) {
      nh.push(bars[k + 1].h);
      nl.push(bars[k + 1].l);
    }
    const mh = Math.max(...nh);
    const ml = Math.min(...nl);
    hi.push(b.h > mh ? mh : b.h);
    lo.push(b.l < ml ? ml : b.l);
  }
  return { hi, lo };
}

/** the swing points of the judged bar's own day and session window before the plunge (shared by lowerHighs / lowerLows): indices of
 *  runs of equal values (the last bar stands for it) above (`up`) / below the pivotBars bars on each side, centred within rangeBars */
function swings(bars: Bar[], v: number[], i: number, pj: number, cfg: ReboundConfig, up: boolean): number[] | string {
  const c = cfg.lowerHigh;
  const L = Math.max(1, Math.round(c.pivotBars));
  const day = kstDayOf(bars[i].t);
  const ses = sessionIdx(cfg, bars[i].t);
  if (ses < 0) return '운영 시간 밖 봉'; // (Codex 2026-11-24) bars between the windows are not one session
  let s0 = i;
  while (s0 > 0 && kstDayOf(bars[s0 - 1].t) === day && sessionIdx(cfg, bars[s0 - 1].t) === ses) s0--;
  const piv: number[] = [];
  const lo = Math.max(s0, i - Math.max(1, Math.round(c.rangeBars)));
  const beyond = (x: number, ref: number) => (up ? x < ref : x > ref);
  for (let a = s0 + L; a < pj; a++) {
    let b = a;
    while (b + 1 < pj && v[b + 1] === v[a]) b++;
    const h = v[a];
    let ok = b >= lo && b + L <= i;
    for (let k = a - L; ok && k < a; k++) ok = beyond(v[k], h);
    for (let k = b + 1; ok && k <= b + L; k++) ok = beyond(v[k], h);
    if (ok) piv.push(b);
    a = b;
  }
  return piv;
}

/**
 * [2026-11-24] Lower highs before a rebound (see the update log): bars[i] = the judged bar, pj = the plunge bar, rsiS = RSI series.
 * [2026-12-14] with lowerHigh.spikeCut the current high (after the plunge) is taken from cutSpikes - a lone wick does not make it;
 *   H1 / H2 stay the raw swing highs (pivotBars on each side already make them a structure, and a swing high is often one bar)
 */
export function lowerHighs(bars: Bar[], i: number, pj: number, cfg: ReboundConfig, rsiS: Series): LowerHigh {
  const c = cfg.lowerHigh;
  const na = (note: string): LowerHigh => ({ state: 'na', div: false, blocked: false, note });
  if (pj < 0) return na('급락 없음 - 판정 안 함');
  if (i < 1 || pj >= i) return na('급락 뒤 봉 없음');
  const H = bars.slice(0, i + 1).map((b) => b.h);
  const Hc = c.spikeCut ? cutSpikes(bars, i, pj + 1).hi : H;
  const piv = swings(bars, H, i, pj, cfg, true);
  if (typeof piv === 'string') return na(piv);
  if (piv.length < 2) return na(`급락 전 전고점 ${piv.length}개 (2개 필요)`);
  const k1 = piv[piv.length - 2];
  const k2 = piv[piv.length - 1];
  const h1 = H[k1];
  const h2 = H[k2];
  let hc = -Infinity;
  for (let k = pj + 1; k <= i; k++) hc = Math.max(hc, Hc[k]);
  const lower = (a: number, b: number) => a > b && ((a - b) / a) * 100 >= c.minDropPct && b <= ticksDown(a, c.minTicks);
  const lh = lower(h1, h2) && lower(h2, hc);
  let sl = -1;
  for (let k = k1 + 1; k < k2; k++) if (sl < 0 || bars[k].l < bars[sl].l) sl = k;
  const div = sl >= 0 && bars[pj].l < bars[sl].l && isNum(rsiS[pj]) && isNum(rsiS[sl]) && rsiS[pj] > rsiS[sl];
  const blocked = c.block && lh && !(c.divExempt && div);
  let kr = pj + 1; // the raw highest high after the plunge: named when the cut left it out
  for (let k = pj + 1; k <= i; k++) if (bars[k].h > bars[kr].h) kr = k;
  const cut = bars[kr].h > hc ? ` (${hhmm(bars[kr].t)} 돌출 고가 ${won(bars[kr].h)} 제외)` : '';
  const seq = `${hhmm(bars[k1].t)} ${won(h1)} → ${hhmm(bars[k2].t)} ${won(h2)} → 현재 ${won(hc)}${cut}`;
  const dv = div ? `, RSI 상승 다이버전스 (${f1(rsiS[sl])} → ${f1(rsiS[pj])})` : '';
  const tail = blocked ? ' - 알림 안 보냄' : lh && c.block && div && c.divExempt ? ' - 다이버전스라 알림' : '';
  return { state: lh ? 'lh' : 'no', h1t: bars[k1].t, h1, h2t: bars[k2].t, h2, hc, div, blocked, note: `${seq}${dv}${tail}` };
}

/** (Codex 66) the trend note of a setup hit: the classic-only " - 알림 안 보냄" becomes what happened */
export function setupNote(note: string, blocked: boolean): string {
  return blocked ? note.replace(/ - 알림 안 보냄$/, ' - 추가 유형이라 알림') : note;
}

/**
 * [2026-12-14] (user 2026-12-14) Lower lows before a rebound - the same structure as lowerHighs, downwards: the last two swing lows
 * before the plunge bar (L1, L2; same pivotBars / rangeBars / day and session window) and the lowest low from the plunge bar to the
 * judged bar (Lc). L1 > L2 > Lc, each step at least lowerHigh.minDropPct % and minTicks KRX ticks lower = 'll' (the lows are still
 * falling). With lowerHigh.spikeCut Lc is taken from cutSpikes (L1 / L2 stay raw, as in lowerHighs).
 * [2026-12-24] With rsiS passed, RSI bullish divergence (Lc < L2 while RSI at the Lc bar > RSI at L2) is checked;
 * blocked = lowerLow.block && ll && !(lowerLow.divExempt && div).
 */
export function lowerLows(bars: Bar[], i: number, pj: number, cfg: ReboundConfig, rsiS?: Series): LowerLow {
  const c = cfg.lowerHigh;
  const na = (note: string): LowerLow => ({ state: 'na', blocked: false, note });
  if (pj < 0) return na('급락 없음 - 판정 안 함');
  if (i < 1 || pj >= i) return na('급락 뒤 봉 없음');
  const Lw = bars.slice(0, i + 1).map((b) => b.l);
  const Lc = c.spikeCut ? cutSpikes(bars, i, pj).lo : Lw;
  const piv = swings(bars, Lw, i, pj, cfg, false);
  if (typeof piv === 'string') return na(piv);
  if (piv.length < 2) return na(`급락 전 전저점 ${piv.length}개 (2개 필요)`);
  const k1 = piv[piv.length - 2];
  const k2 = piv[piv.length - 1];
  const l1 = Lw[k1];
  const l2 = Lw[k2];
  let lc = Infinity;
  let kl = pj;
  for (let k = pj; k <= i; k++) if (Lc[k] < lc) (lc = Lc[k]), (kl = k);
  const lower = (a: number, b: number) => a > b && ((a - b) / a) * 100 >= c.minDropPct && b <= ticksDown(a, c.minTicks);
  const ll = lower(l1, l2) && lower(l2, lc);
  const div = !!rsiS && Lc[kl] < l2 && isNum(rsiS[kl]) && isNum(rsiS[k2]) && rsiS[kl] > rsiS[k2];
  const blocked = cfg.lowerLow.block && ll && !(cfg.lowerLow.divExempt && div);
  let kr = pj;
  for (let k = pj; k <= i; k++) if (bars[k].l < bars[kr].l) kr = k;
  const cut = bars[kr].l < lc ? ` (${hhmm(bars[kr].t)} 돌출 저가 ${won(bars[kr].l)} 제외)` : '';
  const seq = `${hhmm(bars[k1].t)} ${won(l1)} → ${hhmm(bars[k2].t)} ${won(l2)} → 현재 ${won(lc)}${cut}`;
  const dv = div ? `, RSI 상승 다이버전스 (${f1(rsiS![k2])} → ${f1(rsiS![kl])})` : '';
  const tail = blocked ? ' - 알림 안 보냄' : ll && cfg.lowerLow.block && div && cfg.lowerLow.divExempt ? ' - 다이버전스라 알림' : '';
  return { state: ll ? 'll' : 'no', l1t: bars[k1].t, l1, l2t: bars[k2].t, l2, lc, ...(rsiS ? { div } : {}), blocked, note: `${seq}${dv}${tail}` };
}

/**
 * [2026-11-23] Gap-down open as the plunge: the first bar of the last bar's KST day opened plunge.gapPct or more under the previous
 * bar's close and lies within the last plunge.window bars. The plunge bar is the lowest low since that open (the earliest of equals).
 */
export function findGapPlunge(bars: Bar[], cfg: ReboundConfig): { j: number; open: number; gapPct: number } | null {
  const i = bars.length - 1;
  const p = cfg.plunge;
  if (!(p.gapPct < 0) || i < 1) return null;
  const day = kstDayOf(bars[i].t);
  let open = i;
  while (open > 0 && kstDayOf(bars[open - 1].t) === day) open--;
  if (open < 1 || open < i - p.window + 1) return null;
  const pc = bars[open - 1].c;
  const gapPct = pc > 0 ? (bars[open].o / pc - 1) * 100 : 0;
  if (!(gapPct <= p.gapPct)) return null;
  let j = open;
  for (let k = open + 1; k <= i; k++) if (bars[k].l < bars[j].l) j = k;
  return { j, open, gapPct };
}

/** fall into bar j: the highest high of the `window` bars up to and including j -> the low of j, percent (<= 0) */
export function plungeFall(bars: Bar[], j: number, window: number): number {
  let hi = -Infinity;
  for (let k = Math.max(0, j - Math.max(1, window) + 1); k <= j; k++) hi = Math.max(hi, bars[k].h);
  return hi > 0 ? (bars[j].l / hi - 1) * 100 : NaN;
}

/** minutes from the start of the session window `t` falls in (Infinity outside every window) */
function minIntoSession(cfg: ReboundConfig, t: number): number {
  const k = sessionIdx(cfg, t);
  const w = [cfg.sessions.krx, cfg.sessions.nxtPre, cfg.sessions.nxtAfter][k];
  if (!w) return Infinity;
  const d = new Date(t + KST);
  return d.getUTCHours() * 60 + d.getUTCMinutes() - (+w[0].split(':')[0] * 60 + +w[0].split(':')[1]);
}

/**
 * [2026-11-25] The extra setups at the last bar (see the update log). ma5 / ma20 / V (VWAP) are the series detectRebound computed.
 * Every window stays inside the judged bar's own KST day and session window.
 */
export interface MomentumSeries {
  R: { rsi: Series; signal: Series };
  M: { macd: Series; signal: Series };
  D: { diPlus: Series; diMinus: Series };
  ang: Series;
  ma60: Series;
}

export function detectSetups(bars: Bar[], cfg: ReboundConfig, ma5: Series, ma20: Series, V: Series, mo?: MomentumSeries): Record<SetupKind, Check> {
  const i = bars.length - 1;
  const z = cfg.setups;
  const no = (note: string): Check => ({ ok: false, note });
  const out: Record<SetupKind, Check> = { vTurn: no('-'), pullback: no('-'), vwapHold: no('-'), momentum: no('-') };
  if (i < 2) return out;
  const b = bars[i];
  const day = kstDayOf(b.t);
  const ses = sessionIdx(cfg, b.t);
  // regular session only: the NXT pre / after market is too thin for a volume climax or a VWAP test to mean anything
  if (ses !== 0) return { vTurn: no('정규장 밖 봉'), pullback: no('정규장 밖 봉'), vwapHold: no('정규장 밖 봉'), momentum: no('정규장 밖 봉') };
  let s0 = i;
  while (s0 > 0 && kstDayOf(bars[s0 - 1].t) === day && sessionIdx(cfg, bars[s0 - 1].t) === ses) s0--;
  const volAvg = (j: number) => {
    let s = 0;
    let n = 0;
    for (let k = Math.max(0, j - cfg.plunge.volWindow); k < j; k++) (s += bars[k].v), n++;
    return n ? s / n : NaN;
  };
  const up = b.c > b.o;

  // ---- V자 반전: climax-volume low, then a close above that bar's high and MA5
  if (!z.vTurn.on) out.vTurn = no('꺼짐');
  else {
    const c = z.vTurn;
    let note = `최근 ${c.bars}봉에 거래량 실린 저점 봉 없음`;
    for (let j = i - 1; j >= Math.max(s0 + 1, i - Math.max(1, Math.round(c.bars))); j--) {
      const x = bars[j];
      if (minIntoSession(cfg, x.t) < z.openSkipMin) continue;
      const avg = volAvg(j);
      let peak = 0;
      for (let k = Math.max(s0, j - c.peakBars); k < j; k++) peak = Math.max(peak, bars[k].v);
      if (!(avg > 0 && x.v >= c.volMult * avg && x.v > peak)) continue;
      let lowBefore = Infinity;
      for (let k = Math.max(s0, j - c.lowWindow); k < j; k++) lowBefore = Math.min(lowBefore, bars[k].l);
      let lowAfter = Infinity;
      for (let k = j + 1; k <= i; k++) lowAfter = Math.min(lowAfter, bars[k].l);
      let hi = -Infinity;
      for (let k = Math.max(s0, j - c.fallWindow + 1); k <= j; k++) hi = Math.max(hi, bars[k].h);
      const fall = hi > 0 ? (x.l / hi - 1) * 100 : NaN;
      const bounce = x.l > 0 ? (b.c / x.l - 1) * 100 : NaN;
      const head = `저점 봉 ${hhmm(x.t)} ${won(x.l)} 거래량 ${x.v} (직전 ${cfg.plunge.volWindow}봉 평균의 ${f1(x.v / avg)}배) 낙폭 ${f1(fall)}% (${c.fallWindow}봉 고점 대비)`;
      if (!(x.l < lowBefore)) note = `${head} - 장중 저점 아님`;
      else if (!(lowAfter >= x.l)) note = `${head} - 저점 이탈`;
      else if (!(-fall >= c.minFallPct)) note = `${head} - 낙폭 부족 (기준 -${c.minFallPct}%)`;
      else if (cfg.plunge.maxFallPct > 0 && -fall > cfg.plunge.maxFallPct) note = `${head} - 급락 과대 (기준 -${cfg.plunge.maxFallPct}%)`;
      else if (!(b.c > x.h && b.c > ma5[i] && up)) note = `${head} - 회복 미확인 (종가 ${won(b.c)} / 저점 봉 고가 ${won(x.h)} / MA5 ${f1(ma5[i])})`;
      else if (!(bounce >= c.minBouncePct)) note = `${head} - 반등폭 ${f2(bounce)}% 부족`;
      else {
        out.vTurn = { ok: true, note: `${head} → 종가 ${won(b.c)} 회복 (+${f2(bounce)}%)` };
        break;
      }
    }
    if (!out.vTurn.ok) out.vTurn = no(note);
  }

  // ---- 눌림목 반등: a leg up, a pullback above VWAP that brings MA5 to MA20, the first close back above both
  if (!z.pullback.on) out.pullback = no('꺼짐');
  else {
    const c = z.pullback;
    const lo = Math.max(s0, i - Math.max(5, Math.round(c.legWindow)));
    // the leg: the lowest low of the window, then the highest high after it (the latest of equals) up to minBars bars ago
    const hEnd = i - Math.max(1, Math.round(c.minBars));
    let lk = -1;
    for (let k = lo; k < hEnd; k++) if (lk < 0 || bars[k].l < bars[lk].l) lk = k;
    let hk = -1;
    if (lk >= 0) for (let k = lk + 1; k <= hEnd; k++) if (hk < 0 || bars[k].h >= bars[hk].h) hk = k;
    if (hk < 0 || lk < 0 || lk >= hk) out.pullback = no('상승 구간 없음');
    else {
      const H = bars[hk].h;
      const L = bars[lk].l;
      const leg = L > 0 ? (H / L - 1) * 100 : 0;
      let pk = hk + 1;
      for (let k = hk + 1; k <= i; k++) if (bars[k].l < bars[pk].l) pk = k;
      const PL = bars[pk].l;
      const retr = H > L ? (H - PL) / (H - L) : NaN;
      let touched = false;
      let broke = false; // a high above the leg high after it: no pullback any more
      for (let k = hk + 1; k <= i; k++) {
        if (isNum(ma5[k]) && isNum(ma20[k]) && ma5[k] <= ma20[k]) touched = true;
        if (bars[k].h > H) broke = true;
      }
      const mean = (a: number, z: number) => {
        let s = 0;
        let n = 0;
        for (let k = a; k <= z; k++) (s += bars[k].v), n++;
        return n ? s / n : NaN;
      };
      const dry = mean(hk + 1, i - 1) / mean(lk, hk); // pullback volume vs the leg's
      const trig = b.v / volAvg(i);
      const top = Math.max(ma5[i], ma20[i]);
      const prevTop = Math.max(ma5[i - 1], ma20[i - 1]);
      const head = `상승 ${hhmm(bars[lk].t)} ${won(L)} → ${hhmm(bars[hk].t)} ${won(H)} (+${f1(leg)}%), 눌림 저점 ${hhmm(bars[pk].t)} ${won(PL)} (되돌림 ${isNum(retr) ? Math.round(retr * 100) : '-'}%)`;
      // [2026-12-06 Codex] text only: the same bars fail as before (retr > 1 is reported first only when it is outside the range too)
      if (isNum(retr) && retr > 1 && retr > c.retraceMax) out.pullback = no(`${head} - 상승 시작점 아래로 하락 (눌림 아님)`);
      else if (!(leg >= c.legMinPct)) out.pullback = no(`${head} - 상승폭 부족 (기준 +${c.legMinPct}%)`);
      else if (broke) out.pullback = no(`${head} - 이미 고점 돌파`);
      else if (!(retr >= c.retraceMin && retr <= c.retraceMax)) out.pullback = no(`${head} - 되돌림 범위 밖 (${Math.round(c.retraceMin * 100)}~${Math.round(c.retraceMax * 100)}%)`);
      else if (!(isNum(V[pk]) && PL >= V[pk] * (1 - c.vwapTolPct / 100))) out.pullback = no(`${head} - 눌림 저점이 VWAP ${f1(V[pk])} 아래`);
      else if (!touched) out.pullback = no(`${head} - MA5 가 MA20 까지 내려오지 않음`);
      else if (c.volDryMax > 0 && !(dry <= c.volDryMax)) out.pullback = no(`${head} - 눌림 구간 거래량이 줄지 않음 (상승 구간의 ${f2(dry)}배, 기준 ${c.volDryMax}배 이하)`);
      else if (!(isNum(top) && isNum(prevTop) && b.c > top && up && bars[i - 1].c <= prevTop)) out.pullback = no(`${head} - 회복 봉 아님 (종가 ${won(b.c)} / MA5 ${f1(ma5[i])} / MA20 ${f1(ma20[i])})`);
      else if (c.trigVolMult > 0 && !(trig >= c.trigVolMult)) out.pullback = no(`${head} - 회복 봉 거래량 부족 (평균의 ${f2(trig)}배, 기준 ${c.trigVolMult}배)`);
      else out.pullback = { ok: true, note: `${head}, 눌림 거래량 ${f2(dry)}배 → 종가 ${won(b.c)} 가 MA5·MA20 회복` };
    }
  }

  // ---- VWAP 지지 반등: above VWAP, a heavy-volume dip to / under it, a close back above VWAP and MA5
  if (!z.vwapHold.on) out.vwapHold = no('꺼짐');
  else {
    const c = z.vwapHold;
    const d0 = i - Math.max(1, Math.round(c.dipBars)) + 1;
    const a0 = d0 - Math.max(1, Math.round(c.aboveWindow));
    if (a0 < s0 || !isNum(V[i])) out.vwapHold = no('장 시작 후 봉 부족');
    else {
      let above = 0;
      for (let k = a0; k < d0; k++) if (isNum(V[k]) && bars[k].c > V[k]) above++;
      const ratio = above / (d0 - a0);
      let under = -Infinity; // deepest low under VWAP, percent (negative = stayed above)
      let vmax = 0;
      let dk = -1;
      for (let k = d0; k <= i; k++) {
        if (!isNum(V[k]) || V[k] <= 0) continue;
        const u = (1 - bars[k].l / V[k]) * 100;
        if (u > under) (under = u), (dk = k);
        vmax = Math.max(vmax, bars[k].v);
      }
      const avg = volAvg(d0);
      // [2026-11-25] stricter: VWAP held for the whole session so far, and the recovery bar itself has volume
      let sesAbove = 0;
      let sesN = 0;
      for (let k = s0; k < d0; k++) if (isNum(V[k])) (sesN++, bars[k].c > V[k] && sesAbove++);
      const sesRatio = sesN ? sesAbove / sesN : 0;
      const trig = b.v / volAvg(i);
      const head = `VWAP ${f1(V[i])}, VWAP 대비 가장 깊은 봉 ${dk >= 0 ? `${hhmm(bars[dk].t)} 저가 ${won(bars[dk].l)} (그 봉 VWAP ${f1(V[dk])} 대비 ${f2(-under)}%)` : '-'}, 거래량 최대 ${vmax} (구간 전 ${cfg.plunge.volWindow}봉 평균의 ${f1(vmax / avg)}배)`;
      if (!(ratio >= c.aboveMin)) out.vwapHold = no(`${head} - 직전 ${c.aboveWindow}봉 중 ${above}봉만 VWAP 위`);
      else if (!(under >= 0)) out.vwapHold = no(`${head} - VWAP 까지 내려오지 않음`);
      else if (!(under <= c.maxUnderPct)) out.vwapHold = no(`${head} - VWAP 이탈 과대 (기준 ${c.maxUnderPct}%)`);
      else if (!(avg > 0 && vmax >= c.volMult * avg)) out.vwapHold = no(`${head} - 거래량 부족 (기준 ${c.volMult}배)`);
      else if (c.sessionAboveMin > 0 && !(sesRatio >= c.sessionAboveMin)) out.vwapHold = no(`${head} - 당일 종가의 ${Math.round(sesRatio * 100)}%만 VWAP 위 (기준 ${Math.round(c.sessionAboveMin * 100)}%)`);
      else if (c.trigVolMult > 0 && !(trig >= c.trigVolMult)) out.vwapHold = no(`${head} - 회복 봉 거래량 부족 (평균의 ${f2(trig)}배, 기준 ${c.trigVolMult}배)`);
      else if (!(b.c > V[i] && b.c > ma5[i] && b.c >= b.o && b.c > bars[i - 1].c)) out.vwapHold = no(`${head} - 회복 봉 아님 (종가 ${won(b.c)} / MA5 ${f1(ma5[i])})`);
      else out.vwapHold = { ok: true, note: `${head}, 당일 VWAP 위 ${Math.round(sesRatio * 100)}% → 종가 ${won(b.c)} 가 VWAP·MA5 회복` };
    }
  }

  // ---- 모멘텀 전환 (참고): fresh VWAP reclaim, approach from below, or MA5/MA20 cross near VWAP
  if (!z.momentum.on) out.momentum = no('꺼짐');
  else if (!mo || i <= s0) out.momentum = no('당일 봉 부족');
  else {
    const c = z.momentum;
    const prev = bars[i - 1];
    const from = Math.max(s0 + 1, i - Math.max(1, Math.round(c.bars)) + 1);
    const km = lastCrossUp(mo.M.macd, mo.M.signal, from, i);
    const lowerFactor = 1 - Math.max(0, c.maxBelowVwapPct) / 100;
    const minClose = V[i] * lowerFactor;
    const hasPreviousVwap = isNum(V[i - 1]) && V[i - 1] > 0;
    const vwapReclaim = hasPreviousVwap && prev.c <= V[i - 1] && b.c > V[i];
    const vwapApproach = hasPreviousVwap && lowerFactor < 1
      && prev.c < V[i - 1] * lowerFactor && b.c >= minClose && b.c <= V[i];
    const vwapTurn = vwapReclaim || vwapApproach;
    const maCross = ma5[i - 1] <= ma20[i - 1] && ma5[i] > ma20[i];
    const zeroLim = km >= 0 ? (bars[km].c * c.zeroPct) / 100 : NaN;
    const macd = mo.M.macd[i];
    const rsi = mo.R.rsi[i];
    const head = `종가 ${won(b.c)} · VWAP ${f1(V[i])} · RSI ${f1(rsi)} · MACD ${f1(macd)}`;
    if (!(isNum(V[i]) && V[i] > 0)) out.momentum = no(`${head} - VWAP 값 없음`);
    else if (b.c < minClose) out.momentum = no(`${head} - VWAP 하단 허용 범위 벗어남 (기준 -${c.maxBelowVwapPct}%)`);
    else if (b.c > V[i] * (1 + c.maxVwapPct / 100)) out.momentum = no(`${head} - VWAP 이격 과대 (기준 +${c.maxVwapPct}%)`);
    else if (!(vwapTurn || maCross)) out.momentum = no(`${head} - VWAP 회복·접근 또는 MA5/MA20 상향 교차 없음`);
    else if (!(b.c > prev.c && rsi <= c.rsiMax && mo.D.diPlus[i] > mo.D.diMinus[i] && macd > mo.M.macd[i - 1])) out.momentum = no(`${head} - 종가 상승, RSI 상한, DI+ 우위 또는 MACD 상승 조건 미충족`);
    else if (!vwapTurn && !(Math.abs(mo.M.macd[km]) <= zeroLim)) out.momentum = no(`${head} - MACD 0선 근접 조건 미충족 (주가의 ${c.zeroPct}%)`);
    else if (vwapTurn && !(b.c > ma20[i] && ma5[i] > ma20[i] && ma5[i] > ma5[i - 1]
      && (macd > mo.M.signal[i] || rsi > mo.R.signal[i]))) out.momentum = no(`${head} - VWAP 회복·접근 봉의 가격 또는 모멘텀 확인 부족`);
    else if (!vwapTurn && !(b.c > ma5[i] && ma20[i] >= mo.ma60[i] && macd > mo.M.signal[i] && mo.ang[i] >= cfg.angle.min)) out.momentum = no(`${head} - MA 교차 봉의 가격, MA60, MACD 또는 각도 확인 부족`);
    else out.momentum = { ok: true, note: `${head} · ${vwapTurn ? (vwapReclaim ? 'VWAP 상향 회복' : 'VWAP 하단 접근') : `MA5/MA20 상향 교차 · MACD 돌파 ${hhmm(bars[km].t)}`} · DI+ 우위` };
  }
  return out;
}

/** [2026-12-04] 단계 판단 of the last bar: 낌새 (volume surge + the first RSI and MACD up-crosses of the window, MACD still above) -> 확인 (MA5 crossed
 *  MA20 and stays above it from the 낌새 on) -> 추세 (close above VWAP), searched in the last stage.bars bars of the KST day */
export function detectStages(bars: Bar[], cfg: ReboundConfig, R: { rsi: Series; signal: Series }, M: { macd: Series; signal: Series }, ma5: Series, ma20: Series, V: Series): Record<StageKey, Check> {
  const i = bars.length - 1;
  const c = cfg.stage;
  const day = kstDayOf(bars[i].t);
  let s0 = i;
  while (s0 > 0 && kstDayOf(bars[s0 - 1].t) === day) s0--;
  const from = Math.max(s0 + 1, i - Math.max(1, Math.round(c.bars)) + 1);
  const t = (k: number) => (k >= 0 ? hhmm(bars[k].t) : '없음');
  // 낌새: the FIRST RSI / MACD cross of the window (a later re-cross does not move it); MACD (the steadier one) still above
  const firstUp = (a: Series, b: Series) => {
    for (let k = Math.max(1, from); k <= i; k++) if (isNum(a[k]) && isNum(b[k]) && isNum(a[k - 1]) && isNum(b[k - 1]) && a[k] > b[k] && a[k - 1] <= b[k - 1]) return k;
    return -1;
  };
  const kr = firstUp(R.rsi, R.signal);
  const km = firstUp(M.macd, M.signal);
  const nowUp = M.macd[i] > M.signal[i];
  let kv = -1;
  let vx = NaN;
  if (c.volMult > 0)
    for (let k = i; k >= from; k--) {
      let sum = 0;
      let n = 0;
      for (let j = Math.max(0, k - cfg.plunge.volWindow); j < k; j++) (sum += bars[j].v), n++;
      const avg = n ? sum / n : NaN;
      if (avg > 0 && bars[k].v >= c.volMult * avg) {
        kv = k;
        vx = bars[k].v / avg;
        break;
      }
    }
  const volOk = c.volMult <= 0 || kv >= 0;
  /** the 낌새 is complete when both have crossed */
  const signAt = kr >= 0 && km >= 0 ? Math.max(kr, km) : -1;
  const vol = c.volMult > 0 ? (kv >= 0 ? `거래량 ${t(kv)} 직전 ${cfg.plunge.volWindow}봉 평균의 ${f1(vx)}배` : `거래량 급증 없음 (기준 ${c.volMult}배)`) : '';
  // [2026-12-06] the first cross is the 낌새; a later re-cross is shown too (other sections show the last cross)
  const lastOf = (a: Series, b: Series, k: number) => {
    const l = k >= 0 ? lastCrossUp(a, b, k + 1, i) : -1;
    return l >= 0 ? ` (마지막 돌파 ${t(l)})` : '';
  };
  const signHead = `RSI 첫 돌파 ${t(kr)}${lastOf(R.rsi, R.signal, kr)} · MACD 첫 돌파 ${t(km)}${lastOf(M.macd, M.signal, km)}${vol ? ` · ${vol}` : ''} (최근 ${c.bars}봉)`;
  const sign: Check =
    kr < 0 || km < 0
      ? { ok: false, note: `${signHead} - RSI · MACD 가 모두 돌파하지 않음` }
      : !nowUp
        ? { ok: false, note: `${signHead} - MACD 가 다시 시그널 아래` }
        : !volOk
          ? { ok: false, note: signHead }
          : { ok: true, note: signHead };
  // 확인
  const kc = lastCrossUp(ma5, ma20, from, i);
  const maUp = ma5[i] > ma20[i];
  const confirmHead = `골든크로스 ${t(kc)}, MA5 ${f1(ma5[i])} / MA20 ${f1(ma20[i])}`;
  // MA5 above MA20 on every bar from the 낌새 on: a cross before the 낌새 that held counts too (already aligned when it came)
  let held = signAt >= 0;
  for (let k = Math.max(0, signAt); signAt >= 0 && k <= i; k++) if (!(ma5[k] > ma20[k])) held = false;
  const confirm: Check = !maUp
    ? { ok: false, note: `${confirmHead} - MA5 가 MA20 아래` }
    : kc < 0 && !held
      ? { ok: false, note: `${confirmHead} - 최근 ${c.bars}봉에 없음` }
      : signAt >= 0 && kc < signAt && !held
        ? { ok: false, note: `${confirmHead} - 낌새(${t(signAt)}) 뒤 정배열이 끊김` }
        : {
            ok: true,
            note: signAt < 0 ? confirmHead : kc >= signAt ? `${confirmHead} (낌새 ${t(signAt)} 뒤)` : `${confirmHead} (낌새 ${t(signAt)} 전부터 정배열 유지)`,
          };
  // 추세
  const close = bars.map((b) => b.c);
  const kx = lastCrossUp(close, V, from, i);
  const vp = isNum(V[i]) && V[i] !== 0 ? (bars[i].c / V[i] - 1) * 100 : NaN;
  const trendHead = `종가 ${won(bars[i].c)} / VWAP ${f1(V[i])} (${isNum(vp) && vp >= 0 ? '+' : ''}${f2(vp)}%)`;
  const trend: Check = !(bars[i].c > V[i])
    ? { ok: false, note: `${trendHead} - VWAP 아래` }
    : { ok: true, note: `${trendHead}${kx >= 0 ? `, ${t(kx)} VWAP 위로 올라섬` : `, 최근 ${c.bars}봉 동안 VWAP 위 유지`}` };
  return { sign, confirm, trend };
}

/**
 * Judge the last bar of `bars` (all of them completed 1-minute bars, oldest first; earlier days may be included for warm-up -
 * VWAP restarts each KST day). Returns the conditions met, the score and the indicator values at that bar.
 */
export function detectRebound(bars: Bar[], cfg: ReboundConfig = REBOUND_DEFAULTS): ReboundResult {
  const i = bars.length - 1;
  const P = indicatorParams(cfg);
  const close = bars.map((b) => b.c);
  const ma5 = sma(close, 5);
  const ma20 = sma(close, 20);
  const ma60 = sma(close, 60);
  const ma120 = sma(close, 120);
  const R = rsi(close, P);
  const M = macd(close, P);
  const D = adx(bars, P);
  const B = bollinger(close, P);
  const I = ichimoku(bars, P);
  const V = vwap(bars, true);
  const ang = maAngle(ma5, cfg.angle.lag, cfg.angle.k);
  const at = (s: Series) => (i >= 0 ? s[i] : NaN);
  const bbW = (k: number) => (isNum(B.mid[k]) && B.mid[k] !== 0 ? ((B.upper[k] - B.lower[k]) / B.mid[k]) * 100 : NaN);

  const pBar = i >= 1 ? findPlunge(bars, cfg) : -1;
  const gap = pBar < 0 ? findGapPlunge(bars, cfg) : null;
  const pj = gap ? gap.j : pBar;
  const snap: ReboundSnapshot = {
    t: i >= 0 ? bars[i].t : NaN,
    close: at(close),
    ma5: at(ma5),
    ma20: at(ma20),
    ma60: at(ma60),
    ma120: at(ma120),
    rsi: at(R.rsi),
    rsiSignal: at(R.signal),
    macd: at(M.macd),
    macdSignal: at(M.signal),
    macdOsc: at(M.hist),
    diPlus: at(D.diPlus),
    diMinus: at(D.diMinus),
    adx: at(D.adx),
    angle: at(ang),
    vwap: at(V),
    vwapPct: isNum(at(V)) && at(V) !== 0 ? (at(close) / at(V) - 1) * 100 : NaN,
    vwapHold: vwapHoldBars(bars, V, i),
    bbMid: at(B.mid),
    bbWidthPct: i >= 0 ? bbW(i) : NaN,
    plungeT: pj >= 0 ? bars[pj].t : NaN,
    plungeLow: pj >= 0 ? bars[pj].l : NaN,
    plungeVol: pj >= 0 ? bars[pj].v : NaN,
    plungeFallPct: pj >= 0 ? plungeFall(bars, pj, cfg.plunge.fallWindow) : NaN,
    ...(gap ? { plungeGapPct: gap.gapPct } : {}),
  };
  const no = (note: string): Check => ({ ok: false, note });
  const conds = Object.fromEntries(COND_KEYS.map((k) => [k, no('-')])) as Record<CondKey, Check>;
  const bonus = Object.fromEntries(BONUS_KEYS.map((k) => [k, no('-')])) as Record<BonusKey, Check>;
  const edge = i >= 0 && inEdge(cfg, bars[i].t);
  if (bars.length < cfg.minBars) return { hit: false, edge, required: false, score: 0, conds, bonus, snap, skip: `봉 ${bars.length}개 < ${cfg.minBars}개` };
  const cur = cfg.requireCurrentAbove;

  const N = cfg.lookback;
  // the crossings come after the plunge: searched from the bar after it (or the last N bars, whichever starts later)
  const from = Math.max(i - N + 1, pj >= 0 ? pj + 1 : 0);
  const recFrom = i - cfg.recent + 1;

  // A. plunge
  const crash = pj >= 0 && cfg.plunge.maxFallPct > 0 && -snap.plungeFallPct > cfg.plunge.maxFallPct;
  conds.plunge =
    pj < 0
      ? no(`최근 ${cfg.plunge.window}봉에 없음`)
      : crash
        ? no(`${hhmm(bars[pj].t)} 저가 ${bars[pj].l} - 낙폭 ${f1(snap.plungeFallPct)}% 가 기준 -${cfg.plunge.maxFallPct}% 보다 큼 (급락 과대, 제외)`)
        : gap
          ? { ok: true, note: `갭 하락 시가 ${hhmm(bars[gap.open].t)} ${f1(gap.gapPct)}% (전봉 종가 대비), 저점 ${hhmm(bars[pj].t)} ${bars[pj].l} 낙폭 ${f1(snap.plungeFallPct)}% (${cfg.plunge.fallWindow}봉 고점 대비)` }
          : { ok: true, note: `${hhmm(bars[pj].t)} 저가 ${bars[pj].l} 거래량 ${bars[pj].v} 낙폭 ${f1(snap.plungeFallPct)}% (${cfg.plunge.fallWindow}봉 고점 대비)` };

  // B. RSI crossed its signal, stays above on most of the last M bars, not overbought yet
  {
    const k = pj >= 0 ? lastCrossUp(R.rsi, R.signal, from, i) : -1;
    const n = countAbove(R.rsi, R.signal, recFrom, i);
    const inBand = snap.rsi >= cfg.rsi.min && snap.rsi <= cfg.rsi.max;
    const now = !cur || snap.rsi > snap.rsiSignal;
    const pre = pj < 0 ? '급락 없음 - 돌파 판단 안 함' : `돌파 ${k >= 0 ? hhmm(bars[k].t) : '없음'}${reCrossNote(bars, R.rsi, R.signal, from, k)}`;
    conds.rsi = { ok: k >= 0 && n >= cfg.recentMin && inBand && now, note: `${pre}, 최근 ${cfg.recent}봉 중 ${n}봉 위, RSI ${f1(snap.rsi)}/${f1(snap.rsiSignal)}${now ? '' : ' (현재 봉은 시그널 아래)'}` };
  }

  // C. MACD crossed its signal below the zero line and stayed above since; the oscillator keeps growing
  {
    let k = i; // start of the current run of MACD > signal
    while (k >= 1 && isNum(M.macd[k]) && isNum(M.signal[k]) && M.macd[k] > M.signal[k]) k--;
    const cross = k < i && isNum(M.macd[k]) && isNum(M.signal[k]) && M.macd[k] <= M.signal[k] ? k + 1 : -1;
    const inWin = cross >= from && pj >= 0;
    const below0 = cross >= 0 && M.macd[cross] < 0;
    let grow = 0;
    for (let t = i; t >= 1 && isNum(M.hist[t]) && isNum(M.hist[t - 1]) && M.hist[t] > M.hist[t - 1]; t--) grow++;
    conds.macd = {
      ok: inWin && below0 && grow >= cfg.macd.oscRising,
      note: `${pj < 0 ? `급락 없음 - 판단 안 함 (참고: ${cross >= 0 ? `MACD 시그널 위 ${hhmm(bars[cross].t)}부터, MACD ${f1(M.macd[cross])}` : '현재 MACD 가 시그널 위 아님'})` : `돌파 ${cross >= 0 ? `${hhmm(bars[cross].t)}(MACD ${f1(M.macd[cross])})` : '없음'}`}, 오실레이터 ${grow}봉 연속 확대, MACD ${f1(snap.macd)}/${f1(snap.macdSignal)}`,
    };
  }

  // D. DI+ crossed DI-, stays above on most of the last M bars
  {
    const k = pj >= 0 ? lastCrossUp(D.diPlus, D.diMinus, from, i) : -1;
    const n = countAbove(D.diPlus, D.diMinus, recFrom, i);
    const now = !cur || snap.diPlus > snap.diMinus;
    const pre = pj < 0 ? '급락 없음 - 돌파 판단 안 함' : `돌파 ${k >= 0 ? hhmm(bars[k].t) : '없음'}${reCrossNote(bars, D.diPlus, D.diMinus, from, k)}`;
    conds.dmi = { ok: k >= 0 && n >= cfg.recentMin && now, note: `${pre}, 최근 ${cfg.recent}봉 중 ${n}봉 위, DI ${f1(snap.diPlus)}/${f1(snap.diMinus)}${now ? '' : ' (현재 봉은 DI- 아래)'}` };
  }

  // E. MA5 golden cross over MA20, close > MA5 > MA20
  {
    const k = pj >= 0 ? lastCrossUp(ma5, ma20, from, i) : -1;
    const order = snap.close > snap.ma5 && snap.ma5 > snap.ma20;
    conds.ma = { ok: k >= 0 && order, note: `${pj < 0 ? '급락 없음 - 판단 안 함' : `골든크로스 ${k >= 0 ? hhmm(bars[k].t) : '없음'}`}, 종가 ${snap.close} / MA5 ${f1(snap.ma5)} / MA20 ${f1(snap.ma20)}` };
  }

  // F. MA5 angle
  conds.angle = { ok: isNum(snap.angle) && snap.angle >= cfg.angle.min, note: `${f1(snap.angle)}° (기준 ${cfg.angle.min}°)` };

  // ---- bonus ----
  const bz = cfg.bonus;
  {
    // ADX came down from a high, bottomed within the last few bars and turned up
    let lo = i;
    for (let k = Math.max(0, i - N + 1); k <= i; k++) if (isNum(D.adx[k]) && !(D.adx[k] > D.adx[lo])) lo = k; // the latest lowest
    let hi = -Infinity;
    for (let k = Math.max(0, i - N + 1); k < lo; k++) if (isNum(D.adx[k])) hi = Math.max(hi, D.adx[k]);
    const turned = lo < i && i - lo <= bz.adxTroughBars && D.adx[i] > D.adx[i - 1];
    // [2026-12-06] ADX has no direction: a rising ADX counts as a rebound only while DI+ > DI- (with DI- on top it is a stronger fall)
    const upDir = snap.diPlus > snap.diMinus;
    const dnRise = snap.diMinus > snap.diPlus && D.adx[i] > D.adx[i - 1];
    bonus.adxTurn = {
      ok: turned && hi - D.adx[lo] >= bz.adxDropMin && upDir,
      note: `저점 ${hhmm(bars[lo].t)} ${f1(D.adx[lo])} (앞 고점 ${f1(hi)}), 현재 ${f1(snap.adx)}${upDir ? '' : ` - DI+ 가 DI- 위 아님 (DI+ ${f1(snap.diPlus)} / DI- ${f1(snap.diMinus)})${dnRise ? ', DI- 위에서 ADX 상승 = 하락 추세 강화' : ''}`}`,
    };
  }
  {
    const near = (ma: number) => isNum(ma) && ma !== 0 && Math.abs(snap.close / ma - 1) * 100 <= bz.maNearPct;
    const crossed = (ma: Series) => lastCrossUp(close, ma, Math.max(1, i - N + 1), i) >= 0 && snap.close > ma[i];
    const ok = near(snap.ma60) || near(snap.ma120) || crossed(ma60) || crossed(ma120);
    bonus.maLong = { ok, note: `종가 ${snap.close} / MA60 ${f1(snap.ma60)} / MA120 ${f1(snap.ma120)}` };
  }
  {
    const w0 = pj >= 0 ? bbW(pj) : NaN;
    bonus.bbSqueeze = { ok: isNum(w0) && snap.bbWidthPct < w0 && snap.close >= snap.bbMid, note: pj < 0 ? `급락 없음 - 판단 안 함 · 폭 ${f2(snap.bbWidthPct)}%, 중심선 ${f1(snap.bbMid)}` : `폭 ${f2(snap.bbWidthPct)}% (급락 때 ${f2(w0)}%), 중심선 ${f1(snap.bbMid)}` };
  }
  {
    const a = I.senkouA[i];
    const b = I.senkouB[i];
    const bottom = Math.min(a, b);
    const ok = isNum(I.tenkan[i]) && isNum(I.kijun[i]) && I.tenkan[i] > I.kijun[i] && isNum(bottom) && snap.close >= bottom;
    bonus.ichimoku = { ok, note: `전환 ${f1(I.tenkan[i])} / 기준 ${f1(I.kijun[i])}, 구름 ${f1(bottom)}~${f1(Math.max(a, b))}` };
  }
  {
    const lim = (snap.close * bz.macdZeroPct) / 100;
    let crossed = false;
    for (let k = Math.max(1, i - bz.macdZeroBars + 1); k <= i; k++) if (M.macd[k] > 0 && M.macd[k - 1] <= 0) crossed = true;
    bonus.macdZero = { ok: Math.abs(snap.macd) <= lim || (crossed && snap.macd > 0), note: `현재 MACD ${f1(snap.macd)} (0선 기준: 현재가의 ${bz.macdZeroPct}% = ±${f1(lim)})${crossed ? ', 0선 돌파' : ''}` };
  }

  const required = COND_KEYS.every((k) => conds[k].ok);
  const score = BONUS_KEYS.filter((k) => bonus[k].ok).length;
  const lowerHigh = lowerHighs(bars, i, pj, cfg, R.rsi);
  const lowerLow = lowerLows(bars, i, pj, cfg, R.rsi);
  const stages = cfg.stage.on && i >= 1 ? detectStages(bars, cfg, R, M, ma5, ma20, V) : undefined;
  const stageOk = !!stages && STAGE_KEYS.every((k) => stages[k].ok);
  // [2026-12-04] stage.require: the classic detection needs all three stages too
  // [2026-12-06 Codex] a saved minScore above the five bonus items (6 from the six-item days) would make the classic kind impossible
  const classic = required && score >= Math.min(bz.minScore, BONUS_KEYS.length) && !edge && (!cfg.stage.require || !cfg.stage.on || stageOk);
  // [2026-11-25] the extra setups: they make a hit of their own when the classic conditions do not
  const setups = cfg.setups.enabled ? detectSetups(bars, cfg, ma5, ma20, V, { R, M, D, ang, ma60 }) : undefined;
  const setup = !classic && !edge && setups ? SETUP_KEYS.find((k) => setups[k].ok) : undefined;
  return {
    hit: classic || !!setup,
    edge,
    required,
    score,
    conds,
    bonus,
    snap,
    // the lower-highs block belongs to the classic plunge; (Codex 66) the note of a setup hit does not say it was held back
    lowerHigh: setup ? { ...lowerHigh, blocked: false, note: setupNote(lowerHigh.note, lowerHigh.blocked) } : lowerHigh,
    lowerLow: setup ? { ...lowerLow, blocked: false, note: setupNote(lowerLow.note, lowerLow.blocked) } : lowerLow, // [2026-12-14] so does the lower-lows block
    ...(setups ? { setups } : {}),
    ...(setup ? { setup } : {}),
    ...(stages ? { stages } : {}),
  };
}
