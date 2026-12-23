// Update log
// - [2026-11-21] type=feat (Rebound watcher (user 2026-11-21): once a minute, a few seconds after the minute turns, the symbols of the
//   watchlist tab "TEST" (config) are walked one by one - 1-minute bars through the market backend's chart() (the chart's own cache:
//   after the first load one call per symbol), the running bar dropped, detectRebound() on the rest. A detection is written to the
//   CSV and, unless the symbol is in its cooldown, shown as a popup. Runs on timers in the main process (never blocks the window);
//   rests outside the session windows, re-reads the tab every 5 minutes and the config when its file changes, retries a failed
//   symbol with a doubling back-off and goes on with the next one. Inquiry calls only - there is no order code)
// - [2026-11-21] type=feat (saveConfig(): the settings dialog writes the whole config (merged over the defaults, so a bad value
//   falls back); refreshTab(): the tab is read again at the next pass (its symbols were edited in the dialog))
// - [2026-11-24] type=feat (lowerHigh.block (default off): a detection whose res.lowerHigh.blocked is set is written to the CSV
//   (alerted 0, suppressed "lower_high") without a popup / KakaoTalk message and without starting the symbol's cooldown)
// - [2026-12-14] type=feat (lowerLow.block (default on, user 2026-12-14): a detection whose res.lowerLow.blocked is set is written to the
//   CSV (alerted 0, suppressed "lower_low") without a popup / KakaoTalk message and without starting the symbol's cooldown)
// - [2026-11-25] type=fix (switched off while a pass was running - the control tab's 반등 알림 checkbox, Codex review: the pass
//   stops, a detection is recorded with suppressed "disabled" and not alerted, the pass does not publish enabled again)
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'fs';
import { join } from 'path';
import { completedBars, cooldownKey, detectRebound, hhmm, kindLabel, mergeConfig, msToNextPoll, REBOUND_DEFAULTS, sessionOf, tabCodes, type ReboundConfig } from '../shared/rebound';
import type { MarketBackend } from '../shared/market';
import type { MasterItem } from '../shared/kis';
import { logDetection, reboundDir, type AlertInfo } from './reboundAlert';
import { loadWatchFile } from './watchlist';

export interface ReboundStatus {
  enabled: boolean;
  tab: string;
  /** 'off' switched off, 'rest' outside the sessions, 'login' no market login, 'notab' the tab does not exist, 'run' watching */
  state: 'off' | 'rest' | 'login' | 'notab' | 'run';
  /** symbols of the tab */
  codes: number;
  /** epoch ms of the last finished pass and what it did */
  lastPass?: number;
  /** [2026-12-24] duration of the last pass in milliseconds */
  passMs?: number;
  judged?: number;
  failed?: number;
  /** alerts shown since the app started */
  alerts: number;
  note?: string;
}

interface Deps {
  backend: () => MarketBackend | null;
  master: { get(code: string): MasterItem | undefined; readonly nxtKnown: boolean };
  log: (line: string) => void;
  alert: (a: AlertInfo, cfg: ReboundConfig) => void;
  status: (s: ReboundStatus) => void;
  now?: () => number;
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
export const configPath = () => join(reboundDir(), 'config.json');

export class ReboundWatcher {
  private cfg: ReboundConfig = REBOUND_DEFAULTS;
  private cfgMtime = -1;
  private timer: NodeJS.Timeout | null = null;
  private busy = false;
  private stopped = true;
  /** stop() was called while a pass was running: the pass ends after the current symbol */
  private halt = false;
  private codes: string[] | null = null;
  private tabAt = 0;
  /** code -> time of the last bar judged (a minute without a trade is not judged twice) */
  private judgedBar = new Map<string, number>();
  /** code -> epoch ms of the last popup */
  private lastAlert = new Map<string, number>();
  private st: ReboundStatus = { enabled: true, tab: 'TEST', state: 'rest', codes: 0, alerts: 0 };

  constructor(private d: Deps) {}

  private now(): number {
    return this.d.now ? this.d.now() : Date.now();
  }

  get status(): ReboundStatus {
    return this.st;
  }
  get config(): ReboundConfig {
    return this.cfg;
  }

  /** read the config file when it changed; the first run writes the defaults so the file can be found and edited */
  loadConfig(): void {
    const p = configPath();
    try {
      if (!existsSync(p)) {
        if (!existsSync(reboundDir())) mkdirSync(reboundDir(), { recursive: true });
        writeFileSync(p, JSON.stringify(REBOUND_DEFAULTS, null, 2), 'utf8');
      }
      const m = statSync(p).mtimeMs;
      if (m === this.cfgMtime) return;
      this.cfgMtime = m;
      this.cfg = mergeConfig(JSON.parse(readFileSync(p, 'utf8').replace(/^﻿/, '')));
      this.tabAt = 0; // the tab name may have changed
      this.d.log(`[rebound] 설정 읽음 (탭 "${this.cfg.tab}", ${this.cfg.enabled ? '켜짐' : '꺼짐'})`);
    } catch (e) {
      this.d.log(`[rebound] 설정 파일 오류 - 이전 설정 유지: ${(e as Error).message}`);
    }
  }

  /** the settings dialog: the whole config, made safe by mergeConfig, written to the file and used from the next pass */
  saveConfig(raw: unknown): ReboundConfig {
    const cfg = mergeConfig(raw);
    try {
      if (!existsSync(reboundDir())) mkdirSync(reboundDir(), { recursive: true });
      writeFileSync(configPath(), JSON.stringify(cfg, null, 2), 'utf8');
      this.cfgMtime = statSync(configPath()).mtimeMs;
    } catch (e) {
      this.d.log(`[rebound] 설정 저장 실패: ${(e as Error).message}`);
    }
    this.cfg = cfg;
    this.tabAt = 0;
    this.d.log(`[rebound] 설정 저장 (탭 "${cfg.tab}", ${cfg.enabled ? '켜짐' : '꺼짐'})`);
    this.setStatus({ enabled: cfg.enabled, tab: cfg.tab, ...(cfg.enabled ? (this.st.state === 'off' ? { state: 'rest' as const } : {}) : { state: 'off' as const }), note: undefined });
    return cfg;
  }

  /** read the watchlist tab again at the next pass */
  refreshTab(): void {
    this.tabAt = 0;
  }

  /** switch the watcher on / off (written to the config file, the other values kept) */
  setEnabled(on: boolean): void {
    this.loadConfig();
    this.cfg = { ...this.cfg, enabled: on };
    try {
      writeFileSync(configPath(), JSON.stringify(this.cfg, null, 2), 'utf8');
      this.cfgMtime = statSync(configPath()).mtimeMs;
    } catch (e) {
      this.d.log(`[rebound] 설정 저장 실패: ${(e as Error).message}`);
    }
    this.setStatus({ enabled: on, state: on ? 'rest' : 'off', note: undefined });
  }

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    this.halt = false;
    this.loadConfig();
    this.setStatus({ enabled: this.cfg.enabled, tab: this.cfg.tab, state: this.cfg.enabled ? 'rest' : 'off' });
    this.schedule();
  }

  stop(): void {
    this.stopped = true;
    this.halt = true;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
  }

  private schedule(): void {
    if (this.stopped) return;
    this.timer = setTimeout(() => {
      void this.tick().finally(() => this.schedule());
    }, msToNextPoll(this.now(), this.cfg.poll.delaySec));
  }

  private setStatus(p: Partial<ReboundStatus>): void {
    this.st = { ...this.st, ...p };
    this.d.status(this.st);
  }

  private loadTab(): void {
    const now = this.now();
    if (this.codes && now - this.tabAt < this.cfg.poll.tabReloadSec * 1000) return;
    this.tabAt = now;
    const before = this.codes?.join(',');
    this.codes = tabCodes(loadWatchFile()?.groups || [], this.cfg.tab);
    if (this.codes && this.codes.join(',') !== before) this.d.log(`[rebound] "${this.cfg.tab}" 탭 ${this.codes.length}종목`);
    for (const c of [...this.judgedBar.keys()]) if (!this.codes?.includes(c)) this.judgedBar.delete(c);
  }

  /** one symbol: bars (with retries), the completed ones judged; true when a new bar was judged */
  private async one(backend: MarketBackend, code: string): Promise<boolean> {
    const p = this.cfg.poll;
    let lastErr: unknown;
    for (let a = 0; a < Math.max(1, p.retries); a++) {
      if (a) await sleep(p.backoffMs * 2 ** (a - 1));
      try {
        const res = await backend.chart({ code, kind: 'min', n: 1, days: Math.max(1, Math.round(p.days)), refresh: true });
        const now = this.now();
        const bars = completedBars(res.bars, now);
        const last = bars.length ? bars[bars.length - 1].t : 0;
        if (!last || this.judgedBar.get(code) === last) return false;
        this.judgedBar.set(code, last);
        if (now - last > 3 * 60000) return false; // an old bar (no trade for minutes, or the first pass of the day): nothing new to tell
        const r = detectRebound(bars, this.cfg);
        if (r.hit) await this.detected(backend, code, res.name || this.d.master.get(code)?.name || code, r);
        return true;
      } catch (e) {
        lastErr = e;
      }
    }
    throw lastErr;
  }

  private async detected(backend: MarketBackend, code: string, name: string, res: AlertInfo['res']): Promise<void> {
    const now = this.now();
    const info: AlertInfo = { code, name, at: now, res };
    // [2026-11-24] lowerHigh.block: a detection under falling highs is logged (alerted 0, suppressed lower_high) but not alerted and
    // does not use up the cooldown - a later detection of the same symbol that passes is still alerted
    if (res.lowerHigh?.blocked) {
      try {
        logDetection(info, false, 'lower_high');
      } catch (e) {
        this.d.log(`[rebound] 감지 기록 실패: ${(e as Error).message}`);
      }
      this.d.log(`[rebound] 감지 ${name}(${code}) 봉 ${hhmm(res.snap.t)} 점수 ${res.score} - 고점 낮아짐, 알림 안 보냄 (${res.lowerHigh.note})`);
      return;
    }
    // [2026-12-14] lowerLow.block: the same for a detection while the lows are still falling (L1 > L2 > current low)
    if (res.lowerLow?.blocked) {
      try {
        logDetection(info, false, 'lower_low');
      } catch (e) {
        this.d.log(`[rebound] 감지 기록 실패: ${(e as Error).message}`);
      }
      this.d.log(`[rebound] 감지 ${name}(${code}) 봉 ${hhmm(res.snap.t)} 점수 ${res.score} - 저점 낮아짐, 알림 안 보냄 (${res.lowerLow.note})`);
      return;
    }
    // [2026-11-25] switched off while this pass was running (control tab 반등 알림 / settings, Codex review): recorded, not alerted
    if (!this.cfg.enabled) {
      try {
        logDetection(info, false, 'disabled');
      } catch (e) {
        this.d.log(`[rebound] 감지 기록 실패: ${(e as Error).message}`);
      }
      this.d.log(`[rebound] 감지 ${name}(${code}) - 반등 알림이 꺼져 알림 안 보냄`);
      return;
    }
    // [2026-11-25] the cooldown is per symbol and kind: a V turn at 09:15 does not silence the pullback of the same symbol at 09:41
    const ck = cooldownKey(code, res);
    const cool = now - (this.lastAlert.get(ck) ?? -Infinity) < this.cfg.alert.cooldownMin * 60000;
    let suppressed = cool ? 'cooldown' : '';
    if (!cool) {
      try {
        const q = await backend.quote(code);
        info.price = q.price;
        info.changePct = q.changePct;
      } catch {
        // A completed bar's close cannot confirm the current price.
      }
      if (!this.cfg.enabled) suppressed = 'disabled';
      else if (this.cfg.alert.requireAboveVwap) {
        if (!(info.price !== undefined && Number.isFinite(info.price) && info.price > 0)) suppressed = 'quote_unavailable';
        else if (!(Number.isFinite(res.snap.vwap) && res.snap.vwap > 0)) suppressed = 'vwap_unavailable';
        else if (info.price < res.snap.vwap) suppressed = 'below_vwap';
      }
    }
    try {
      logDetection(info, !suppressed, suppressed);
    } catch (e) {
      this.d.log(`[rebound] 감지 기록 실패: ${(e as Error).message}`);
    }
    this.d.log(`[rebound] 감지 [${kindLabel(res)}] ${name}(${code}) 봉 ${hhmm(res.snap.t)} ${res.setup ? res.setups?.[res.setup]?.note ?? '' : `점수 ${res.score}`}${cool ? ' - 쿨다운 중, 알림 생략' : ''}`);
    if (suppressed) return;
    this.lastAlert.set(ck, now);
    this.st.alerts++;
    this.d.alert(info, this.cfg);
  }

  /** one pass over the tab; never throws */
  async tick(): Promise<void> {
    if (this.busy) {
      this.d.log('[rebound] 앞 순회가 아직 끝나지 않아 이번 분은 건너뜀');
      return;
    }
    this.busy = true;
    try {
      this.loadConfig();
      const cfg = this.cfg;
      if (!cfg.enabled) return this.setStatus({ enabled: false, tab: cfg.tab, state: 'off', note: undefined });
      const session = sessionOf(cfg, this.now());
      if (!session) return this.setStatus({ enabled: true, tab: cfg.tab, state: 'rest', note: undefined });
      const backend = this.d.backend();
      if (!backend) return this.setStatus({ enabled: true, tab: cfg.tab, state: 'login', note: undefined });
      this.loadTab();
      if (!this.codes) return this.setStatus({ enabled: true, tab: cfg.tab, state: 'notab', codes: 0, note: `관심종목에 "${cfg.tab}" 탭이 없습니다` });
      let judged = 0;
      let failed = 0;
      let firstErr = '';
      const started = this.now();
      for (const code of this.codes) {
        if (this.halt || this.d.backend() !== backend || !this.cfg.enabled) break; // logged out / switched / [2026-11-25] switched off
        // NXT pre / after market: symbols that do not trade on NXT have no new bars
        if (session === 'nxt' && this.d.master.nxtKnown && !this.d.master.get(code)?.nxt) continue;
        try {
          if (await this.one(backend, code)) judged++;
        } catch (e) {
          failed++;
          firstErr ||= `${code}: ${String((e as Error)?.message || e).split('\n')[0]}`;
        }
        if (cfg.poll.gapMs > 0) await sleep(cfg.poll.gapMs);
      }
      if (failed) this.d.log(`[rebound] 조회 실패 ${failed}종목 (${firstErr})`);
      if (!this.cfg.enabled) return; // [2026-11-25] switched off during the pass: setEnabled already published 'off'
      const ended = this.now();
      this.setStatus({ enabled: true, tab: cfg.tab, state: 'run', codes: this.codes.length, lastPass: ended, passMs: Math.max(0, ended - started), judged, failed, note: failed ? `조회 실패 ${failed}종목 - ${firstErr}` : undefined });
    } catch (e) {
      this.d.log(`[rebound] 순회 오류: ${(e as Error).message}`);
    } finally {
      this.busy = false;
    }
  }
}

/** a sample detection for the "알람 테스트" menu (no market call) */
export function sampleAlert(cfg: ReboundConfig): AlertInfo {
  const ok = (note: string) => ({ ok: true, note });
  const t = Math.floor(Date.now() / 60000) * 60000 - 60000;
  return {
    code: '000000',
    name: '알람 테스트',
    at: Date.now(),
    price: 38500,
    changePct: -2.41,
    res: {
      hit: true,
      edge: false,
      required: true,
      score: 2,
      conds: { plunge: ok('14:33 저가 38000 거래량 2147'), rsi: ok('돌파 14:53, RSI 53.3/48.8'), macd: ok('돌파 14:46(MACD -84.5)'), dmi: ok('돌파 14:50, DI 32.2/12.6'), ma: ok('골든크로스 14:55'), angle: ok(`14.6° (기준 ${cfg.angle.min}°)`) },
      bonus: { adxTurn: ok('저점 14:51 33.9'), maLong: { ok: false, note: 'MA60 38530.0' }, bbSqueeze: ok('폭 0.89%'), ichimoku: { ok: false, note: '구름 아래' }, macdZero: { ok: false, note: 'MACD -40.3' } },
      // [2026-11-24] the lower highs section of the popup
      lowerHigh: { state: 'lh', h1t: t - 50 * 60000, h1: 39050, h2t: t - 28 * 60000, h2: 38800, hc: 38700, div: true, blocked: false, note: `${hhmm(t - 50 * 60000)} 39,050 → ${hhmm(t - 28 * 60000)} 38,800 → 현재 38,700, RSI 상승 다이버전스 (23.1 → 33.3)` },
      snap: { t, close: 38500, ma5: 38450, ma20: 38445, ma60: 38530, ma120: 38800, rsi: 53.3, rsiSignal: 48.8, macd: -40.3, macdSignal: -61.7, macdOsc: 21.4, diPlus: 32.2, diMinus: 12.6, adx: 35.6, angle: 14.6, vwap: 39810, vwapPct: -3.29, bbMid: 38445, bbWidthPct: 0.89, plungeT: t - 22 * 60000, plungeLow: 38000, plungeVol: 2147, plungeFallPct: -2.7 },
    },
  };
}
