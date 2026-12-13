/*
 * Update log
 * - [2026-12-13] type=fix - (Codex 16th re-review) the host is told by platform / hostname / runtime_root / backend together, and a base
 *   with a known host alerts only on a status of that same host (a status without host info or of another host does not)
 * - [2026-12-13] type=fix - (Codex 15th re-review) botAlertBase(prev, next): a state without a status (disconnect / run-mode switch)
 *   keeps the last status of a known host as the base, so running -> (no status) -> stopped still alerts; the stop alert needs the
 *   same host (hostname) when both are known, so a switch to another host that is stopped does not
 * - [2026-12-13] type=fix - (Codex 14th re-review) the bot running / stopped / not known from botRunningOf (shared/strategy): a status
 *   without its running field beside reported running values is the running bot's, as the cards / the summary (was !!status.running)
 * - [2026-12-12] type=feat - Pure bot/order alert config, transition detection, secret scrubbing, and Kakao formatting (#3)
 */

import { dailyLossGauge } from './control';
import type { ControlState } from './control';
import { TRADE_STRATEGY_SHORT, botRunningOf, strategyOfTrade } from './strategy';
import type { Snapshot, Trade } from './types';

export type BotAlertKind = 'botStop' | 'tradeFill' | 'dailyLossWarn' | 'orderFail';

export const BOT_ALERT_KINDS: BotAlertKind[] = ['botStop', 'tradeFill', 'dailyLossWarn', 'orderFail'];

export const BOT_ALERT_KIND_KO: Record<BotAlertKind, string> = {
  botStop: 'r003 중지 · 이상 종료',
  tradeFill: '실주문 체결',
  dailyLossWarn: '일일 손실 한도 경고 (85%/100%)',
  orderFail: '봇 주문 실패 · 거부',
};

export interface BotAlertConfig {
  /** opt-in master toggle (off by default) */
  enabled: boolean;
  popup: boolean;
  kakao: boolean;
  sound: boolean;
  kinds: Record<BotAlertKind, boolean>;
}

export const DEFAULT_BOT_ALERT_CONFIG: BotAlertConfig = {
  enabled: false,
  popup: true,
  kakao: false,
  sound: true,
  kinds: {
    botStop: true,
    tradeFill: true,
    dailyLossWarn: true,
    orderFail: true,
  },
};

export interface BotAlertEvent {
  id: string;
  key: string;
  kind: BotAlertKind;
  at: number;
  title: string;
  detail: string;
  code?: string;
  severity: 'info' | 'warn' | 'error';
}

export function normalizeBotAlertConfig(raw: unknown): BotAlertConfig {
  const r = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const rk = r.kinds && typeof r.kinds === 'object' ? (r.kinds as Record<string, unknown>) : {};
  return {
    enabled: typeof r.enabled === 'boolean' ? r.enabled : DEFAULT_BOT_ALERT_CONFIG.enabled,
    popup: typeof r.popup === 'boolean' ? r.popup : DEFAULT_BOT_ALERT_CONFIG.popup,
    kakao: typeof r.kakao === 'boolean' ? r.kakao : DEFAULT_BOT_ALERT_CONFIG.kakao,
    sound: typeof r.sound === 'boolean' ? r.sound : DEFAULT_BOT_ALERT_CONFIG.sound,
    kinds: {
      botStop: typeof rk.botStop === 'boolean' ? rk.botStop : DEFAULT_BOT_ALERT_CONFIG.kinds.botStop,
      tradeFill: typeof rk.tradeFill === 'boolean' ? rk.tradeFill : DEFAULT_BOT_ALERT_CONFIG.kinds.tradeFill,
      dailyLossWarn: typeof rk.dailyLossWarn === 'boolean' ? rk.dailyLossWarn : DEFAULT_BOT_ALERT_CONFIG.kinds.dailyLossWarn,
      orderFail: typeof rk.orderFail === 'boolean' ? rk.orderFail : DEFAULT_BOT_ALERT_CONFIG.kinds.orderFail,
    },
  };
}

/** Mask account numbers, bearer tokens, and long key-like strings before displaying or sending externally. */
export function scrubBotAlertText(text: string): string {
  return String(text || '')
    .replace(/\b\d{8}-\d{2}\b/g, '********-**')
    .replace(/Bearer\s+[A-Za-z0-9._-]+/gi, 'Bearer ***')
    .replace(/\b(?:PS|AK)[A-Za-z0-9]{12,}\b/g, '***')
    .replace(/(appkey|appsecret|secret|token)\s*[:=]\s*\S+/gi, '$1=***')
    .replace(/\b\d{8,}\b/g, (m) => `${m.slice(0, 2)}***${m.slice(-2)}`)
    .trim();
}

export function formatBotAlertKakao(ev: BotAlertEvent): string {
  const body = scrubBotAlertText(`${ev.title}\n${ev.detail}`);
  const msg = `[AutoBotHtsH] ${body}`;
  return msg.length > 200 ? `${msg.slice(0, 199)}…` : msg;
}

const tradeKey = (t: Trade): string => `${t.ts}|${t.code}|${t.side}|${t.price}|${t.qty}|${t.orderNo || ''}`;

/** [2026-12-13] (Codex 15th re-review) the base the next stop alert compares with: a state without a status (the control's clear on
 *  disconnect / run-mode switch) keeps the last status when its host is known - a reconnect to the same host that finds the bot
 *  stopped still alerts; with an unknown host the gap resets the base as before */
export function botAlertBase(prev: ControlState | null, next: ControlState): ControlState | null {
  if (next.status) return next;
  return hostIdOf(prev) ? prev : next;
}

/** [2026-12-13] (Codex 16th re-review) which host a status is from: platform / hostname / runtime_root / backend (two hosts of one
 *  name differ in the rest); null when the status does not say */
function hostIdOf(c: ControlState | null): string | null {
  const h = c?.status?.host;
  return h?.hostname ? JSON.stringify([h.platform, h.hostname, h.runtime_root ?? null, h.backend]) : null;
}

export function detectBotStatusAlerts(prev: ControlState | null, next: ControlState, now = Date.now()): BotAlertEvent[] {
  const out: BotAlertEvent[] = [];
  // (Codex 15th / 16th re-review) the same host only: a base of a known host alerts only on a status of that host (a status without
  // host info or of another host - a run-mode switch - never alerts); a base without host info compares as before
  const prevHost = hostIdOf(prev);
  const sameHost = !prevHost || prevHost === hostIdOf(next);
  // [2026-12-13] (Codex 14th re-review) the previous state read as the cards do (a status without its running field = running)
  if (prev && sameHost && botRunningOf(prev) === true && next.status?.running === false) {
    const manualStop = next.lastAction?.verb === 'stop' && Math.abs(now - next.lastAction.at) < 45_000;
    const detail = manualStop ? '사용자 정지 요청으로 r003이 중지되었습니다.' : '실행 중이던 r003 프로세스가 중지되었습니다.';
    const bucket = Math.floor(now / 15_000);
    out.push({
      id: `botStop:${bucket}`,
      key: `botStop:${prev.status?.service?.main_pid ?? 'x'}:${bucket}`,
      kind: 'botStop',
      at: now,
      title: manualStop ? 'r003 봇 중지됨' : 'r003 봇 비정상 중지 감지',
      detail,
      severity: manualStop ? 'warn' : 'error',
    });
  }
  return out;
}

export function detectSnapshotAlerts(
  prev: Snapshot | null,
  next: Snapshot,
  opts: { lossEnabled?: boolean; lossLimitKrw?: number; now?: number } = {},
): BotAlertEvent[] {
  const out: BotAlertEvent[] = [];
  const now = opts.now ?? Date.now();
  const sameDay = !!prev && prev.date === next.date;

  if (sameDay) {
    const seenTrades = new Set((prev.trades || []).filter((t) => !t.paper).map(tradeKey));
    for (const t of next.trades || []) {
      if (t.paper) continue;
      const sig = tradeKey(t);
      if (seenTrades.has(sig)) continue;
      seenTrades.add(sig);
      const sideKo = t.side === 'BUY' ? '매수' : '매도';
      const strat = TRADE_STRATEGY_SHORT[strategyOfTrade(t)] || '규칙';
      const pxText = `${t.price.toLocaleString('ko-KR')}원`;
      const pnlText = t.side === 'SELL' && Number.isFinite(t.pnlKrw) ? ` · 손익 ${Math.round(t.pnlKrw as number).toLocaleString('ko-KR')}원` : '';
      out.push({
        id: `fill:${sig}`,
        key: `fill:${sig}`,
        kind: 'tradeFill',
        at: now,
        code: t.code,
        title: `[체결] ${t.name || t.code} ${sideKo} ${t.qty.toLocaleString('ko-KR')}주`,
        detail: scrubBotAlertText(`${strat} · ${pxText}${pnlText}${t.reason ? ` · ${t.reason}` : ''}`),
        severity: 'info',
      });
    }

    const prevFails = new Set<string>();
    for (const sym of prev.symbols || []) {
      if (sym.lastOrder?.result === 'fail') {
        prevFails.add(`${sym.code}|${sym.lastOrder.ts}|${sym.lastOrder.raw}`);
      }
    }
    for (const sym of next.symbols || []) {
      const ord = sym.lastOrder;
      if (!ord || ord.result !== 'fail') continue;
      const sig = `${sym.code}|${ord.ts}|${ord.raw}`;
      if (prevFails.has(sig)) continue;
      out.push({
        id: `ordFail:${sig}`,
        key: `ordFail:${sig}`,
        kind: 'orderFail',
        at: now,
        code: sym.code,
        title: `[주문 실패] ${sym.name || sym.code}`,
        detail: scrubBotAlertText(ord.reason || ord.raw || '봇 주문 처리 실패'),
        severity: 'error',
      });
    }
  }

  const lossLimit = opts.lossLimitKrw ?? 0;
  if (opts.lossEnabled && lossLimit > 0) {
    let realizedKrw = 0;
    for (const t of next.trades || []) {
      if (t.paper || t.side !== 'SELL') continue;
      if (Number.isFinite(t.pnlKrw as number)) realizedKrw += t.pnlKrw as number;
    }
    const g = dailyLossGauge({
      realizedKrw,
      unrealizedKrw: 0,
      includeUnrealized: false,
      limitKrw: lossLimit,
      enabled: true,
    });
    if (g.level === 'danger' || g.level === 'breached') {
      const tier = g.level === 'breached' ? '100' : '85';
      out.push({
        id: `loss:${next.date}:${tier}`,
        key: `loss:${next.date}:${tier}`,
        kind: 'dailyLossWarn',
        at: now,
        title: g.level === 'breached' ? '일일 손실 한도 도달 (100%)' : `일일 손실 한도 주의 (${Math.round(g.pct)}%)`,
        detail: `실현 손실 ${g.lossUsedKrw.toLocaleString('ko-KR')}원 / 한도 ${g.limitKrw.toLocaleString('ko-KR')}원`,
        severity: g.level === 'breached' ? 'error' : 'warn',
      });
    }
  }

  return out;
}
