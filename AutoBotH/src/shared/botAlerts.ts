/*
 * Update log
 * - [2026-12-25] type=feat - (user dual-basis-swing-20261225 step 7) swingPick: the r042 09:30 swing picks (paper buys only, r016
 *   selection.swing_open) - one alert a day; swingPickAlert is pure, the renderer's watchlist sync sends it (botAlertNotify)
 * - [2026-12-15] type=feat - orderFail also when r003 took an unanswered bot sell as filled (SymbolSummary.assumedSells, "[BOT LEDGER]
 *   주문번호 없는 봇 매도 5주 - 체결된 것으로 보고 봇 몫 5->0", 012750 12-15): if it never reached the broker those shares have no stop
 *   loss / time exit of the bot any more, the user checks the account
 * - [2026-12-15] type=feat - (user 2026-12-15) profitReach: a bot holding bought today (VWAP only by default, or every bot buy)
 *   reached +N% over its buy price (profitPcts, default 1.5 / 3) - an alert for taking the profit by hand (the app never orders).
 *   profitCandidates / detectProfitAlerts are pure; main polls the prices (main/index.ts profitTick)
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
import { TRADE_STRATEGY_KO, TRADE_STRATEGY_SHORT, botRunningOf, strategyOfTrade, type TradeStrategy } from './strategy';
import type { Snapshot, Trade } from './types';

export type BotAlertKind = 'botStop' | 'tradeFill' | 'dailyLossWarn' | 'orderFail' | 'profitReach' | 'swingPick';

export const BOT_ALERT_KINDS: BotAlertKind[] = ['botStop', 'tradeFill', 'dailyLossWarn', 'orderFail', 'profitReach', 'swingPick'];

export const BOT_ALERT_KIND_KO: Record<BotAlertKind, string> = {
  botStop: 'r003 중지 · 이상 종료',
  tradeFill: '실주문 체결',
  dailyLossWarn: '일일 손실 한도 경고 (85%/100%)',
  orderFail: '봇 주문 실패 · 거부',
  profitReach: '봇 보유분 수익률 도달 (직접 익절 알림)',
  swingPick: '스윙 09:30 선정 (가상 매수, 주문 없음)',
};

/** [2026-12-15] which bot holdings the profit alert watches: today's VWAP buys only, or every bot buy of today */
export type ProfitScope = 'vwap' | 'bot';
export const PROFIT_PCT_MIN = 0.1;
export const PROFIT_PCT_MAX = 30;
export const PROFIT_PCTS_MAX = 5;

export interface BotAlertConfig {
  /** opt-in master toggle (off by default) */
  enabled: boolean;
  popup: boolean;
  kakao: boolean;
  sound: boolean;
  kinds: Record<BotAlertKind, boolean>;
  /** [2026-12-15] profitReach levels in % over the buy price, ascending (each alerts once per holding) */
  profitPcts: number[];
  profitScope: ProfitScope;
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
    profitReach: true,
    swingPick: true,
  },
  profitPcts: [1.5, 3],
  profitScope: 'vwap',
};

/** [2026-12-15] "1.5, 3" / [1.5, 3] -> sorted unique levels in PROFIT_PCT_MIN..PROFIT_PCT_MAX (0.1 steps), at most PROFIT_PCTS_MAX;
 *  nothing usable -> the default */
export function normalizeProfitPcts(raw: unknown): number[] {
  const items = Array.isArray(raw) ? raw : typeof raw === 'string' ? raw.split(/[,\s]+/) : [];
  const out = new Set<number>();
  for (const it of items) {
    const v = Math.round(Number(String(it).replace(/^\+/, '').replace(/%$/, '')) * 10) / 10;
    if (String(it).trim() !== '' && Number.isFinite(v) && v >= PROFIT_PCT_MIN && v <= PROFIT_PCT_MAX) out.add(v);
  }
  const list = [...out].sort((a, b) => a - b).slice(0, PROFIT_PCTS_MAX);
  return list.length ? list : [...DEFAULT_BOT_ALERT_CONFIG.profitPcts];
}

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
      profitReach: typeof rk.profitReach === 'boolean' ? rk.profitReach : DEFAULT_BOT_ALERT_CONFIG.kinds.profitReach,
      swingPick: typeof rk.swingPick === 'boolean' ? rk.swingPick : DEFAULT_BOT_ALERT_CONFIG.kinds.swingPick,
    },
    profitPcts: r.profitPcts === undefined ? [...DEFAULT_BOT_ALERT_CONFIG.profitPcts] : normalizeProfitPcts(r.profitPcts),
    profitScope: r.profitScope === 'bot' ? 'bot' : 'vwap',
  };
}

/** [2026-12-15] a bot holding of today the profit alert watches */
export interface ProfitCandidate {
  code: string;
  name: string;
  strategy: TradeStrategy;
  /** quantity-weighted price of the holding's real buys (the open lot since its first buy) */
  buyPrice: number;
  /** the lot's first confirmed buy (its identity in the alert keys) */
  buyTs: number;
  /** the lot's last buy - a price asked before it is not the lot's (Codex 84) */
  lastBuyTs: number;
  qty: number;
}

/** [2026-12-15] today's bot holdings (snapshot positions: bot buys of today minus the bot's and the recorded hand sells). The open lot
 *  = the real trades of the code from the position's first buy on, in time order; its price = the moving average (a buy re-averages,
 *  a sell keeps the price - Codex 83: a partial sell before a later buy). Left out: a buy and a sell at the same time (order not
 *  known), a lot with a buy not confirmed yet (approx - its
 *  time / price may still change), a lot whose replayed quantity is not the position's, a lot of two methods under the VWAP scope,
 *  and a lot whose side method wrote that its bot part is gone (sold by hand / taken off) after the lot's first buy */
export function profitCandidates(snap: Snapshot | null, scope: ProfitScope): ProfitCandidate[] {
  if (!snap) return [];
  const byCode = new Map<string, Trade[]>();
  for (const t of snap.trades || []) {
    if (t.paper) continue;
    const list = byCode.get(t.code) || [];
    list.push(t);
    byCode.set(t.code, list);
  }
  const out: ProfitCandidate[] = [];
  for (const s of snap.symbols || []) {
    const p = s.position;
    if (!p || !(p.qty > 0)) continue;
    const trades = (byCode.get(s.code) || []).filter((t) => t.ts >= p.buyTs).sort((x, y) => x.ts - y.ts);
    // (Codex 85) a buy and a sell at the same time: their order (and so the cost) is not known - left out
    if (trades.some((t, i) => i > 0 && t.ts === trades[i - 1].ts && t.side !== trades[i - 1].side)) continue;
    const lot = trades.filter((t) => t.side === 'BUY');
    if (!lot.length || lot[0].ts !== p.buyTs || lot.some((t) => t.approx || !(t.price > 0) || !(t.qty > 0))) continue;
    let held = 0;
    let cost = 0;
    let bad = false;
    for (const t of trades) {
      if (t.side === 'BUY') {
        cost = (cost * held + t.price * t.qty) / (held + t.qty);
        held += t.qty;
      } else {
        if (!(t.qty > 0) || t.qty > held) bad = true;
        held -= t.qty;
      }
    }
    if (bad || held !== p.qty) continue;
    const strategies = new Set(lot.map((t) => strategyOfTrade(t)));
    const strategy = strategyOfTrade(lot[lot.length - 1]);
    if (scope === 'vwap' && (strategies.size !== 1 || strategy !== 'vwap')) continue;
    const firstTs = lot[0].ts;
    const gone = [...strategies].some((m) => {
      const g = m === 'rule' ? undefined : s.side?.[m]?.gone;
      return !!g && g.ts >= firstTs;
    });
    if (gone) continue;
    out.push({ code: s.code, name: s.name || lot[0].name || s.code, strategy, buyPrice: cost, buyTs: firstTs, lastBuyTs: lot[lot.length - 1].ts, qty: p.qty });
  }
  return out;
}

/** [2026-12-15] the alert key of a holding's level */
export const profitKey = (date: string, c: ProfitCandidate, level: number) => `profit:${date}:${c.code}:${c.buyTs}:${level}`;

/** [2026-12-15] one alert per holding when levels are newly reached - it names every one of them (a jump past two levels is one
 *  alert "기준 +1.5%, +3%"; a fall back does not alert a level again). `fired` holds the keys already given and is updated */
/** The price to judge a holding with now (Codex 86-88): the given price (realtime: its tick time, REST: when it was ASKED), replaced by a
 *  realtime price that is newer and came after the lot's last buy; null when the chosen price is freshMs old or older, or when
 *  there is no price (a failed REST answer: px 0). */
export function pickProfitPrice(
  g: { px: number; at: number; lastBuyTs: number },
  rtPx: number | undefined,
  rtAt: number,
  now: number,
  freshMs: number,
): number | null {
  let px = g.px;
  let at = g.at;
  if (rtPx && rtPx > 0 && rtAt > at && rtAt >= g.lastBuyTs) (px = rtPx), (at = rtAt);
  return px > 0 && Number.isFinite(px) && now - at < freshMs ? px : null;
}

export function detectProfitAlerts(
  date: string,
  cands: ProfitCandidate[],
  prices: Record<string, number>,
  pcts: number[],
  fired: Set<string>,
  now = Date.now(),
): BotAlertEvent[] {
  const out: BotAlertEvent[] = [];
  for (const c of cands) {
    const px = prices[c.code];
    if (!Number.isFinite(px) || px <= 0) continue;
    const pct = (px / c.buyPrice - 1) * 100;
    const fresh = pcts.filter((l) => pct + 1e-9 >= l && !fired.has(profitKey(date, c, l)));
    if (!fresh.length) continue;
    for (const l of fresh) fired.add(profitKey(date, c, l));
    const top = fresh[fresh.length - 1];
    out.push({
      id: `${profitKey(date, c, top)}:${now}`,
      key: profitKey(date, c, top),
      kind: 'profitReach',
      at: now,
      code: c.code,
      title: `[익절 알림] ${c.name} +${pct.toFixed(2)}% (기준 ${fresh.map((l) => `+${l}%`).join(', ')})`,
      detail: `${TRADE_STRATEGY_KO[c.strategy]} 매수 ${Math.round(c.buyPrice).toLocaleString('ko-KR')}원 -> 현재 ${Math.round(px).toLocaleString('ko-KR')}원 · 봇 ${c.qty.toLocaleString('ko-KR')}주 · 알림만 (자동 주문 없음)`,
      severity: 'info',
    });
  }
  return out;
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

    // [2026-12-15] r003 took an unanswered bot sell as filled: if it never reached the broker the shares stay in the account
    // without the bot's stop loss / time exit (012750 12-15) - the user checks the account
    const prevAssumed = new Set((prev.symbols || []).flatMap((x) => (x.assumedSells || []).map((a) => `${x.code}:${a.id}:${a.ts}`)));
    for (const sym of next.symbols || []) for (const a of sym.assumedSells || []) {
      if (prevAssumed.has(`${sym.code}:${a.id}:${a.ts}`)) continue;
      out.push({
        id: `assumedSell:${sym.code}:${a.id}:${a.ts}`,
        key: `assumedSell:${sym.code}:${a.id}:${a.ts}:${a.qty}`,
        kind: 'orderFail',
        at: now,
        code: sym.code,
        title: `[봇 매도 확인 필요] ${sym.name || sym.code} ${a.qty}주`,
        detail: `응답 없던 봇 매도 ${a.qty}주를 체결된 것으로 보고 봇 몫을 ${a.from}->${a.to}주로 줄였습니다. 계좌에 남아 있으면 그 주식은 봇의 손절 · 시간청산 대상이 아니니 직접 관리하세요.`,
        severity: 'warn',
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

/** [2026-12-25] (user dual-basis-swing-20261225 step 7) the alert of today's r042 09:30 swing picks (r016 selection.swing_open), null
 *  when the document is not today's or has no picks. One a day: the key is the date (BotNotifier dedups by key). */
export function swingPickAlert(
  doc: { date?: string | null; status?: string | null; picks?: { code?: string | null; name?: string | null; price?: number | null }[] } | null | undefined,
  todayYmd: string,
  now = Date.now(),
): BotAlertEvent | null {
  if (!doc || doc.date !== todayYmd || doc.status !== 'ok') return null;
  const picks = (doc.picks || []).filter((p) => p && typeof p.code === 'string' && /^[0-9A-Z]{6}$/.test(p.code));
  if (!picks.length) return null;
  const list = picks
    .map((p) => `${p.name || p.code}${Number.isFinite(p.price as number) ? ` ${Math.round(p.price as number).toLocaleString('ko-KR')}` : ''}`)
    .join(', ');
  return {
    id: `swingPick:${todayYmd}`,
    key: `swingPick:${todayYmd}`,
    kind: 'swingPick',
    at: now,
    code: picks[0].code as string,
    title: `[스윙 09:30 선정] ${picks.length}종목 (가상 매수)`,
    detail: scrubBotAlertText(`${list} · 가상 스윙 장부에 기록 (주문 없음) · 순위 기준 검증 전`),
    severity: 'info',
  };
}
