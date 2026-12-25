/*
 * Update log
 * - [2026-11-30] type=feat - (user 2026-11-30 "매도 평가 칸도 매매 방식에 맞게") which trading method holds a symbol now, for the
 *   timeline's 매도 평가 panel: the real holding's method (today's last bot buy, else a side strategy whose log still shows the
 *   holding) and the side strategies with an open paper position. Display only - read from the bot's records, nothing judged here
 */

import { strategyOfTrade, type TradeStrategy } from './strategy';
import type { LiveSideStrategy, SideStrategy, StrategyEvent } from './strategyEvents';
import type { Trade } from './types';

export interface SellHolder {
  /** method of the real holding (null = no bot holding seen) */
  real: TradeStrategy | null;
  /** side strategies holding the symbol virtually */
  paper: SideStrategy[];
}

/** `held`: the symbol is held from today's bot buys (SymbolSummary.position); `trades`: today's real fills of the symbol;
 *  `side`: the symbol's strategy events (time order) */
export function sellHolder(held: boolean, trades: Trade[], side: StrategyEvent[]): SellHolder {
  const open = { live: new Set<SideStrategy>(), paper: new Set<SideStrategy>() };
  for (const e of side) {
    const s = open[e.mode];
    if (e.kind === 'order' || e.kind === 'hold' || e.kind === 'paper_buy' || (e.kind === 'fill' && e.reason !== 'sell')) s.add(e.strategy);
    else if (e.kind === 'gone' || e.kind === 'paper_sell' || (e.kind === 'fill' && e.reason === 'sell')) s.delete(e.strategy);
  }
  // [2026-12-20] 'vrm' (VWAP 회복 모멘텀) is paper only - never the real holder
  const live = [...open.live].filter((x): x is LiveSideStrategy => x !== 'vrm');
  let real: TradeStrategy | null = null;
  if (held) {
    const buys = trades.filter((t) => t.side === 'BUY' && !t.paper).sort((a, b) => a.ts - b.ts);
    if (buys.length) real = strategyOfTrade(buys[buys.length - 1]);
  }
  if (!real && live.length) real = live[live.length - 1];
  return { real, paper: [...open.paper] };
}

/** "익절까지 +0.80%p · 손절까지 1.20%p" from a holding check's pnl and its tp / sl % ('' when the bot wrote no levels) */
export function levelGapKo(pnlPct: number | undefined, tpPct: number | undefined, slPct: number | undefined): string {
  if (pnlPct === undefined) return '';
  const out: string[] = [];
  if (tpPct !== undefined) out.push(`익절까지 ${Math.max(0, tpPct - pnlPct).toFixed(2)}%p`);
  if (slPct !== undefined) out.push(`손절까지 ${Math.max(0, pnlPct + Math.abs(slPct)).toFixed(2)}%p`);
  return out.join(' · ');
}
