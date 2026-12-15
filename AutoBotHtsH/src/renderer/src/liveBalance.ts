// Update log
// - [2026-12-16] type=feat (user 2026-12-16: the order window's 잔고 showed the previous close before the open - "실시간 반영" switch)
//   useLiveBalance(): while on, the held symbols' prices every 3 s from the multi-price call (NXT price in the NXT-only hours, as the
//   watchlist), a realtime tick of a held symbol when it came after that poll was asked; 현재가 / 평가금액 / 평가손익 / 수익률 and
//   총평가 follow them. Off: the balance exactly as KIS sent it. (Codex review) the poll is this hook's own, keyed by the session
//   (mode | server | account + an account-change count) and the switch-on: an answer asked for another session / before the switch
//   went on is dropped, and realtime ticks from before the session / switch-on are not used
import { useEffect, useMemo, useRef, useState } from 'react';
import { useStore } from './store';
import type { WatchRow } from '../../shared/kis';
import { liveHoldings, liveValueDelta, type Balance, type Holding, type LivePrice } from '../../shared/order';

const POLL_MS = 3000;

/** [2026-12-16] (Codex review) the account of the order session changed (order window 변경 / 삭제): the shown account number is masked,
 *  so two accounts can look the same - this event tells the 잔고 views to drop what they read before */
const ACCOUNT_EVENT = 'hts-order-account';
export const announceAccountChange = () => window.dispatchEvent(new Event(ACCOUNT_EVENT));
/** a count of the account changes seen while mounted (part of the session key) */
export function useAccountEpoch(): number {
  const [n, setN] = useState(0);
  useEffect(() => {
    const f = () => setN((x) => x + 1);
    window.addEventListener(ACCOUNT_EVENT, f);
    return () => window.removeEventListener(ACCOUNT_EVENT, f);
  }, []);
  return n;
}

export interface LiveBalance {
  holdings: Holding[];
  /** 총평가 at the shown prices */
  total: number;
  /** the holdings' value moved from KIS's balance (0 when off) */
  delta: number;
  /** time of the newest price used (0 when off / none yet) */
  at: number;
  /** the price call's error, '' when none */
  error: string;
}

/** `session`: who the balance belongs to (mode | server | account | account-change count) - a new one drops every price seen before */
export function useLiveBalance(bal: Balance | null, on: boolean, session: string): LiveBalance {
  const codes = useMemo(() => (bal?.holdings || []).map((h) => h.code), [bal]);
  const codesKey = codes.join(',');
  const active = on && codes.length > 0;
  // the time this session / this switch-on began: realtime ticks before it are not this session's
  const since = useRef({ key: '', at: 0 });
  const sessKey = `${session}|${on ? 1 : 0}`;
  if (since.current.key !== sessKey) since.current = { key: sessKey, at: Date.now() };
  const t0 = since.current.at;
  const pollKey = `${sessKey}|${t0}|${codesKey}`;
  const [snap, setSnap] = useState<{ key: string; rows: WatchRow[]; asked: number; at: number } | null>(null);
  const [err, setErr] = useState<{ key: string; text: string } | null>(null);
  useEffect(() => {
    if (!active) return;
    let alive = true;
    let timer = 0;
    const run = async () => {
      const asked = Date.now();
      try {
        const r = await window.hts.call<WatchRow[]>('multi', codesKey.split(','));
        if (!alive) return; // asked for another session / symbol set / before a switch-off: dropped
        if (r.ok) {
          setSnap({ key: pollKey, rows: r.data || [], asked, at: Date.now() });
          setErr(null);
        } else setErr({ key: pollKey, text: r.error });
      } catch (e) {
        if (alive) setErr({ key: pollKey, text: String((e as Error)?.message || e) });
      } finally {
        if (alive) timer = window.setTimeout(() => void run(), POLL_MS);
      }
    };
    void run();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [active, pollKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const rt = useStore((s) => s.rt.quotes);
  return useMemo(() => {
    const hs = bal?.holdings || [];
    if (!on || !bal) return { holdings: hs, total: bal?.total ?? 0, delta: 0, at: 0, error: '' };
    const px: Record<string, LivePrice> = {};
    const pxAt: Record<string, number> = {};
    /** when each price used was read (poll answer / kept NXT row / tick) */
    const usedAt: Record<string, number> = {};
    if (snap && snap.key === pollKey) {
      for (const r of snap.rows) {
        if (!(r.price > 0)) continue;
        px[r.code] = { price: r.price, change: r.change, changePct: r.changePct };
        // a tick after the poll was asked may be newer than the polled price (the call reads 30 symbols at a time); an NXT row kept
        // from an earlier call (r.at) counts from when it was read
        const kept = !!r.at && r.at < snap.asked;
        pxAt[r.code] = kept ? (r.at as number) : snap.asked;
        usedAt[r.code] = kept ? (r.at as number) : snap.at;
      }
    }
    for (const c of codes) {
      const q = rt[c];
      // newer than this symbol's polled price, and never from before this session / switch-on
      if (q && q.price && q.price > 0 && q.at > Math.max(t0, pxAt[c] ?? 0)) {
        px[c] = { price: q.price, change: q.change ?? px[c]?.change, changePct: q.changePct ?? px[c]?.changePct };
        usedAt[c] = q.at;
      }
    }
    // the 시세 time shown: the newest of the prices actually used
    const at = Object.values(usedAt).reduce((m, t) => Math.max(m, t), 0);
    const holdings = liveHoldings(hs, px);
    const delta = liveValueDelta(hs, holdings);
    return { holdings, total: bal.total + delta, delta, at, error: err && err.key === pollKey ? err.text : '' };
  }, [bal, on, snap, err, pollKey, rt, codes, t0]);
}
