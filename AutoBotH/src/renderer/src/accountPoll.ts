/*
 * Update log
 * - [2026-12-30] type=feat - reads the account's holdings for the bot screens (shared/accountHold): AutoBotHtsH with a real KIS order session
 *   asks the balance (the 잔고 window's inquiry), anything else reads r003's last account sync (r016 `holdings`, no KIS call)
 */
import { accountFromDoc, accountHold, ACCOUNT_MAX_AGE_MS, type AccountHold } from '../../shared/accountHold';

const EVERY_MS = 10_000;
/** r016 is a program start on the bot's host: asked less often */
const DOC_EVERY_MS = 30_000;

interface HtsOrder {
  orderState?(): Promise<{ ready: boolean; mode: string | null; env: string; account: string }>;
  orderBalance?(): Promise<{ ok: boolean; data?: { holdings: { code: string; name: string; qty: number; avgPrice: number }[] } }>;
}

/** `ctx`: the live day shown now (null = nothing to read), `apply`: the newest answer (null = not known) */
export function startAccountPoll(ctx: () => { day: string; connected: boolean } | null, apply: (a: AccountHold | null) => void): void {
  const hts = (window as unknown as { hts?: HtsOrder }).hts;
  let last: AccountHold | null = null;
  let session = '';
  let docAt = 0;
  let busy = false;
  let epoch = 0;
  const give = (a: AccountHold | null) => {
    last = a;
    apply(a);
  };
  const tick = async () => {
    const c = ctx();
    if (busy || !c || document.hidden) return;
    busy = true;
    const ep = epoch;
    try {
      const st = hts?.orderState && hts.orderBalance ? await hts.orderState().catch(() => null) : null;
      // a demo / 모의 session is another account than the bot's
      const kis = !!st?.ready && st.mode === 'kis' && st.env === 'real';
      const key = `${c.day}|${c.connected ? 1 : 0}|${kis ? st?.account : 'bot'}`;
      if (key !== session) {
        session = key;
        docAt = 0;
        give(null);
      }
      if (kis) {
        const at = Date.now();
        const b = await hts!.orderBalance!().catch(() => null);
        if (ep !== epoch) return;
        if (b?.ok && b.data) return give(accountHold('kis', at, b.data.holdings.map((h) => ({ code: h.code, name: h.name, qty: h.qty, avg: h.avgPrice }))));
        // a failed inquiry keeps the last answer until it is too old
        if (last && Date.now() - last.at > ACCOUNT_MAX_AGE_MS) give(null);
        return;
      }
      if (!c.connected || Date.now() - docAt < DOC_EVERY_MS) return;
      docAt = Date.now();
      const r = await window.api.ctlHoldings().catch(() => null);
      if (ep !== epoch || session !== key) return;
      if (r?.ok) give(accountFromDoc(r.data, c.day, Date.now()));
      else if (last && Date.now() - last.at > ACCOUNT_MAX_AGE_MS) give(null);
    } finally {
      busy = false;
    }
  };
  // the order window saved / removed an account (the masked numbers of two accounts can look the same)
  window.addEventListener('hts-order-account', () => {
    epoch++;
    session = '';
    give(null);
  });
  document.addEventListener('visibilitychange', () => void tick());
  setInterval(() => void tick(), EVERY_MS);
  setTimeout(() => void tick(), 1500);
}
