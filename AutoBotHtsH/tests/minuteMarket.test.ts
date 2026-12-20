// [2026-12-21] (user: 현재가 is today's NXT price, the chart stops at an earlier day) a KRX fallback of the minute chart does not stick
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getPath: () => '.' }, safeStorage: {} }));

import { KisMarket } from '../src/main/kisMarket';
import { KisError } from '../src/main/kisClient';

const at = (iso: string) => vi.setSystemTime(new Date(`${iso}+09:00`));
afterEach(() => vi.useRealTimers());

const pad = (n: number) => String(n).padStart(2, '0');
const kst = () => new Date(Date.now() + 9 * 3600000).toISOString();

/** fake real server for one NXT symbol: today's minutes per market (J 09:00-15:30, UN 08:00-20:00 up to now); `unDown` = UN fails */
function server(state: { unDown: boolean }) {
  const calls: { api: string; mk: string }[] = [];
  const rows = (mk: string, upTo: string) => {
    const today = kst().slice(0, 10).replace(/-/g, '');
    const now = kst().slice(11, 16).replace(':', '');
    const [a, b] = mk === 'UN' ? [8 * 60, 20 * 60] : [9 * 60, 15 * 60 + 30];
    const out: Record<string, string>[] = [];
    for (let m = a; m <= b; m++) {
      const h = `${pad(Math.floor(m / 60))}${pad(m % 60)}00`;
      if (h.slice(0, 4) <= now && h <= upTo) out.push({ stck_bsop_date: today, stck_cntg_hour: h, stck_prpr: '154400', stck_oprc: '154000', stck_hgpr: '154500', stck_lwpr: '153900', cntg_vol: '10' });
    }
    return out.reverse().slice(0, 30);
  };
  const client = {
    env: 'real',
    get: async (api: string, params: Record<string, string>) => {
      const mk = params.FID_COND_MRKT_DIV_CODE || '';
      calls.push({ api, mk });
      if (mk === 'UN' && state.unDown) throw new KisError('rate', 'EGW00201');
      if (api === 'search_stock_info') return { output: { cptt_trad_tr_psbl_yn: 'Y', nxt_tr_stop_yn: 'N' } };
      if (api === 'inquire_time_itemchartprice') return { output1: { hts_kor_isnm: 'X' }, output2: rows(mk, params.FID_INPUT_HOUR_1) };
      return { output1: {}, output2: [] };
    },
  };
  return { calls, market: new KisMarket(client as never, () => true) };
}

describe('minute chart market', () => {
  it('a KRX fallback of an earlier day does not hide the NXT pre-market bars', async () => {
    vi.useFakeTimers();
    const st = { unDown: true };
    const s = server(st);
    at('2026-12-18T10:00:00');
    const d1 = await s.market.chart({ code: '031980', kind: 'min', n: 1, days: 1, refresh: true } as never);
    expect(d1.bars.length).toBeGreaterThan(0);                      // KRX answered (UN down): the cache is J
    st.unDown = false;
    at('2026-12-21T08:43:30');
    const d2 = await s.market.chart({ code: '031980', kind: 'min', n: 1, days: 1, refresh: true } as never);
    const last = d2.bars[d2.bars.length - 1];
    expect(new Date(last.t + 9 * 3600000).toISOString().slice(0, 16)).toBe('2026-12-21T08:43');
    expect(s.calls.some((c) => c.api === 'inquire_time_itemchartprice' && c.mk === 'UN')).toBe(true);
  });

  it('a KRX fallback made today is kept while it holds today\'s bars', async () => {
    vi.useFakeTimers();
    const st = { unDown: true };
    const s = server(st);
    at('2026-12-21T10:00:00');
    await s.market.chart({ code: '031980', kind: 'min', n: 1, days: 1, refresh: true } as never);
    st.unDown = false;
    s.calls.length = 0;
    at('2026-12-21T10:01:00');
    await s.market.chart({ code: '031980', kind: 'min', n: 1, days: 1, refresh: true } as never);
    expect(s.calls.filter((c) => c.api === 'inquire_time_itemchartprice').every((c) => c.mk === 'J')).toBe(true);
  });
});
