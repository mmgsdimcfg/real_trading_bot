// Update log
// - [2026-12-08] type=feat (user 2026-12-08) columns move / resize (MovableHead, opts.icols / opts.iw, 일자 fits its text by
//   default); the 누적 row follows the same order
// - [2026-11-23] type=feat (Investor net buying table shared by the stock info window and the 투자자 tab of the current price window
//   (user 2026-11-23): about one year of daily rows (investorDaily, cached) with the newest day from the 30-day list, newest first,
//   and a sum row for the last 1 / 3 / 6 / 12 months chosen with the 누적 select (kept per window: opts.cum, 0 = none). `inTab`: the
//   panel sits in a tab body that scrolls by itself (the header row and the sum row stay on top))

import { useMemo } from 'react';
import { useStore, type Win } from '../store';
import { useCall } from '../hooks';
import type { InvestorDay, InvestorRow } from '../../../shared/market';
import { CUM_MONTHS, cumLabel, investorSum, mergeInvestor } from '../../../shared/investor';
import { fmtInt, fmtPct, upDown } from '../lib';
import { MovableHead, useCols, type ColDef } from './MovableHead';

/** [2026-11-29] change of the day against the previous close in % (user): from the close and its change; null when unknown */
export function dayPct(r: { close?: number; change?: number }): number | null {
  if (r.close === undefined || r.change === undefined) return null;
  const prev = r.close - r.change;
  return prev > 0 ? (r.change / prev) * 100 : null;
}

const ymd = (s?: string) => (s && s.length === 8 ? `${s.slice(2, 4)}.${s.slice(4, 6)}.${s.slice(6, 8)}` : s || '');
const sign = (v: number | undefined) => upDown(Math.sign(v || 0));

type ICol = 'date' | 'close' | 'pct' | 'person' | 'foreign' | 'inst' | 'famt' | 'iamt';
const ICOLS: Record<ICol, ColDef> = {
  date: { label: '일자' },
  close: { label: '종가', num: true },
  pct: { label: '등락률', num: true, title: '전일 종가 대비 등락률 (누적 줄: 그 기간의 등락률)' },
  person: { label: '개인', num: true },
  foreign: { label: '외국인', num: true },
  inst: { label: '기관', num: true },
  famt: { label: '외국인 금액', num: true, title: '백만원' },
  iamt: { label: '기관 금액', num: true, title: '백만원' },
};
const ICOL_ORDER: ICol[] = ['date', 'close', 'pct', 'person', 'foreign', 'inst', 'famt', 'iamt'];
const SUM_KEY = { person: 'person', foreign: 'foreign', inst: 'institution', famt: 'foreignAmt', iamt: 'institutionAmt' } as const;

export function InvestorPanel({ win, inTab = false }: { win: Win; inTab?: boolean }) {
  const setOpts = useStore((s) => s.setOpts);
  const year = useCall<InvestorDay[]>('investorDaily', [win.code], 300000);
  const recent = useCall<InvestorRow[]>('investor', [win.code], 60000);
  const rows = useMemo(() => mergeInvestor(year.data, recent.data), [year.data, recent.data]);
  const cum = CUM_MONTHS.includes(win.opts.cum as never) ? (win.opts.cum as number) : win.opts.cum === 0 ? 0 : 1;
  const sum = useMemo(() => (cum ? investorSum(rows, cum) : null), [rows, cum]);
  // [2026-11-29] the period's change: its newest close against the close before its first day
  const sumPct = useMemo(() => {
    if (!sum) return null;
    const inRange = rows.filter((r) => r.date >= sum.from && r.date <= sum.to && r.close !== undefined);
    if (!inRange.length) return null;
    const newest = inRange.reduce((x, r) => (r.date > x.date ? r : x));
    const oldest = inRange.reduce((x, r) => (r.date < x.date ? r : x));
    const base = oldest.change !== undefined ? oldest.close! - oldest.change : 0;
    return base > 0 ? ((newest.close! - base) / base) * 100 : null;
  }, [rows, sum]);
  const err = !rows.length ? year.error || recent.error : '';
  const order = useCols<ICol>(win, 'icols', ICOL_ORDER).shown;
  return (
    <div className={`info-inv ${inTab ? 'in-tab' : ''}`}>
      <div className="inv-head">
        <h4>투자자별 순매수 (주)</h4>
        <label className="inv-cum" title="가장 최근 거래일부터 거슬러 올라간 기간의 합계를 표 맨 위에 표시합니다">
          누적
          <select value={cum} onChange={(e) => setOpts(win.id, { cum: Number(e.target.value) })}>
            <option value={0}>표시 안 함</option>
            {CUM_MONTHS.map((m) => (
              <option key={m} value={m}>
                {cumLabel(m)}
              </option>
            ))}
          </select>
        </label>
        <span className="muted small" title="실전 계좌는 KRX+NXT 통합 기준 (종가도 통합 종가). 약 1년치를 한 번 받아 두고 이후에는 새 날짜만 받습니다">
          {rows.length ? `${rows.length}일 · ${ymd(rows[rows.length - 1].date)} ~` : year.loading ? '불러오는 중…' : ''}
        </span>
      </div>
      {err && <div className="empty small">{err}</div>}
      <div className="tab-scroll">
        <table className="grid inv-table q-cols">
          <MovableHead win={win} cols={ICOLS} all={ICOL_ORDER} oKey="icols" wKey="iw" fit="date">
            {sum && (
              <tr className="inv-sum" title={`${ymd(sum.from)} ~ ${ymd(sum.to)} (${sum.days}거래일) 합계`}>
                {order.map((k) => {
                  switch (k) {
                    case 'date':
                      return (
                        <th key={k}>
                          누적 {cumLabel(cum)} <small>{sum.days}일</small>
                        </th>
                      );
                    case 'close':
                      return <th key={k} className="num muted">{ymd(sum.from)}~</th>;
                    case 'pct':
                      return <th key={k} className={`num ${sign(sumPct ?? undefined)}`}>{fmtPct(sumPct)}</th>;
                    default: {
                      const v = sum[SUM_KEY[k]];
                      return <th key={k} className={`num ${sign(v)}`}>{fmtInt(v)}</th>;
                    }
                  }
                })}
              </tr>
            )}
          </MovableHead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.date}>
                {order.map((k) => {
                  switch (k) {
                    case 'date':
                      return <td key={k} className="mono">{ymd(r.date)}</td>;
                    case 'close':
                      return <td key={k} className={`num ${sign(r.change)}`}>{fmtInt(r.close)}</td>;
                    case 'pct':
                      return <td key={k} className={`num ${sign(r.change)}`}>{fmtPct(dayPct(r))}</td>;
                    default: {
                      const v = r[SUM_KEY[k]];
                      return <td key={k} className={`num ${sign(v)}`}>{fmtInt(v)}</td>;
                    }
                  }
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
