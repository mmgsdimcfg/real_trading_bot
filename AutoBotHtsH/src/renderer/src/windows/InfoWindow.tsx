// Update log
// - [2026-12-29] type=feat owner=claude (user 2026-12-29: one overall view of a stock) tabs 종합 / 사업·고객 / 실적·재무 / 투자자 /
//   뉴스·리포트 / 기본 정보. 종합 = sector + themes with the reason, valuation, rule-based summary with its numbers, positives /
//   negatives, investor sums of 1 / 3 / 6 / 12 months, business / products / customers, what the market looks at (reports, news), peers.
//   Sources: main/stockProfile.ts (public pages), the KIS quote and the investor rows as before; optional Gemini summary on a button
// - [2026-11-26] type=feat (Symbol box in the header, the same as every other symbol window (user 2026-11-26))
// - [2026-11-06] type=feat (Stock info window: KIS search_stock_info fields with the official Korean labels (listing date, shares, capital,
//   par value, sector classes, KOSPI200 membership, halt / administrative flags, NXT tradability ...), valuation from the current quote
//   (market cap, PER / PBR / EPS / BPS, foreign ownership, 52-week range position) and investor net buying for the last days)
// - [2026-11-23] type=feat (user 2026-11-23: the investor table lists about one year (investorDaily, the chart pane's cached rows), with
//   a sum row for the last 1 / 3 / 6 / 12 months, chosen with the 누적 select (opts.cum, 0 = none); now in the 투자자 tab)

import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { useStore, type Win } from '../store';
import { useCall, useSymbol } from '../hooks';
import { NxtMark } from '../components/NxtTag';
import { SymbolSearch } from '../components/SymbolSearch';
import type { Quote } from '../../../shared/kis';
import type { InfoField, InvestorDay, InvestorRow } from '../../../shared/market';
import { CUM_MONTHS, cumLabel, investorPct, investorSum, mergeInvestor } from '../../../shared/investor';
import { analyzeNewsRule, type NewsItem } from '../../../shared/news';
import { assessStock, eokText, newsOf, profileFacts, type FinTable, type Grade, type ProfileAi, type StockProfile, type ThemeRef } from '../../../shared/stockProfile';
import { InvestorPanel } from '../components/InvestorPanel';
import { fmtInt, fmtKrwBig, fmtNum, fmtPct, upDown } from '../lib';

const fmtVal = (label: string, v: string) => {
  if (/^\d{8}$/.test(v) && /일자|일$/.test(label)) return `${v.slice(0, 4)}.${v.slice(4, 6)}.${v.slice(6, 8)}`;
  if (/^-?\d+(\.\d+)?$/.test(v) && v.length > 3 && !/코드|번호|월일/.test(label)) return Number(v).toLocaleString('ko-KR');
  if (v === 'Y') return '예';
  if (v === 'N') return '아니오';
  return v;
};
const day = (d: string) => (/^\d{8}$/.test(d) ? `${d.slice(0, 4)}.${d.slice(4, 6)}.${d.slice(6)}` : d);
const TABS = [
  ['sum', '종합'],
  ['biz', '사업·고객'],
  ['fin', '실적·재무'],
  ['inv', '투자자'],
  ['news', '뉴스·리포트'],
  ['base', '기본 정보'],
] as const;
type Tab = (typeof TABS)[number][0];
const GRADE: Record<Grade, string> = { good: '좋음', mid: '보통', bad: '주의', na: '판단 안 함' };

interface Got<T> {
  data: T | null;
  error: string;
  loading: boolean;
}
/** one answer per code; another symbol's answer is never shown */
function useAsked<T>(code: string, tick: number, ask: (force: boolean) => Promise<{ ok: true; data: T } | { ok: false; error: string }>): Got<T> {
  const [st, setSt] = useState<Got<T> & { code: string }>({ code, data: null, error: '', loading: true });
  useEffect(() => {
    let alive = true;
    setSt((s) => ({ code, data: s.code === code ? s.data : null, error: '', loading: true }));
    ask(tick > 0)
      .catch((e: Error) => ({ ok: false as const, error: e.message }))
      .then((r) => alive && setSt((s) => (r.ok ? { code, data: r.data, error: '', loading: false } : { code, data: s.code === code ? s.data : null, error: r.error, loading: false })));
    return () => {
      alive = false;
    };
  }, [code, tick]); // eslint-disable-line react-hooks/exhaustive-deps
  return st.code === code ? st : { data: null, error: '', loading: true };
}

function Kv({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <div className="kv-grid">
      {rows.map(([k, v]) => (
        <span key={k} style={{ display: 'contents' }}>
          <span>{k}</span>
          <b>{v}</b>
        </span>
      ))}
    </div>
  );
}
const Link = ({ url, children }: { url?: string; children: ReactNode }) =>
  url ? (
    <a className="pf-link" href={url} title={url} onClick={(e) => (e.preventDefault(), void window.hts.openExternal(url))}>
      {children}
    </a>
  ) : (
    <span>{children}</span>
  );

function Fin({ t, title }: { t: FinTable | null; title: string }) {
  if (!t) return null;
  return (
    <>
      <h4>{title} <small className="muted">금액 억원 · 비율 % · 주당 값 원 · 배수 배</small></h4>
      <div className="pf-x">
        <table className="grid pf-table">
          <thead>
            <tr>
              <th>항목</th>
              {t.cols.map((c) => (
                <th key={c.key} className="num">{c.title}{c.est && <small> 예상</small>}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {t.rows.map((r) => (
              <tr key={r.title}>
                <td>{r.title}</td>
                {r.values.map((v, i) => (
                  <td key={t.cols[i].key} className={`num ${v !== null && v < 0 ? 'down' : ''}`}>{v === null ? '-' : v.toLocaleString('ko-KR')}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function Products({ p }: { p: StockProfile }) {
  if (!p.products.length) return <p className="muted small">제품별 매출 자료가 없습니다.</p>;
  return (
    <div className="pf-prod">
      {p.products.map((x, i) => (
        <div key={`${i}${x.name}`}>
          <span title={x.name}>{x.name}</span>
          <i><em style={{ width: `${Math.min(100, Math.max(0, x.pct))}%` }} /></i>
          <b>{x.pct.toFixed(1)}%</b>
        </div>
      ))}
    </div>
  );
}
function Customers({ p }: { p: StockProfile }) {
  if (!p.dart) return <p className="muted small">{p.errors.includes('DART 공시') ? 'DART에서 보고서를 받지 못했습니다.' : 'DART 정기 보고서가 없습니다.'}</p>;
  return (
    <>
      {p.dart.customers.map((c) => <p key={c} className="pf-quote">{c}</p>)}
      {!p.dart.customers.length && <p className="muted small">보고서에서 주요 고객을 밝힌 문장을 찾지 못했습니다. 원문에서 확인하세요.</p>}
      <p className="muted small">출처: <Link url={p.dart.url}>DART {p.dart.title}</Link></p>
    </>
  );
}
function Themes({ t }: { t: Got<ThemeRef[]> }) {
  if (t.loading && !t.data) return <p className="muted small">테마 자료를 받는 중… (주 1회, 잠시 걸립니다)</p>;
  if (t.error && !t.data) return <p className="err small">{t.error}</p>;
  if (!t.data?.length) return <p className="muted small">네이버 테마에 포함되지 않은 종목입니다.</p>;
  return (
    <ul className="pf-themes">
      {t.data.map((x) => (
        <li key={x.no}>
          <b title={x.desc}>{x.name}</b> {x.rate !== undefined && <span className={upDown(x.rate)}>오늘 {fmtPct(x.rate)}</span>}
          {(x.reason || x.desc) && <p>{x.reason || x.desc}</p>}
        </li>
      ))}
    </ul>
  );
}
function Points({ title, cls, items, news }: { title: string; cls: string; items: string[]; news: NewsItem[] }) {
  return (
    <div className={`pf-points ${cls}`}>
      <h4>{title}</h4>
      <ul>
        {items.map((x) => <li key={x}>{x}</li>)}
        {news.map((n) => <li key={n.id}><span className="muted">{day(n.date).slice(5)} 뉴스</span> <Link url={n.url}>{n.title}</Link></li>)}
        {!items.length && !news.length && <li className="muted">기준에 해당하는 항목이 없습니다.</li>}
      </ul>
    </div>
  );
}

export function InfoWindow({ win }: { win: Win }) {
  const code = win.code;
  const symNow = useSymbol(code);
  const sym = symNow?.code === code ? symNow : null; // right after a change the hook still holds the previous symbol
  const setOpts = useStore((s) => s.setOpts);
  const tab: Tab = TABS.some(([k]) => k === win.opts.itab) ? (win.opts.itab as Tab) : 'sum';
  // the refresh button belongs to the symbol it was pressed on
  const [again, setAgain] = useState({ code, n: 0 });
  const tick = again.code === code ? again.n : 0;
  const info = useCall<InfoField[]>('info', [code], 0);
  const q = useCall<Quote>('quote', [code], 30000);
  const year = useCall<InvestorDay[]>('investorDaily', [code], 300000);
  const recent = useCall<InvestorRow[]>('investor', [code], 60000);
  const prof = useAsked<StockProfile>(code, tick, (force) => window.hts.stockProfile(code, force));
  const themes = useAsked<ThemeRef[]>(code, tick, () => window.hts.stockThemes(code));
  const feed = useAsked<{ items: NewsItem[]; failed: string }>(code, tick, async () => {
    const r = await window.hts.newsFeed(code, true); // the web sources only: no KIS call for this window
    return { ok: true, data: { items: r.items.slice(0, 40).map((n) => ({ ...n, analysis: analyzeNewsRule(n) })), failed: r.errors?.length ? `일부 뉴스를 받지 못했습니다 (${r.errors.join(', ')})` : '' } };
  });
  const [ai, setAi] = useState<{ code: string; busy: boolean; error: string; data: ProfileAi | null }>({ code, busy: false, error: '', data: null });
  const [hasKey, setHasKey] = useState(false);
  useEffect(() => void window.hts.newsStatus().then((s) => setHasKey(s.hasGeminiKey)).catch(() => undefined), [code]);

  const d = q.data;
  const p = prof.data;
  const news = feed.data?.items || [];
  const newsErr = feed.error || feed.data?.failed || '';
  const rows = useMemo(() => mergeInvestor(year.data, recent.data), [year.data, recent.data]);
  const sums = useMemo(() => CUM_MONTHS.map((m) => ({ m, s: investorSum(rows, m), pct: investorPct(rows, m) })), [rows]);
  // the same PER / PBR in the table and in the summary (KIS gives 0 when it has none)
  const per = d?.per || p?.per;
  const pbr = d?.pbr || p?.pbr;
  const a = useMemo(
    () =>
      assessStock({
        profile: p,
        price: d?.price,
        per,
        pbr,
        sector: d?.sector,
        w52High: d?.w52High,
        w52Low: d?.w52Low,
        warn: d?.warn,
        loanRate: d?.raw?.whol_loan_rmnd_rate ? Number(d.raw.whol_loan_rmnd_rate) : undefined,
        m1: sums[0].s,
        m3: sums[1].s,
        pct3: sums[1].pct,
        today: new Date(Date.now() + 9 * 3600_000).toISOString().slice(0, 10).replace(/-/g, ''),
      }),
    [p, d, sums, per, pbr],
  );
  const pos = d?.w52High && d.w52Low && d.w52High > d.w52Low ? ((d.price - d.w52Low) / (d.w52High - d.w52Low)) * 100 : undefined;
  const loan = Number(d?.raw?.whol_loan_rmnd_rate);
  const aiNow = ai.code === code ? ai : { code, busy: false, error: '', data: null };
  const runAi = async () => {
    setAi({ code, busy: true, error: '', data: null });
    const r = await window.hts.stockProfileAi(profileFacts(sym?.name || code, code, p, a, themes.data || [], news)).catch((e: Error) => ({ ok: false as const, error: e.message }));
    setAi((s) => (s.code !== code ? s : r.ok ? { code, busy: false, error: '', data: r.data } : { code, busy: false, error: r.error, data: null }));
  };

  const valuation: [string, ReactNode][] = [
    ['시가총액', d?.marketCapEok !== undefined ? fmtKrwBig(d.marketCapEok * 1e8) : '-'],
    ['PER / 업종', `${fmtNum(per)} / ${fmtNum(p?.indPer)}`],
    ['예상 PER', fmtNum(p?.cnsPer)],
    ['PBR', fmtNum(pbr)],
    ['EPS / BPS', `${fmtInt(d?.eps ?? p?.eps)} / ${fmtInt(d?.bps ?? p?.bps)}`],
    ['배당수익률', p?.divYield !== undefined ? `${p.divYield}%${p.dps ? ` (주당 ${fmtInt(p.dps)}원)` : ''}` : '-'],
    [
      '목표주가',
      p?.target ? (
        <span title={`증권사 평균 (${p.consensusAt || '-'})${p.recomm ? `, 투자의견 ${p.recomm.toFixed(2)} / 5` : ''}`}>
          {fmtInt(p.target)} {d?.price ? <span className={upDown(p.target - d.price)}>({fmtPct((p.target / d.price - 1) * 100, 1)})</span> : null}
        </span>
      ) : (
        <span className="muted">최근 의견 없음</span>
      ),
    ],
    ['외국인 소진율', d?.foreignRate !== undefined ? `${fmtNum(d.foreignRate)}%` : '-'],
    ['신용잔고율', Number.isFinite(loan) ? `${loan.toFixed(2)}%` : '-'],
    [
      '52주 범위',
      <>
        {fmtInt(d?.w52Low)} ~ {fmtInt(d?.w52High)}
        {pos !== undefined && (
          <span className="range-bar" title={`52주 범위 중 현재 위치 ${pos.toFixed(0)}%`}>
            <i style={{ left: `${Math.min(100, Math.max(0, pos))}%` }} />
          </span>
        )}
      </>,
    ],
  ];
  const wait = prof.loading && !p ? <p className="muted small">기업 정보를 불러오는 중…</p> : null;
  const noCompany = !!p && !p.summary.length && !p.products.length && !p.finA;

  return (
    <div className="info-win">
      <h3 className="q-id">
        <SymbolSearch compact value={code} onPick={(c) => useStore.getState().setCode(win.id, c)} />
        {sym?.name || code} <span className="mono muted">{code}</span> {sym?.nxt && <NxtMark />} <span className="muted small">{sym ? sym.market : ''}</span>
        {d && <span className={`pf-price ${upDown(d.change)}`}>{fmtInt(d.price)} <small>{fmtPct(d.changePct)}</small></span>}
      </h3>
      <div className="pf-bar">
        <span className="seg">
          {TABS.map(([k, label]) => (
            <button key={k} className={tab === k ? 'on' : ''} onClick={() => setOpts(win.id, { itab: k })}>{label}</button>
          ))}
        </span>
        <button disabled={prof.loading} title="기업 정보와 뉴스를 다시 받습니다" onClick={() => setAgain({ code, n: tick + 1 })}>{prof.loading ? '받는 중…' : '새로고침'}</button>
      </div>
      {prof.error && <p className="err">{prof.error}</p>}
      {!!p?.errors.length && <p className="err small">받지 못한 자료: {p.errors.join(', ')}. 새로고침으로 다시 받을 수 있습니다.</p>}

      {tab === 'inv' ? (
        <InvestorPanel win={win} inTab data={{ year, recent }} />
      ) : (
        <div className="pf-body" key={tab}>
          {tab === 'sum' && (
            <>
              {wait}
              {noCompany && <p className="muted small">기업 자료가 없는 종목입니다 (ETF·ETN·신규 상장 등). 시세와 투자자 정보만 표시합니다.</p>}
              <div className="pf-cats">
                {a.cats.map((c) => (
                  <div key={c.key} className={`g-${c.grade}`}>
                    <span>{c.label}</span> <b>{GRADE[c.grade]}</b>
                    <p>{c.text}</p>
                  </div>
                ))}
              </div>
              <div className="pf-two">
                <Points title="긍정적인 부분" cls="pos" items={a.positives} news={newsOf(news, 'positive')} />
                <Points title="부정적인 부분" cls="neg" items={a.negatives} news={newsOf(news, 'negative')} />
              </div>
              <div className="pf-two">
                <section>
                  <h4>업종</h4>
                  <Kv rows={[['거래소 업종', p?.krxSector || d?.sector || '-'], ['세부 업종 (WICS)', p?.wics || '-']]} />
                  <h4>연동 테마</h4>
                  <Themes t={themes} />
                </section>
                <section>
                  <h4>가치·가격</h4>
                  <Kv rows={valuation} />
                </section>
              </div>
              <h4>투자자 순매수 <small className="muted">금액 (주식 수)</small></h4>
              <div className="pf-x">
                <table className="grid pf-table">
                  <thead><tr><th>기간</th><th className="num">주가</th><th className="num">개인</th><th className="num">외국인</th><th className="num">기관</th></tr></thead>
                  <tbody>
                    {sums.map(({ m, s, pct }) => (
                      <tr key={m} title={s ? `${day(s.from)} ~ ${day(s.to)}` : ''}>
                        <td>{m === 12 ? cumLabel(m) : `${m}개월`} {s && <small className="muted">{s.days}거래일</small>}</td>
                        <td className={`num ${upDown(pct ?? 0)}`}>{fmtPct(pct)}</td>
                        {(['person', 'foreign', 'institution'] as const).map((k) => {
                          const amt = s?.[`${k}Amt`];
                          return (
                            <td key={k} className={`num ${upDown(s?.[k] ?? 0)}`}>
                              {s ? <>{Number.isFinite(amt) ? eokText(amt!) : '-'} <small>({fmtInt(s[k])})</small></> : '-'}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {p && !noCompany && (
                <div className="pf-two">
                  <section>
                    <h4>주력 사업</h4>
                    {p.summary.map((x) => <p key={x} className="pf-text">{x}</p>)}
                    <h4>주요 고객</h4>
                    <Customers p={p} />
                  </section>
                  <section>
                    <h4>주요 제품·매출 비중 {p.productsAt && <small className="muted">{p.productsAt}</small>}</h4>
                    <Products p={p} />
                  </section>
                </div>
              )}
              <div className="pf-two">
                <section>
                  <h4>시장이 보는 포인트 <small className="muted">증권사 리포트</small></h4>
                  {p?.reports.slice(0, 3).map((r) => (
                    <div key={r.id} className="pf-rep">
                      <Link url={r.url}>{r.title}</Link> <span className="muted small">{r.broker} {day(r.date)}</span>
                      {r.brief && <p>{r.brief}</p>}
                    </div>
                  ))}
                  {p && !p.reports.length && <p className="muted small">등록된 증권사 리포트가 없습니다.</p>}
                </section>
                <section>
                  <h4>최근 뉴스·공시</h4>
                  <NewsList items={news.slice(0, 6)} loading={feed.loading} error={newsErr} />
                </section>
              </div>
              <h4>AI 종합 의견</h4>
              {hasKey ? (
                <button disabled={aiNow.busy || !p} title="이 창에 보이는 공개 자료를 Gemini로 보내 요약합니다" onClick={() => void runAi()}>{aiNow.busy ? '작성 중…' : 'Gemini로 요약'}</button>
              ) : (
                <p className="muted small">뉴스 창 설정에 Gemini API 키를 저장하면 위 자료를 문장으로 요약할 수 있습니다.</p>
              )}
              {aiNow.error && <p className="err small">{aiNow.error}</p>}
              {aiNow.data && (
                <div className="pf-ai">
                  <p className="pf-text">{aiNow.data.overview}</p>
                  {([['시장 관심', aiNow.data.focus], ['긍정', aiNow.data.positives], ['부정', aiNow.data.negatives], ['확인할 점', aiNow.data.checks]] as const).map(([t, l]) => !!l.length && (
                    <div key={t}><b>{t}</b><ul>{l.map((x) => <li key={x}>{x}</li>)}</ul></div>
                  ))}
                  <p className="muted small">AI가 쓴 내용이라 틀릴 수 있습니다.</p>
                </div>
              )}
              <p className="muted small pf-src">좋음·보통·주의는 정해진 기준으로 계산한 참고 표시이며 매매 신호가 아닙니다. 봇 판단에는 쓰지 않습니다. 자료: KIS, 네이버 증권, FnGuide, DART.</p>
            </>
          )}
          {tab === 'biz' && (
            <>
              {wait}
              {p && (
                <>
                  <h4>기업 개요</h4>
                  {p.summary.map((x) => <p key={x} className="pf-text">{x}</p>)}
                  {!p.summary.length && <p className="muted small">자료가 없습니다.</p>}
                  <div className="pf-two">
                    <section><h4>주요 제품·매출 비중 {p.productsAt && <small className="muted">{p.productsAt}</small>}</h4><Products p={p} /></section>
                    <section><h4>주요 고객</h4><Customers p={p} /></section>
                  </div>
                  {p.dart?.overview && <><h4>사업의 개요 <small className="muted">{p.dart.title}</small></h4><p className="pf-text">{p.dart.overview}</p></>}
                  <h4>연동 테마</h4>
                  <Themes t={themes} />
                  <div className="pf-two">
                    <section>
                      <h4>관계사</h4>
                      {p.affiliates.length ? <Kv rows={p.affiliates.map((x, i) => [`${x.name}${p.affiliates.findIndex((y) => y.name === x.name) === i ? '' : ` (${i + 1})`}`, x.pct !== undefined ? `${x.pct}%` : '-'])} /> : <p className="muted small">자료가 없습니다.</p>}
                    </section>
                    <section>
                      <h4>최근 연혁</h4>
                      {p.history.map((h, i) => <p key={i} className="pf-text"><span className="muted">{h.date}</span> {h.text}</p>)}
                      {!p.history.length && <p className="muted small">자료가 없습니다.</p>}
                    </section>
                  </div>
                </>
              )}
            </>
          )}
          {tab === 'fin' && (
            <>
              {wait}
              {p && !p.finA && !p.finQ && <p className="muted small">실적 자료가 없습니다.</p>}
              <Fin t={p?.finA ?? null} title="연간 실적" />
              <Fin t={p?.finQ ?? null} title="분기 실적" />
              {!!p?.peers.length && (
                <>
                  <h4>같은 업종 종목</h4>
                  <table className="grid hover pf-table">
                    <thead><tr><th>종목</th><th className="num">현재가</th><th className="num">등락률</th><th className="num">시가총액</th></tr></thead>
                    <tbody>
                      {p.peers.map((x) => (
                        <tr key={x.code} title="이 창에서 열기" onClick={() => useStore.getState().setCode(win.id, x.code)}>
                          <td>{x.name}</td>
                          <td className="num">{fmtInt(x.price)}</td>
                          <td className={`num ${upDown(x.pct ?? 0)}`}>{fmtPct(x.pct)}</td>
                          <td className="num">{x.capEok ? fmtKrwBig(x.capEok * 1e8) : '-'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
              {!!p?.capital.length && (
                <>
                  <h4>주식 수 변동</h4>
                  <table className="grid pf-table">
                    <thead><tr><th>상장일</th><th>종류</th><th className="num">변동 주식 수</th></tr></thead>
                    <tbody>{p.capital.map((c, i) => <tr key={i}><td>{day(c.date)}</td><td>{c.kind}</td><td className="num">{fmtInt(c.shares)}</td></tr>)}</tbody>
                  </table>
                </>
              )}
            </>
          )}
          {tab === 'news' && (
            <>
              <h4>증권사 리포트</h4>
              {wait}
              {p?.reports.map((r) => (
                <div key={r.id} className="pf-rep">
                  <Link url={r.url}>{r.title}</Link> <span className="muted small">{r.broker} {day(r.date)}</span>
                  {r.brief && <p>{r.brief}</p>}
                </div>
              ))}
              {p && !p.reports.length && <p className="muted small">등록된 증권사 리포트가 없습니다.</p>}
              <h4>뉴스·공시</h4>
              <NewsList items={news} loading={feed.loading} error={newsErr} />
            </>
          )}
          {tab === 'base' && (
            <>
              <h4>종목 정보</h4>
              {info.error && <p className="err">{info.error}</p>}
              <Kv rows={(info.data || []).map((f) => [f.label, fmtVal(f.label, f.value)])} />
              {!!p?.facts.length && <><h4>회사 정보</h4><Kv rows={p.facts.map((f) => [f.label, f.value])} /></>}
            </>
          )}
        </div>
      )}
    </div>
  );
}

const TONE = { positive: ['긍정', 'up'], negative: ['부정', 'down'], neutral: ['중립', 'muted'] } as const;
function NewsList({ items, loading, error }: { items: NewsItem[]; loading: boolean; error: string }) {
  const err = error ? <p className="err small">{error}</p> : null;
  if (!items.length) return err || <p className="muted small">{loading ? '뉴스를 불러오는 중…' : '최근 뉴스가 없습니다.'}</p>;
  return (
    <>
    {err}
    <ul className="pf-news">
      {items.map((n) => {
        const [t, c] = TONE[n.analysis?.sentiment || 'neutral'];
        return <li key={n.id}><span className="muted">{day(n.date).slice(5)}</span> <span className={c}>{t}</span> <Link url={n.url}>{n.title}</Link></li>;
      })}
    </ul>
    </>
  );
}
