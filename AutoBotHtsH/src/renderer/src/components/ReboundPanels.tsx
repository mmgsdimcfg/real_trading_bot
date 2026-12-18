// Update log
// - [2026-12-18] type=feat owner=copilot (user 2026-12-18) HistoryTab: list and detail are stacked rows in the left column (the chart
//   keeps the right column); the border between them is dragged to resize (double-click: back to 10 rows), first height = the list
//   bar + 10 alert rows, the dragged height is kept (localStorage rbHistListH)
// - [2026-12-08] type=feat (user 2026-12-08: 반등감시 표에도 매수 확률 구간별) HistoryTab: above the list, the alerts that kept an Edge AI
//   probability (main edgeProbNow, alerts from 2026-12-08 on) grouped by 0.02 band (bot shared/paper probBuckets) - count, up / down
//   now vs the alert price, up share, mean change; each row shows its probability. Current prices: 'quote' every 30 s (at most 40 codes)
// - [2026-11-22] type=feat (Tabs of the rebound settings dialog (user 2026-11-22): HistoryTab - the alerts that were shown, newest
//   first (unread ones marked); a click shows everything the popup showed and marks it read; mark all read, delete, show the popup
//   again, open the symbol. KakaoTab - the user's Kakao Developers app (REST API key, client secret, redirect URI), Kakao login,
//   a test message, and the switch that sends each alert's summary to the user's own KakaoTalk)
// - [2026-11-22] type=feat (KakaoTab: "봇용 로그인 파일 만들기" - login files for the bot (~/.kakao, AutoBot g007) so the scan job
//   sends its picks (code + name) to KakaoTalk together with the result mail)
// - [2026-11-23] type=feat (user 2026-11-23: HistoryTab is list | detail | 1-minute chart of the alert's day (HistChart) - the same
//   PriceChart as the chart window with that window's indicators / periods / style, a bell on the alert bar and the view placed on
//   it; the earlier days are the warm-up of the indicators)
// - [2026-11-24] type=feat (HistoryTab detail: "추세 구조" - the lower highs check of the alert (고점 낮아짐 / 아님 / 판정 불가))

import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { SYMBOL_WINS, useStore } from '../store';
import { VwapTrailPanel } from './VwapTrailPanel';
import { PriceChart } from './PriceChart';
import { normalizeParams, OSCILLATORS, type IndicatorKey, type IndicatorParams } from '../../../shared/indicators';
import type { Bar } from '../../../shared/price';
import type { ChartRes } from '../../../shared/market';
import { alertSummary, BONUS_KEYS, BONUS_LABEL, COND_KEYS, COND_LABEL, hhmm, kindLabel, lowerHighLabel, lowerLowLabel, SETUP_LABEL, setupKeysOf, STAGE_KEYS, STAGE_LABEL, stageSummary, vwapHoldLabel } from '../../../shared/rebound';
import type { KakaoState, ReboundHistoryItem } from '../../../preload/index';
import type { Quote } from '../../../shared/kis';
import { probBuckets } from '../../../bot/shared/paper';

const KST = 9 * 3600000;
const when = (t: number) => new Date(t + KST).toISOString().slice(5, 16).replace('T', ' ');
const num = (x: number | undefined, d = 1) => (x === undefined || !Number.isFinite(x) ? '-' : x.toLocaleString('ko-KR', { minimumFractionDigits: d, maximumFractionDigits: d }));

function openSymbolChart(code: string) {
  const { setCodeAll, open } = useStore.getState();
  setCodeAll(code);
  open('chart', { code });
}

const DAY = 86400000;
/** KST midnight (epoch ms) of the day holding t */
export const kstDay0 = (t: number) => Math.floor((t + KST) / DAY) * DAY - KST;
/** weekdays from the day of t to today (both included) - enough trading days to reach that day */
export function daysBack(t: number, now = Date.now()): number {
  let n = 0;
  for (let d = kstDay0(t); d <= kstDay0(now); d += DAY) {
    const wd = new Date(d + KST).getUTCDay();
    if (wd !== 0 && wd !== 6) n++;
  }
  return Math.max(1, n);
}
/** the bars of the alert's day and the bars before it (indicator warm-up) */
export function splitDay(bars: Bar[], t: number): { day: Bar[]; warm: Bar[] } {
  const d0 = kstDay0(t);
  return { day: bars.filter((b) => b.t >= d0 && b.t < d0 + DAY), warm: bars.filter((b) => b.t < d0) };
}

type ChartOpts = { ind?: IndicatorKey[]; params?: IndicatorParams; style?: 'candle' | 'line' | 'ohlc'; vol?: boolean; sig?: boolean; tags?: boolean; paneH?: Record<string, number> };

const REQUIRED_IND: IndicatorKey[] = ['ma', 'vwap', 'rsi', 'macd', 'adx'];

/** [2026-11-28] the box beside the bell: what raised the alert, in a few lines (the alert text without the name line) */
function bellNote(item: ReboundHistoryItem): string[] {
  const body = alertSummary({ code: item.code, name: item.name, res: item.res }, 400).split('\n').slice(1);
  const req = item.res.setup ? [] : [`필수 ${COND_KEYS.filter((k) => item.res.conds?.[k]?.ok).map((k) => COND_LABEL[k].slice(0, 1)).join('')} 충족`];
  return [`🔔 ${kindLabel(item.res)}`, ...req, ...body].filter(Boolean).slice(0, 8);
}

/** [2026-11-23] 1-minute chart of the alert's day - same chart and settings as the chart window */
function HistChart({ item }: { item: ReboundHistoryItem }) {
  // the chart window's choices (indicators, periods, style, volume, signals); its defaults when no chart window is open
  const o = (useStore((s) => s.wins.find((w) => w.type === 'chart'))?.opts || {}) as ChartOpts;
  const ind = o.ind || ['ma', 'bb', 'macd'];
  const params = useMemo(() => normalizeParams(o.params), [o.params]);
  const t = item.res.snap.t;
  const days = Math.min(20, daysBack(t) + 1);
  const [res, setRes] = useState<{ key: string; bars: Bar[]; err: string }>({ key: '', bars: [], err: '' });
  const key = `${item.code}|${days}|${kstDay0(t)}`;
  useEffect(() => {
    let alive = true;
    void window.hts.call<ChartRes>('chart', { code: item.code, kind: 'min', n: 1, days }).then((r) => {
      if (alive) setRes({ key, bars: r.ok ? r.data.bars : [], err: r.ok ? '' : r.error });
    });
    return () => {
      alive = false;
    };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  const { day, warm } = useMemo(() => splitDay(res.key === key ? res.bars : [], t), [res, key, t]);
  const bodyRef = useRef<HTMLDivElement>(null);
  const [h, setH] = useState(300);
  useEffect(() => {
    const el = bodyRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setH(el.clientHeight));
    ro.observe(el);
    setH(el.clientHeight);
    return () => ro.disconnect();
  }, []);
  const chartH = Math.max(200, h);
  // [2026-11-28] what the user changed on this chart stays when another alert is picked (user): the zoom (bar count) and the
  // pane heights. Kept for this window only - the chart window's own settings are not written
  const [zoom, setZoom] = useState(0);
  const [paneH, setPaneH] = useState<Record<string, number> | undefined>(undefined);
  // [2026-11-28] always drawn here (user), whatever the chart window shows: the VWAP line (the alert's "VWAP 대비" figures) and
  // the indicators of the required conditions - B RSI, C MACD, D DI+ (ADX/DMI), E / F MA5 · MA20
  const shown = useMemo(() => {
    const list: IndicatorKey[] = ind.filter((k) => k !== 'investor');
    for (const k of REQUIRED_IND) if (!list.includes(k)) list.push(k);
    return list;
  }, [ind.join()]); // eslint-disable-line react-hooks/exhaustive-deps
  const nOsc = shown.filter((k) => OSCILLATORS.includes(k)).length + (o.vol === false ? 0 : 1);
  // more panes than the chart window may show (the required indicators): each one a little lower so the price pane keeps its room
  // [2026-11-28] default split (user): the price pane about 45 % of the height, the volume and indicator panes share the rest
  // (about 12 % each with four of them); it was capped at 100 px, which left a tall window almost all price pane
  const oscH = Math.max(44, Math.min(180, Math.floor((chartH * 0.48) / Math.max(1, nOsc)) - 8));
  const bell = useMemo(
    () => [{ t, id: item.id, title: `${kindLabel(item.res)} 알림 · 봉 ${hhmm(t)}${item.res.setup ? '' : ` · 가점 ${item.res.score}점`}`, note: bellNote(item) }],
    [t, item],
  );
  const loading = res.key !== key;
  return (
    <div className="rb-hist-chart">
      <div className="rb-hist-chart-bar">
        <b>{item.name}</b> <span className="muted">1분봉 · {new Date(kstDay0(t) + KST).toISOString().slice(0, 10)} · 알림 봉 {hhmm(t)}</span>
        <span className="muted small">{loading ? '불러오는 중…' : res.err ? `조회 오류: ${res.err}` : `${day.length}봉`} · 지표·기간·형태는 차트 창 설정을 따릅니다</span>
      </div>
      <div className="rb-hist-chart-body" ref={bodyRef}>
        {!loading && !res.err && !day.length && <div className="empty">그날 분봉을 받지 못했습니다 (지난 날짜 분봉은 최근 20거래일, 실전 서버에서만).</div>}
        {day.length > 0 && (
          <PriceChart
            key={`${key}|${item.id}`}
            bars={day}
            warm={warm}
            kind="min"
            n={1}
            indicators={shown}
            volume={o.vol !== false}
            paneHeights={paneH ?? o.paneH}
            onPaneHeights={setPaneH}
            defaultZoomSteps={5}
            viewCount={zoom || undefined}
            onViewCount={setZoom}
            trades={[]}
            alerts={bell}
            onAlertClick={(id) => void window.hts.reboundHistoryPopup(id)}
            focusT={t}
            date=""
            mode="index"
            axis="right"
            left={6}
            right={70}
            height={chartH}
            oscHeight={oscH}
            interactive
            tooltip={false}
            signals={o.sig ?? true}
            lineLabels={o.tags ?? true}
            params={params}
            style={o.style || 'candle'}
          />
        )}
      </div>
    </div>
  );
}

/** focus: "<history id>@<nonce>" - the popup's 열기 picks that alert (once per nonce) */
export function HistoryTab({ focus = '', bandsEl = null }: { focus?: string; bandsEl?: HTMLElement | null }) {
  const [items, setItems] = useState<ReboundHistoryItem[]>([]);
  const [sel, setSel] = useState<string | null>(null);
  const load = () => void window.hts.reboundHistory().then(setItems);
  useEffect(() => {
    load();
    const off = window.hts.onReboundUnread(() => load()); // a new alert / a popup closed by hand
    return () => void off();
  }, []);
  const cur = items.find((x) => x.id === sel) || null;
  // [2026-12-18] list (top) / detail (bottom) border: dragged height kept, first height = bar + 10 rows
  const leftRef = useRef<HTMLDivElement>(null);
  const [listH, setListH] = useState<number | null>(() => {
    const v = Number(localStorage.getItem('rbHistListH'));
    return Number.isFinite(v) && v >= 60 ? v : null;
  });
  const tenRows = () => {
    const list = listRef.current;
    if (!list) return 300;
    const bar = (list.querySelector('.rb-hist-bar') as HTMLElement | null)?.offsetHeight || 34;
    const row = (list.querySelector('.rb-hist-row') as HTMLElement | null)?.offsetHeight || 26;
    return bar + row * 10 + 2;
  };
  useEffect(() => {
    if (listH === null && items.length) setListH(tenRows());
  }, [items.length, listH]);
  const clampH = (h: number) => {
    const total = leftRef.current?.clientHeight || 600;
    return Math.round(Math.max(60, Math.min(total - 80, h)));
  };
  const startSplit = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const startY = e.clientY;
    const startH = listRef.current?.offsetHeight || listH || 300;
    let h = startH;
    const move = (ev: PointerEvent) => setListH((h = clampH(startH + ev.clientY - startY)));
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      localStorage.setItem('rbHistListH', String(h));
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  };
  const resetSplit = () => {
    localStorage.removeItem('rbHistListH');
    setListH(clampH(tenRows()));
  };
  const pick = (it: ReboundHistoryItem) => {
    setSel(it.id);
    // [2026-11-28] the picked alert's symbol goes to every open symbol window - chart, current price ... (user)
    // Only windows that are open follow a single click.
    const st = useStore.getState();
    if (st.wins.some((w) => SYMBOL_WINS.includes(w.type) && w.code !== it.code)) st.setCodeAll(it.code);
    if (!it.read) void window.hts.reboundHistoryRead([it.id]).then(load);
  };
  // [2026-12-04] (user 2026-12-04) a popup's 열기: pick its alert and scroll to it - waits for the list when the alert is new
  const focused = useRef('');
  useEffect(() => {
    if (!focus || focused.current === focus) return;
    const it = items.find((x) => x.id === focus.slice(0, focus.lastIndexOf('@')));
    if (!it) return;
    focused.current = focus;
    pick(it);
    requestAnimationFrame(() => listRef.current?.querySelector(`[data-id="${it.id}"]`)?.scrollIntoView({ block: 'center' }));
  }, [focus, items]); // eslint-disable-line react-hooks/exhaustive-deps
  const unread = items.filter((x) => !x.read).length;
  // [2026-12-08] (user 2026-12-08) current prices of the alerts that kept a probability: change since the alert, by probability band
  const [now, setNow] = useState<Record<string, Quote>>({});
  const quoteCodes = useMemo(() => [...new Set(items.map((x) => x.code))], [items]);
  useEffect(() => {
    if (!quoteCodes.length) return;
    let alive = true;
    let offset = 0;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      const out: Record<string, Quote> = {};
      const end = Math.min(offset + 40, quoteCodes.length);
      for (const code of quoteCodes.slice(offset, end)) {
        if (!alive) return;
        try {
          const r = await window.hts.call<Quote>('quote', code);
          if (r.ok && r.data && r.data.price > 0) out[code] = r.data;
        } catch {
          // Retry the quote on the next rotation.
        }
      }
      if (!alive) return;
      setNow((previous) => ({ ...previous, ...out }));
      offset = end === quoteCodes.length ? 0 : end;
      timer = setTimeout(() => void tick(), 30000);
    };
    void tick();
    return () => { alive = false; clearTimeout(timer); };
  }, [quoteCodes.join(',')]); // eslint-disable-line react-hooks/exhaustive-deps
  const alertPx = (it: ReboundHistoryItem) => it.price ?? it.res.snap.close;
  const sinceAlert = (it: ReboundHistoryItem): number | undefined => {
    const p = now[it.code]?.price;
    const a = alertPx(it);
    return p && a > 0 ? (p / a - 1) * 100 : undefined;
  };
  const bands = probBuckets(items, 0.02, sinceAlert);
  const withProb = items.filter((x) => x.prob !== undefined).length;
  // [2026-11-28] up / down keys move through the list (user); the row is scrolled into view
  const listRef = useRef<HTMLDivElement>(null);
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    if (!items.length) return;
    e.preventDefault();
    const i = items.findIndex((x) => x.id === sel);
    const j = i < 0 ? 0 : Math.min(items.length - 1, Math.max(0, i + (e.key === 'ArrowDown' ? 1 : -1)));
    if (j === i) return;
    pick(items[j]);
    listRef.current?.querySelector(`[data-id="${items[j].id}"]`)?.scrollIntoView({ block: 'nearest' });
  };

  return (
    <div className="rb-hist-wrap">
    {/* [2026-12-08] (user 2026-12-08) the probability bands sit in the tab row as chips (band · 상승 비율 · 평균 등락률), so the list,
        detail and chart get the full height below it */}
    {bandsEl &&
      createPortal(
        <span className="rb-prob-chips" title={`알림 때 Edge AI 확률 구간별 - 알림가 대비 현재가 상승 비율 · 평균 등락률(%) · 확률 있는 알림 ${withProb}건 / 전체 ${items.length}건`}>
          {!bands.length ? (
            <span className="muted small">{withProb ? '현재가를 읽는 중...' : '확률이 기록된 알림 없음 (2026-12-08 이후 알림)'}</span>
          ) : (
            bands.map((b) => (
              <span key={b.lo} className="rb-prob-chip" title={`매수 확률 ${b.lo.toFixed(2)} ~ ${b.hi.toFixed(2)} · ${b.n}건 · 상승 ${b.wins} / 하락 ${b.n - b.wins} · 상승 비율 ${b.winRate.toFixed(0)}% · 평균 등락률 ${b.meanPct >= 0 ? '+' : ''}${b.meanPct.toFixed(2)}%`}>
                <span className="mono">
                  {b.lo.toFixed(2).replace(/^0/, '')}~{b.hi.toFixed(2).replace(/^0/, '')}
                </span>
                <b className={b.winRate >= 50 ? 'gain' : ''}>{b.winRate.toFixed(0)}%</b>
                <b className={b.meanPct > 0 ? 'gain' : b.meanPct < 0 ? 'loss' : ''}>
                  {b.meanPct >= 0 ? '+' : ''}
                  {b.meanPct.toFixed(2)}
                </b>
              </span>
            ))
          )}
        </span>,
        bandsEl,
      )}
    <div className="rb-hist">
      <div className="rb-hist-left" ref={leftRef}>
      <div className="rb-hist-list" ref={listRef} tabIndex={0} onKeyDown={onKey} style={{ height: listH ?? 300 }}>
        <div className="rb-hist-bar">
          <span className="muted">
            {items.length}건{unread ? ` · 미확인 ${unread}건` : ''}
          </span>
          <button type="button" className="mini" disabled={!unread} onClick={() => void window.hts.reboundHistoryRead(null).then(load)}>
            모두 확인
          </button>
          <button type="button" className="mini" disabled={!items.length} onClick={() => window.confirm('알림 히스토리를 모두 지울까요?') && void window.hts.reboundHistoryRemove(null).then(() => (setSel(null), load()))}>
            전체 삭제
          </button>
        </div>
        {!items.length && <p className="muted small rb-hist-empty">아직 알림이 없습니다. 감지되어 팝업이 뜬 알림이 여기에 쌓입니다 (최대 500건).</p>}
        {items.map((it) => {
          const current = now[it.code]?.changePct;
          const hasCurrent = current !== undefined && Number.isFinite(current);
          const change = hasCurrent ? current : it.changePct;
          return (
            <div
              key={it.id}
              data-id={it.id}
              className={`rb-hist-row ${it.id === sel ? 'on' : ''} ${it.read ? '' : 'unread'}`}
              onClick={() => pick(it)}
              onDoubleClick={() => {
                openSymbolChart(it.code);
                useStore.getState().open('quote', { code: it.code });
              }}
            >
              <i title={it.read ? '확인함' : '미확인'} />
              <span className="rb-hist-when">{when(it.at)}</span>
              <b title={`${it.code} · 더블클릭하면 현재가와 차트 열기`}>{it.name}</b>
              {change !== undefined && Number.isFinite(change) && (
                <span className={'rb-hist-pct mono ' + (change > 0 ? 'up' : change < 0 ? 'down' : 'muted')}
                  title={hasCurrent ? '현재가의 전일 종가 대비 등락률' : '감지 당시 전일 종가 대비 등락률'}>
                  {change > 0 ? '+' : ''}{num(change, 2)}%
                </span>
              )}
              {it.prob !== undefined && (
                <span className="rb-hist-prob mono" title={`알림 때 Edge AI 확률${sinceAlert(it) === undefined ? '' : ` · 알림가 대비 ${sinceAlert(it)! >= 0 ? '+' : ''}${sinceAlert(it)!.toFixed(2)}%`}`}>
                  {it.prob.toFixed(3)}
                </span>
              )}
              <span className="rb-hist-score" title={kindLabel(it.res)}>{it.res.setup ? SETUP_LABEL[it.res.setup] : `${it.res.score}점`}</span>
              {it.kakao && <span className={it.kakao === 'sent' ? 'rb-ok' : 'rb-warn'} title={it.kakao === 'sent' ? '카카오톡 전송됨' : `카카오톡 전송 실패: ${it.kakaoError || ''}`}>톡</span>}
            </div>
          );
        })}
      </div>
      <div className="rb-hist-split" onPointerDown={startSplit} onDoubleClick={resetSplit} title="끌어서 목록 높이 조절 · 더블클릭: 10줄 높이로" />
      <div className="rb-hist-detail">
        {!cur ? (
          <p className="muted">위 목록에서 알림을 고르면 내역과 그날 분봉 차트가 표시됩니다.</p>
        ) : (
          <>
            <h3>
              {cur.name} <span className="muted">({cur.code})</span>
            </h3>
            <p>
              {new Date(cur.at + KST).toISOString().slice(0, 19).replace('T', ' ')} 감지 · 봉 {hhmm(cur.res.snap.t)} · {num(cur.price ?? cur.res.snap.close, 0)}원
              {cur.changePct === undefined ? '' : ` (${cur.changePct >= 0 ? '+' : ''}${num(cur.changePct, 2)}%)`} · {cur.res.setup ? kindLabel(cur.res) : `가점 ${cur.res.score}점`}
            </p>
            {cur.res.setups && (
              <>
                <h4>추가 유형{cur.res.setup ? ` - 감지: ${SETUP_LABEL[cur.res.setup]}` : ''}</h4>
                <ul>
                  {setupKeysOf(cur.res.setups).map((k) => (
                    <li key={k} className={cur.res.setups![k].ok ? 'ok' : 'no'}>
                      <b>{cur.res.setups![k].ok ? '✓' : '·'}</b> {SETUP_LABEL[k]} <span className="muted">{cur.res.setups![k].note}</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
            {/* [2026-12-06] an extra kind made the hit: the classic conditions did not take part - folded */}
            {(() => {
              const classic = (
                <>
                  <h4>필수 조건</h4>
                  <ul>
                    {COND_KEYS.map((k) => (
                      <li key={k} className={cur.res.conds[k].ok ? 'ok' : 'no'}>
                        <b>{cur.res.conds[k].ok ? '✓' : '·'}</b> {COND_LABEL[k]} <span className="muted">{cur.res.conds[k].note}</span>
                      </li>
                    ))}
                  </ul>
                  <h4>가점</h4>
                  <ul>
                    {BONUS_KEYS.map((k) => (
                      <li key={k} className={cur.res.bonus[k].ok ? 'ok' : 'no'}>
                        <b>{cur.res.bonus[k].ok ? '✓' : '·'}</b> {BONUS_LABEL[k]} <span className="muted">{cur.res.bonus[k].note}</span>
                      </li>
                    ))}
                    {/* [2026-12-06] a history item from before v1.1.38 counted 반등 구간 거래량 감소 in its score - shown so the count adds up */}
                    {(() => {
                      const old = (cur.res.bonus as Record<string, { ok: boolean; note: string } | undefined>).volDry;
                      return old ? (
                        <li className={old.ok ? 'ok' : 'no'}>
                          <b>{old.ok ? '✓' : '·'}</b> 반등 구간 거래량 감소 <span className="muted">{old.note} (v1.1.38 에서 삭제된 가점{old.ok ? ' - 이 기록의 점수에는 1점 포함' : ''})</span>
                        </li>
                      ) : null;
                    })()}
                  </ul>
                </>
              );
              return cur.res.setup ? (
                <details>
                  <summary className="muted">바닥 반등 초입 조건 (이번 감지에 쓰이지 않음)</summary>
                  {classic}
                </details>
              ) : (
                classic
              );
            })()}
            {(cur.res.lowerHigh || cur.res.lowerLow) && (
              <>
                <h4>추세 구조</h4>
                <ul>
                  {cur.res.lowerHigh && (
                    <li className={cur.res.lowerHigh.state === 'lh' ? 'warn' : cur.res.lowerHigh.state === 'no' ? 'ok' : 'no'}>
                      <b>{cur.res.lowerHigh.state === 'lh' ? '!' : cur.res.lowerHigh.state === 'no' ? '✓' : '·'}</b> {lowerHighLabel(cur.res.lowerHigh)}{' '}
                      <span className="muted">{cur.res.lowerHigh.note}</span>
                    </li>
                  )}
                  {/* [2026-12-14] lower lows (missing in items from before it) */}
                  {cur.res.lowerLow && (
                    <li className={cur.res.lowerLow.state === 'll' ? 'warn' : cur.res.lowerLow.state === 'no' ? 'ok' : 'no'}>
                      <b>{cur.res.lowerLow.state === 'll' ? '!' : cur.res.lowerLow.state === 'no' ? '✓' : '·'}</b> {lowerLowLabel(cur.res.lowerLow)}{' '}
                      <span className="muted">{cur.res.lowerLow.note}</span>
                    </li>
                  )}
                </ul>
              </>
            )}
            {cur.res.stages && (
              <>
                {/* [2026-12-04] (user 2026-12-04) 단계 판단: 낌새 -> 확인 -> 추세 */}
                <h4>단계 판단 (낌새 → 확인 → 추세) {stageSummary(cur.res.stages)}</h4>
                <ul>
                  {STAGE_KEYS.map((k) => (
                    <li key={k} className={cur.res.stages![k].ok ? 'ok' : 'no'}>
                      <b>{cur.res.stages![k].ok ? '✓' : '·'}</b> {STAGE_LABEL[k]} <span className="muted">{cur.res.stages![k].note}</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
            <VwapTrailPanel key={`${cur.code}/${kstDay0(cur.at)}`} day={new Date(cur.at + KST).toISOString().slice(0, 10).replaceAll('-', '')} code={cur.code} />
            <h4>지표</h4>
            <p className="rb-hist-ind">
              RSI {num(cur.res.snap.rsi)} / {num(cur.res.snap.rsiSignal)} · MACD {num(cur.res.snap.macd)} / {num(cur.res.snap.macdSignal)} · DI+ {num(cur.res.snap.diPlus)} / DI- {num(cur.res.snap.diMinus)} / ADX {num(cur.res.snap.adx)}
              <br />
              MA5 각도 {num(cur.res.snap.angle)}° · VWAP 대비 {num(cur.res.snap.vwapPct, 2)}%{vwapHoldLabel(cur.res.snap.vwapHold) ? ` (${vwapHoldLabel(cur.res.snap.vwapHold)})` : ''} · MA5 {num(cur.res.snap.ma5, 0)} / MA20 {num(cur.res.snap.ma20, 0)} / MA60 {num(cur.res.snap.ma60, 0)}
            </p>
            {cur.kakao && <p className={cur.kakao === 'sent' ? 'rb-ok' : 'rb-warn'}>{cur.kakao === 'sent' ? '카카오톡으로 전송했습니다.' : `카카오톡 전송 실패: ${cur.kakaoError || ''}`}</p>}
            <div className="rb-hist-actions">
              <button type="button" onClick={() => openSymbolChart(cur.code)} title="이 종목을 열린 종목 창에 표시하고 차트 창을 앞으로">
                종목 열기
              </button>
              <button type="button" onClick={() => void window.hts.reboundHistoryPopup(cur.id)}>
                팝업으로 보기
              </button>
              <button type="button" onClick={() => void window.hts.reboundHistoryRemove([cur.id]).then(() => (setSel(null), load()))}>
                삭제
              </button>
            </div>
          </>
        )}
      </div>
      </div>
      {cur ? <HistChart item={cur} /> : <div className="rb-hist-chart empty muted">분봉 차트</div>}
    </div>
    </div>
  );
}

const day = (t: number) => (t ? new Date(t + KST).toISOString().slice(0, 16).replace('T', ' ') : '-');

export function KakaoTab({ enabled, onEnabled }: { enabled: boolean; onEnabled: (on: boolean) => void }) {
  const [st, setSt] = useState<KakaoState | null>(null);
  const [key, setKey] = useState('');
  const [secret, setSecret] = useState('');
  const [uri, setUri] = useState('');
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    void window.hts.reboundKakaoState().then((s) => (setSt(s), setUri(s.redirectUri)));
  }, []);
  if (!st) return null;
  const run = async (fn: () => Promise<{ ok: boolean; state: KakaoState; error?: string }>, okText: string) => {
    setBusy(true);
    setMsg('');
    try {
      const r = await fn();
      setSt(r.state);
      setMsg(r.ok ? okText : r.error || '실패했습니다.');
    } finally {
      setBusy(false);
    }
  };
  const sample = alertSummary({ code: '448900', name: '한국피아이엠', price: 38500, changePct: -2.41, res: null });

  return (
    <div className="rb-body rb-kakao">
      <section className="rb-top">
        <label className="check rb-onoff">
          <input type="checkbox" checked={enabled} onChange={(e) => onEnabled(e.target.checked)} /> <b>알림을 내 카카오톡으로 보내기</b>
        </label>
        <span className="muted">
          상태: <b>{!st.configured ? '키 미등록' : !st.loggedIn ? '로그인 필요' : '사용 가능'}</b>
          {st.lastSentAt ? ` · 마지막 전송 ${day(st.lastSentAt)}` : ''}
        </span>
        <span className="muted small">체크를 바꾼 뒤 아래 "저장"을 눌러야 적용됩니다. 팝업이 뜨는 알림마다 요약 1건을 "나와의 채팅"으로 보냅니다.</span>
      </section>

      <section>
        <h3>1. 카카오 앱 정보</h3>
        <div className="rb-kform">
          <label>
            REST API 키 {st.keyHint && <span className="muted">(저장됨: {st.keyHint})</span>}
            <input type="password" value={key} placeholder={st.configured ? '바꿀 때만 입력' : 'REST API 키'} onChange={(e) => setKey(e.target.value)} autoComplete="off" />
          </label>
          <label>
            클라이언트 시크릿 {st.hasSecret && <span className="muted">(저장됨)</span>}
            <input type="password" value={secret} placeholder="콘솔에서 켜져 있을 때만" onChange={(e) => setSecret(e.target.value)} autoComplete="off" />
          </label>
          <label className="wide">
            리다이렉트 URI (콘솔에 등록한 값과 똑같이)
            <input type="text" value={uri} onChange={(e) => setUri(e.target.value)} spellCheck={false} />
          </label>
        </div>
        <div className="rb-row">
          <button type="button" disabled={busy || (!key && !secret && uri === st.redirectUri)} onClick={() => void run(() => window.hts.reboundKakaoSave({ restKey: key, clientSecret: secret || undefined, redirectUri: uri }), '저장했습니다.').then(() => (setKey(''), setSecret('')))}>
            앱 정보 저장
          </button>
          {st.hasSecret && (
            <button type="button" disabled={busy} onClick={() => void run(() => window.hts.reboundKakaoSave({ clientSecret: '' }), '시크릿을 지웠습니다.')}>
              시크릿 지우기
            </button>
          )}
        </div>
      </section>

      <section>
        <h3>2. 카카오 로그인</h3>
        <p className="muted small">
          로그인 창에서 본인 카카오 계정으로 로그인하고 "카카오톡 메시지 전송"에 동의합니다. 로그인 정보는 이 PC의 Windows 계정으로 암호화해 저장하며, 약 2개월 동안 자동으로 갱신됩니다.
        </p>
        <div className="rb-row">
          <button type="button" className="primary" disabled={busy || !st.configured} onClick={() => void run(() => window.hts.reboundKakaoLogin(), '로그인했습니다.')}>
            {st.loggedIn ? '다시 로그인' : '카카오 로그인'}
          </button>
          <button type="button" disabled={busy || !st.loggedIn} onClick={() => void run(() => window.hts.reboundKakaoTest(), '테스트 메시지를 보냈습니다. 카카오톡 "나와의 채팅"을 확인하세요.')}>
            테스트 메시지 보내기
          </button>
          <button type="button" disabled={busy || !st.loggedIn} onClick={() => void run(() => window.hts.reboundKakaoLogout(), '로그아웃했습니다.')}>
            로그아웃
          </button>
          {st.loggedIn && <span className="muted small">로그인 유지: {day(st.refreshExpiresAt)} 까지 (쓸 때마다 연장)</span>}
        </div>
        {(msg || st.lastError) && <p className={msg && !/실패|오류|필요|닫았/.test(msg) ? 'rb-ok' : 'rb-warn'}>{msg || st.lastError}</p>}
      </section>

      <section>
        <h3>3. 봇 선별 결과도 카카오톡으로 받기</h3>
        <p className="muted small">
          봇 → 데이터 작업의 "선별 결과 메일"이 메일을 보낼 때, 선별 종목의 종목코드와 종목명만 카카오톡으로 같이 보냅니다. 메일은 봇(파이썬)이 보내므로 봇용 로그인 파일이 따로 필요합니다. 아래 버튼을 누르면 로그인 창이 한 번 더 뜨고, 파일 두 개를{' '}
          <b>{st.botDir}</b> 에 만듭니다.
        </p>
        <div className="rb-row">
          <button type="button" disabled={busy || !st.configured} onClick={() => void run(() => window.hts.reboundKakaoBotFiles(), '봇용 로그인 파일을 만들었습니다. 다음 선별 결과 메일부터 카카오톡으로도 옵니다.')}>
            {st.botFiles ? '봇용 로그인 파일 다시 만들기' : '봇용 로그인 파일 만들기'}
          </button>
          <span className={st.botFiles ? 'rb-ok' : 'muted'}>{st.botFiles ? '파일 있음 - 이 PC에서 도는 선별 작업은 카카오톡으로도 보냅니다' : '파일 없음 - 선별 결과는 메일로만 갑니다'}</span>
        </div>
        <p className="muted small">
          이 두 파일(kakao_config.json, kakao_token.json)은 암호화되지 않은 파일입니다. 라즈베리파이에서 작업을 돌린다면 두 파일을 파이의 ~/.kakao/ 폴더로 복사하세요. 2개월 넘게 한 번도 보내지 않으면 다시 만들어야 합니다.
        </p>
      </section>

      <section>
        <h3>보내는 내용 (예시)</h3>
        <pre className="rb-sample">{sample}</pre>
      </section>

      <section>
        <h3>카카오 디벨로퍼스 설정 순서</h3>
        <ol className="rb-guide">
          <li>developers.kakao.com 에 본인 카카오 계정으로 로그인 → 앱 → 앱 추가 (이름·회사명은 아무 값).</li>
          <li>앱 → 플랫폼 키 → REST API 키: 키 값을 복사해 위 "REST API 키"에 넣습니다. 같은 화면의 리다이렉트 URI에 위 주소(기본 http://localhost:5000/oauth)를 등록합니다.</li>
          <li>같은 화면에 클라이언트 시크릿이 "사용함"이면 그 값을 위에 넣고, "사용 안 함"이면 비워 둡니다.</li>
          <li>카카오 로그인 → 사용 설정: 상태를 ON 으로.</li>
          <li>카카오 로그인 → 동의항목 → 카카오톡 메시지 전송(talk_message): "선택 동의"로 설정.</li>
          <li>(선택) 메시지의 "종목 보기" 버튼을 쓰려면 앱 → 제품 링크 관리 → 웹 도메인에 https://m.stock.naver.com 을 등록합니다. 등록하지 않아도 메시지는 옵니다.</li>
          <li>여기서 "앱 정보 저장" → "카카오 로그인" → "테스트 메시지 보내기" 순서로 확인합니다.</li>
        </ol>
        <p className="muted small">본인에게 보내는 메시지라 비즈니스 인증이나 검수는 필요 없습니다. 카카오톡에서 "나와의 채팅" 알림이 꺼져 있으면 소리 없이 쌓이기만 합니다.</p>
      </section>
    </div>
  );
}
