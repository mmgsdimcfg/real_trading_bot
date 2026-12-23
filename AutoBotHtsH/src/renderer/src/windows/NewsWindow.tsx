// Update log
// - [2026-12-24] type=feat owner=antigravity - Upgraded Stock News window: multi-source feed (KIS + Naver + KRX KIND),
//   article/disclosure body viewer, clickable related stock chips, rule + optional Gemini sentiment/summary card,
//   live investor flow card, background alert history tab and alert/Gemini settings tab

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { SymbolSearch } from '../components/SymbolSearch';
import { useSymbol } from '../hooks';
import { useStore, type Win } from '../store';
import {
  NEWS_ALERT_DEFAULTS,
  sentimentLabel,
  sourceKindLabel,
  type NewsAlertConfig,
  type NewsAlertItem,
  type NewsAnalysis,
  type NewsDetailResult,
  type NewsFeedResult,
  type NewsFlowSummary,
  type NewsItem,
  type NewsWatcherStatus,
} from '../../../shared/news';

type Mode = 'feed' | 'alerts' | 'settings';
type Filter = 'all' | 'news' | 'notice' | 'signal';

const fmtDt = (date: string, time: string) => {
  const d = (date || '').replace(/\D/g, '');
  const t = (time || '').replace(/\D/g, '').padEnd(4, '0');
  if (d.length < 8) return `${date} ${time}`;
  return `${d.slice(4, 6)}.${d.slice(6, 8)} ${t.slice(0, 2)}:${t.slice(2, 4)}`;
};

const fmtSigned = (v: number | undefined, suffix = '주') => {
  if (v === undefined || !Number.isFinite(v)) return '-';
  return `${v > 0 ? '+' : ''}${Math.round(v).toLocaleString('ko-KR')}${suffix}`;
};

function fmtAmt(v: number | undefined) {
  if (v === undefined || !Number.isFinite(v)) return '';
  const sign = v > 0 ? '+' : '';
  return Math.abs(v) >= 100 ? `${sign}${(v / 100).toFixed(1)}억` : `${sign}${Math.round(v).toLocaleString('ko-KR')}백만`;
}

function StockChips({
  codes,
  currentCode,
  onChart,
  onNews,
}: {
  codes: string[];
  currentCode?: string;
  onChart: (code: string) => void;
  onNews: (code: string) => void;
}) {
  const [names, setNames] = useState<Record<string, string>>({});
  const key = codes.join(',');
  useEffect(() => {
    let live = true;
    if (!codes.length) return;
    void Promise.all(codes.map((c) => window.hts.symbol(c).then((m) => [c, m?.name || ''] as const))).then(
      (rows) => live && setNames(Object.fromEntries(rows)),
    );
    return () => {
      live = false;
    };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!codes.length) return null;
  return (
    <div className="nw-chips">
      {codes.map((c) => (
        <span key={c} className={`nw-chip ${c === currentCode ? 'cur' : ''}`}>
          <button type="button" className="nw-chip-main" title={`${names[c] || c} (${c}) 차트 열기`} onClick={() => onChart(c)}>
            {names[c] || c} <i>{c}</i>
          </button>
          {c !== currentCode && (
            <button type="button" className="nw-chip-sub" title="이 종목 뉴스 보기" onClick={() => onNews(c)}>
              뉴스
            </button>
          )}
        </span>
      ))}
    </div>
  );
}

function AnalysisCard({
  analysis,
  hasGeminiKey,
  analyzing,
  onGemini,
}: {
  analysis: NewsAnalysis;
  hasGeminiKey: boolean;
  analyzing?: boolean;
  onGemini?: () => void;
}) {
  const cls = analysis.sentiment;
  return (
    <div className={`nw-card nw-analysis ${cls}`}>
      <div className="nw-card-head">
        <span className={`nw-sent ${cls}`}>{sentimentLabel(analysis.sentiment)}</span>
        <span className="nw-score mono">{analysis.score > 0 ? `+${analysis.score}` : analysis.score}점</span>
        <span className="nw-meta">{analysis.category}</span>
        <span className="nw-engine">{analysis.engine === 'gemini' ? 'Gemini AI' : '규칙 분석'}</span>
        {onGemini && hasGeminiKey && (
          <button type="button" className="mini nw-ai-btn" disabled={analyzing} onClick={onGemini}>
            {analyzing ? 'AI 분석 중…' : analysis.engine === 'gemini' ? 'AI 재분석' : 'AI 심층 요약'}
          </button>
        )}
      </div>
      <p className="nw-sum-text">{analysis.summary}</p>
      {analysis.reasons.length > 0 && (
        <ul className="nw-reasons">
          {analysis.reasons.map((r, idx) => (
            <li key={idx}>{r}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function FlowCard({ flow, loading }: { flow?: NewsFlowSummary; loading?: boolean }) {
  if (loading && !flow) {
    return (
      <div className="nw-card nw-flow">
        <div className="nw-card-head"><b>수급 동향</b><span className="muted small">조회 중…</span></div>
      </div>
    );
  }
  if (!flow) return null;
  const chgCls = flow.changePct === undefined ? '' : flow.changePct > 0 ? 'gain' : flow.changePct < 0 ? 'loss' : '';
  return (
    <div className="nw-card nw-flow">
      <div className="nw-card-head">
        <b>수급 동향</b>
        {flow.price !== undefined && (
          <span className={`mono ${chgCls}`}>
            {Math.round(flow.price).toLocaleString('ko-KR')}원
            {flow.changePct !== undefined ? ` (${flow.changePct >= 0 ? '+' : ''}${flow.changePct.toFixed(2)}%)` : ''}
          </span>
        )}
        {flow.intradayHms && <span className="muted small nw-right">장중 {flow.intradayHms.slice(0, 2)}:{flow.intradayHms.slice(2, 4)} 기준</span>}
      </div>
      <div className="nw-flow-grid">
        <div>
          <span className="muted small">장중 외인 추정</span>
          <b className={`mono ${(flow.intradayForeign ?? 0) > 0 ? 'gain' : (flow.intradayForeign ?? 0) < 0 ? 'loss' : ''}`}>
            {fmtSigned(flow.intradayForeign)}
          </b>
        </div>
        <div>
          <span className="muted small">장중 기관 추정</span>
          <b className={`mono ${(flow.intradayInst ?? 0) > 0 ? 'gain' : (flow.intradayInst ?? 0) < 0 ? 'loss' : ''}`}>
            {fmtSigned(flow.intradayInst)}
          </b>
        </div>
        <div>
          <span className="muted small">최근 {flow.recentDays ?? 5}일 외인</span>
          <b className={`mono ${(flow.recentForeign ?? 0) > 0 ? 'gain' : (flow.recentForeign ?? 0) < 0 ? 'loss' : ''}`}>
            {fmtSigned(flow.recentForeign)} {flow.recentForeignAmt !== undefined ? <em>{fmtAmt(flow.recentForeignAmt)}</em> : null}
          </b>
        </div>
        <div>
          <span className="muted small">최근 {flow.recentDays ?? 5}일 기관</span>
          <b className={`mono ${(flow.recentInst ?? 0) > 0 ? 'gain' : (flow.recentInst ?? 0) < 0 ? 'loss' : ''}`}>
            {fmtSigned(flow.recentInst)} {flow.recentInstAmt !== undefined ? <em>{fmtAmt(flow.recentInstAmt)}</em> : null}
          </b>
        </div>
      </div>
      <p className="nw-flow-line">{flow.summary}</p>
    </div>
  );
}

export function resolveActiveNews(
  detail: NewsDetailResult | null,
  selectedItem: NewsItem | null,
): { item: NewsItem | null; analysis: NewsAnalysis | undefined } {
  if (detail && selectedItem && detail.item?.id === selectedItem.id) {
    return { item: detail.item, analysis: detail.analysis };
  }
  return { item: selectedItem, analysis: selectedItem?.analysis };
}

export function NewsWindow({ win }: { win: Win }) {
  const sym = useSymbol(win.code);
  const watch = useStore((s) => s.watch);
  const setOpts = useStore((s) => s.setOpts);
  const setCode = useStore((s) => s.setCode);
  const openWin = useStore((s) => s.open);

  const mode: Mode = win.opts?.newsTab === 'alerts' || win.opts?.newsTab === 'settings' ? win.opts.newsTab : 'feed';
  const setMode = (m: Mode) => setOpts(win.id, { newsTab: m });

  const [filter, setFilter] = useState<Filter>('all');
  const [feed, setFeed] = useState<NewsFeedResult | null>(null);
  const [loadingFeed, setLoadingFeed] = useState(false);
  const [feedError, setFeedError] = useState('');
  const [selectedId, setSelectedId] = useState<string>('');
  const [detail, setDetail] = useState<NewsDetailResult | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [analyzingAi, setAnalyzingAi] = useState(false);
  const [flow, setFlow] = useState<NewsFlowSummary | undefined>(undefined);

  const [status, setStatus] = useState<NewsWatcherStatus | null>(null);
  const [alerts, setAlerts] = useState<NewsAlertItem[]>([]);
  const [selectedAlertId, setSelectedAlertId] = useState<string>('');

  const [cfg, setCfg] = useState<NewsAlertConfig>(NEWS_ALERT_DEFAULTS);
  const [savedCfg, setSavedCfg] = useState('');
  const [geminiInput, setGeminiInput] = useState('');
  const [msg, setMsg] = useState('');
  const [busyCfg, setBusyCfg] = useState(false);

  const reqSeq = useRef(0);

  const loadFeed = useCallback(async (code: string) => {
    setLoadingFeed(true);
    setFeedError('');
    try {
      const [res, fl] = await Promise.all([window.hts.newsFeed(code), window.hts.newsFlow(code).catch(() => undefined)]);
      const items = res?.items || [];
      setFeed(res);
      if (fl) setFlow(fl);
      setSelectedId((prev) => (items.some((x) => x.id === prev) ? prev : items[0]?.id || ''));
    } catch (e) {
      setFeedError((e as Error)?.message || '뉴스를 불러오지 못했습니다.');
    } finally {
      setLoadingFeed(false);
    }
  }, []);

  useEffect(() => {
    setDetail(null);
    setSelectedId('');
    void loadFeed(win.code);
    const t = setInterval(() => void loadFeed(win.code), 60_000);
    return () => clearInterval(t);
  }, [win.code, loadFeed]);

  useEffect(() => {
    void window.hts.newsStatus().then(setStatus).catch(() => undefined);
    void window.hts.newsHistory().then(setAlerts).catch(() => undefined);
    void window.hts
      .newsConfig()
      .then((c) => {
        setCfg(c);
        setSavedCfg(JSON.stringify(c));
      })
      .catch(() => undefined);
    const offSt = window.hts.onNewsStatus(setStatus);
    const offAl = window.hts.onNewsAlert((ev) => setAlerts((prev) => [ev, ...prev.filter((x) => x.id !== ev.id)]));
    return () => {
      void offSt();
      void offAl();
    };
  }, []);

  useEffect(() => {
    if (typeof win.opts?.newsFocusId === 'string' && win.opts.newsFocusId) {
      setSelectedAlertId(win.opts.newsFocusId);
    }
  }, [win.opts?.newsFocusId, win.opts?.newsFocusAt]);

  const filteredItems = useMemo(() => {
    const items = feed?.items || [];
    if (filter === 'news') return items.filter((x) => !x.isDisclosure);
    if (filter === 'notice') return items.filter((x) => x.isDisclosure);
    if (filter === 'signal') return items.filter((x) => x.analysis && x.analysis.sentiment !== 'neutral');
    return items;
  }, [feed, filter]);

  const selectedItem = useMemo(
    () => (feed?.items || []).find((x) => x.id === selectedId) || null,
    [feed, selectedId],
  );

  const loadDetail = useCallback(async (item: NewsItem, forceGemini = false) => {
    const seq = ++reqSeq.current;
    if (forceGemini) setAnalyzingAi(true);
    else setLoadingDetail(true);
    try {
      const res = await window.hts.newsDetail(item, forceGemini);
      if (seq !== reqSeq.current) return;
      setDetail(res);
      if (res.flow) setFlow(res.flow);
    } catch {
      /* fallback keeps rule preview */
    } finally {
      if (seq === reqSeq.current) {
        setLoadingDetail(false);
        setAnalyzingAi(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!selectedItem || mode !== 'feed') return;
    void loadDetail(selectedItem, false);
  }, [selectedItem?.id, mode]); // eslint-disable-line react-hooks/exhaustive-deps

  const openChart = (c: string) => openWin('chart', { code: c });
  const switchNews = (c: string) => {
    setCode(win.id, c);
    setMode('feed');
  };

  const selectedAlert = useMemo(
    () => alerts.find((x) => x.id === selectedAlertId) || alerts[0] || null,
    [alerts, selectedAlertId],
  );

  const pickAlert = (ev: NewsAlertItem) => {
    setSelectedAlertId(ev.id);
    if (!ev.read) void window.hts.newsHistoryRead([ev.id]).then(setAlerts);
  };

  const dirtyCfg = JSON.stringify(cfg) !== savedCfg;
  const saveCfg = async () => {
    setBusyCfg(true);
    setMsg('');
    try {
      const r = await window.hts.newsSaveConfig(cfg);
      setCfg(r.config);
      setSavedCfg(JSON.stringify(r.config));
      setStatus(r.status);
      setMsg('저장했습니다.');
    } catch (e) {
      setMsg((e as Error).message || '저장 실패');
    } finally {
      setBusyCfg(false);
    }
  };

  const saveGeminiKey = async (key: string) => {
    setBusyCfg(true);
    setMsg('');
    try {
      const r = await window.hts.newsSaveGeminiKey(key);
      setStatus(r.status);
      if (r.ok) {
        setGeminiInput('');
        setMsg(key.trim() ? 'Gemini API 키를 암호화 저장했습니다.' : 'Gemini API 키를 삭제했습니다.');
      } else {
        setMsg(r.error || '키 저장 실패');
      }
    } finally {
      setBusyCfg(false);
    }
  };

  const toggleWatch = async () => {
    if (!status) return;
    const st = await window.hts.newsEnable(!status.enabled);
    setStatus(st);
    setCfg((prev) => ({ ...prev, enabled: st.enabled }));
    setSavedCfg((prev) => {
      try {
        return JSON.stringify({ ...(JSON.parse(prev) as NewsAlertConfig), enabled: st.enabled });
      } catch {
        return prev;
      }
    });
  };

  const { item: activeItem, analysis: activeAnalysis } = resolveActiveNews(detail, selectedItem);

  return (
    <div className="list-win nw-root">
      <div className="win-tb nw-tb">
        <SymbolSearch compact value={win.code} onPick={(c) => setCode(win.id, c)} />
        <b className="nowrap">{sym?.name || win.code}</b>
        <span className="mono muted small">{win.code}</span>
        <span className="seg nw-modes">
          <button type="button" className={mode === 'feed' ? 'on' : ''} onClick={() => setMode('feed')}>
            종목뉴스
          </button>
          <button type="button" className={mode === 'alerts' ? 'on' : ''} onClick={() => setMode('alerts')}>
            알림{status?.unread ? <em className="nw-badge">{status.unread}</em> : null}
          </button>
          <button type="button" className={mode === 'settings' ? 'on' : ''} onClick={() => setMode('settings')}>
            설정
          </button>
        </span>
        <button
          type="button"
          className={`mini nw-watch-pill ${status?.enabled ? 'on' : ''}`}
          title="클릭하여 관심종목·보유종목 뉴스 실시간 감시 켜기/끄기"
          onClick={() => void toggleWatch()}
        >
          {status?.enabled ? `감시 중 · ${status.codes}종목` : '감시 꺼짐'}
        </button>
        {mode === 'feed' && (
          <button type="button" className="mini" disabled={loadingFeed} onClick={() => void loadFeed(win.code)}>
            {loadingFeed ? '갱신 중…' : '새로고침'}
          </button>
        )}
      </div>

      {mode === 'feed' && (
        <>
          <div className="nw-filter-bar">
            <span className="nw-filters">
              {([['all', '전체'], ['news', '뉴스'], ['notice', '공시'], ['signal', '호재/악재']] as [Filter, string][]).map(([k, label]) => (
                <button key={k} type="button" className={filter === k ? 'on' : ''} onClick={() => setFilter(k)}>
                  {label}
                </button>
              ))}
            </span>
            {feed && (
              <span className="muted small nw-src-counts">
                KIS {feed.sources.kis} · 네이버 {feed.sources.naverNews} · 다음 {feed.sources.daumNews ?? 0} · 공시 {feed.sources.naverNotice}
              </span>
            )}
          </div>
          {feedError && <p className="err nw-err">{feedError}</p>}
          {feed?.errors?.length ? <p className="nw-warn-line">일부 소스 지연: {feed.errors.join(' / ')}</p> : null}
          <div className="nw-split">
            <div className="nw-list">
              {filteredItems.map((it) => {
                const sent = it.analysis?.sentiment || 'neutral';
                const on = it.id === selectedId;
                return (
                  <button key={it.id} type="button" className={`nw-row ${on ? 'on' : ''}`} onClick={() => setSelectedId(it.id)}>
                    <div className="nw-row-top">
                      <span className="mono muted small">{fmtDt(it.date, it.time)}</span>
                      <span className={`nw-sent sm ${sent}`}>{sentimentLabel(sent)}</span>
                      {it.isDisclosure && <span className="nw-kind-tag">공시</span>}
                      <span className="muted small nw-row-src">{it.source}</span>
                    </div>
                    <div className="nw-row-title">{it.title}</div>
                    {it.codes.length > 1 && (
                      <div className="muted small nw-row-codes">관련 {it.codes.filter((c) => c !== win.code).length}종목</div>
                    )}
                  </button>
                );
              })}
              {!loadingFeed && !filteredItems.length && !feedError && <p className="muted center nw-empty">조건에 맞는 뉴스·공시가 없습니다.</p>}
              {loadingFeed && !feed && <p className="muted center nw-empty">뉴스·공시 불러오는 중…</p>}
            </div>

            <div className="nw-detail">
              {!activeItem ? (
                <p className="muted center nw-empty">왼쪽 목록에서 기사나 공시를 선택하세요.</p>
              ) : (
                <>
                  <div className="nw-detail-head">
                    <div className="nw-detail-meta">
                      <span className="mono muted small">{fmtDt(activeItem.date, activeItem.time)}</span>
                      <span className="nw-src-badge">{sourceKindLabel(activeItem.sourceKind)}</span>
                      <span className="muted small">{activeItem.source}</span>
                      {activeItem.url && (
                        <button type="button" className="mini nw-right" onClick={() => void window.hts.openExternal(activeItem.url!)}>
                          원문 열기 ↗
                        </button>
                      )}
                    </div>
                    <h3 className="nw-detail-title">{activeItem.title}</h3>
                  </div>

                  {activeAnalysis && (
                    <AnalysisCard
                      analysis={activeAnalysis}
                      hasGeminiKey={!!status?.hasGeminiKey}
                      analyzing={analyzingAi}
                      onGemini={() => void loadDetail(activeItem, true)}
                    />
                  )}

                  <FlowCard flow={flow} loading={loadingDetail} />

                  {activeItem.codes.length > 0 && (
                    <div className="nw-card">
                      <div className="nw-card-head">
                        <b>관련 종목</b>
                        <span className="muted small">종목 클릭 = 차트 · 뉴스 = 종목 전환</span>
                      </div>
                      <StockChips codes={activeItem.codes} currentCode={win.code} onChart={openChart} onNews={switchNews} />
                    </div>
                  )}

                  <div className="nw-card nw-body-card">
                    <div className="nw-card-head">
                      <b>본문 내용</b>
                      {loadingDetail && <span className="muted small">본문 불러오는 중…</span>}
                    </div>
                    {activeItem.body ? (
                      <div className="nw-body-text">{activeItem.body}</div>
                    ) : activeItem.summary ? (
                      <div className="nw-body-text">{activeItem.summary}</div>
                    ) : (
                      <p className="muted small">
                        {activeItem.sourceKind === 'kis'
                          ? 'KIS 제목 전용 피드(원문 미제공 출처)입니다. 위 호재·악재 요약과 수급 동향을 참고하거나 아래 버튼으로 원문을 검색하세요.'
                          : '원문 본문을 직접 가져오지 못했습니다. 위 "원문 열기 ↗" 또는 아래 버튼으로 확인하세요.'}
                      </p>
                    )}
                    {!activeItem.body && (
                      <button
                        type="button"
                        className="mini"
                        onClick={() => void window.hts.openExternal(`https://search.naver.com/search.naver?where=news&query=${encodeURIComponent(activeItem.title.slice(0, 80))}`)}
                      >
                        네이버 뉴스 검색 ↗
                      </button>
                    )}
                  </div>
                </>
              )}
            </div>
          </div>
        </>
      )}

      {mode === 'alerts' && (
        <>
          <div className="nw-filter-bar">
            <span className="muted small">감지된 호재·악재·공시 알림 {alerts.length}건 (미확인 {status?.unread ?? 0}건)</span>
            <span className="nw-right nw-actions">
              <button type="button" className="mini" disabled={!status?.unread} onClick={() => void window.hts.newsHistoryRead(null).then(setAlerts)}>
                모두 읽음
              </button>
              <button type="button" className="mini" disabled={!alerts.length} onClick={() => window.confirm('뉴스 알림 기록을 모두 지울까요?') && void window.hts.newsHistoryRemove(null).then(setAlerts)}>
                비우기
              </button>
            </span>
          </div>
          <div className="nw-split">
            <div className="nw-list">
              {alerts.map((ev) => (
                <button key={ev.id} type="button" className={`nw-row ${ev.id === selectedAlert?.id ? 'on' : ''} ${!ev.read ? 'unread' : ''}`} onClick={() => pickAlert(ev)}>
                  <div className="nw-row-top">
                    {!ev.read && <i className="nw-unread-dot" />}
                    <span className={`nw-sent sm ${ev.analysis.sentiment}`}>{sentimentLabel(ev.analysis.sentiment)}</span>
                    <b>{ev.name}</b>
                    <span className="mono muted small nw-row-src">{new Date(ev.at).toLocaleTimeString('ko-KR', { hour12: false })}</span>
                  </div>
                  <div className="nw-row-title">{ev.item.title}</div>
                  {ev.flow?.summary && <div className="muted small nw-row-codes">{ev.flow.summary}</div>}
                </button>
              ))}
              {!alerts.length && <p className="muted center nw-empty">아직 감지된 뉴스 알림이 없습니다. "설정" 탭에서 감시를 켜거나 테스트 알림을 보내 보세요.</p>}
            </div>
            <div className="nw-detail">
              {!selectedAlert ? (
                <p className="muted center nw-empty">알림을 선택하면 상세 요약과 수급 동향이 표시됩니다.</p>
              ) : (
                <>
                  <div className="nw-detail-head">
                    <div className="nw-detail-meta">
                      <b>{selectedAlert.name}</b>
                      <span className="mono muted small">{selectedAlert.code}</span>
                      <span className="muted small">{selectedAlert.item.source}</span>
                      <button type="button" className="mini" onClick={() => openChart(selectedAlert.code)}>차트 열기</button>
                      <button type="button" className="mini" onClick={() => switchNews(selectedAlert.code)}>종목뉴스 보기</button>
                      {selectedAlert.item.url && (
                        <button type="button" className="mini nw-right" onClick={() => void window.hts.openExternal(selectedAlert.item.url!)}>
                          원문 ↗
                        </button>
                      )}
                    </div>
                    <h3 className="nw-detail-title">{selectedAlert.item.title}</h3>
                  </div>
                  <AnalysisCard analysis={selectedAlert.analysis} hasGeminiKey={false} />
                  <FlowCard flow={selectedAlert.flow} />
                  <StockChips codes={selectedAlert.item.codes} currentCode={selectedAlert.code} onChart={openChart} onNews={switchNews} />
                  {selectedAlert.item.body && (
                    <div className="nw-card nw-body-card">
                      <div className="nw-card-head"><b>본문</b></div>
                      <div className="nw-body-text">{selectedAlert.item.body}</div>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </>
      )}

      {mode === 'settings' && (
        <div className="nw-settings">
          <div className="nw-card">
            <div className="nw-card-head"><b>실시간 뉴스·공시 감시</b></div>
            <div className="nw-form">
              <label className="check">
                <input type="checkbox" checked={cfg.enabled} onChange={(e) => setCfg({ ...cfg, enabled: e.target.checked })} />
                <span>백그라운드 자동 감시 켜기</span>
              </label>
              <label className="nw-field">
                <span>감시 관심종목 탭</span>
                <select value={cfg.tab} onChange={(e) => setCfg({ ...cfg, tab: e.target.value })}>
                  {watch.map((g) => (
                    <option key={g.id} value={g.name}>{g.name} ({g.codes.length})</option>
                  ))}
                  {!watch.some((g) => g.name === cfg.tab) && <option value={cfg.tab}>{cfg.tab} (현재 탭 없음)</option>}
                </select>
              </label>
              <label className="check">
                <input type="checkbox" checked={cfg.includeHoldings} onChange={(e) => setCfg({ ...cfg, includeHoldings: e.target.checked })} />
                <span>실시간 봇 보유종목 자동 포함</span>
              </label>
              <label className="nw-field">
                <span>조회 주기 (초, 30~600)</span>
                <input type="number" min={30} max={600} value={cfg.pollSec} onChange={(e) => setCfg({ ...cfg, pollSec: Number(e.target.value) })} />
              </label>
              <label className="check">
                <input type="checkbox" checked={cfg.onlyDirectional} onChange={(e) => setCfg({ ...cfg, onlyDirectional: e.target.checked })} />
                <span>호재·악재로 판정된 기사/공시만 알림 (중립 제외)</span>
              </label>
            </div>
          </div>

          <div className="nw-card">
            <div className="nw-card-head"><b>알림 방식</b></div>
            <div className="nw-form">
              <label className="check">
                <input type="checkbox" checked={cfg.popup} onChange={(e) => setCfg({ ...cfg, popup: e.target.checked })} />
                <span>데스크톱 팝업 표시</span>
              </label>
              <label className="nw-field">
                <span>팝업 자동 닫힘 (초, 0 = 유지)</span>
                <input type="number" min={0} max={300} value={cfg.autoCloseSec} onChange={(e) => setCfg({ ...cfg, autoCloseSec: Number(e.target.value) })} />
              </label>
              <label className="check">
                <input type="checkbox" checked={cfg.sound} onChange={(e) => setCfg({ ...cfg, sound: e.target.checked })} />
                <span>알림음 재생</span>
              </label>
              <label className="check">
                <input type="checkbox" checked={cfg.kakao} onChange={(e) => setCfg({ ...cfg, kakao: e.target.checked })} />
                <span>카카오톡 나와의 채팅 전송 (반등감시 카카오톡 로그인 연동)</span>
              </label>
            </div>
          </div>

          <div className="nw-card">
            <div className="nw-card-head">
              <b>선택적 Gemini AI 심층 요약</b>
              <span className="muted small nw-right">
                키 상태: {status?.hasGeminiKey ? `저장됨 (${status.geminiKeyHint || '암호화'})` : '미설정 (규칙 분석만 사용)'}
              </span>
            </div>
            <div className="nw-form">
              <label className="check">
                <input type="checkbox" checked={cfg.useGemini} onChange={(e) => setCfg({ ...cfg, useGemini: e.target.checked })} />
                <span>자동 감시·상세 조회 시 Gemini AI 심층 요약 사용</span>
              </label>
              <label className="nw-field">
                <span>모델</span>
                <select value={cfg.geminiModel} onChange={(e) => setCfg({ ...cfg, geminiModel: e.target.value })}>
                  <option value="gemini-2.5-flash">gemini-2.5-flash (빠름)</option>
                  <option value="gemini-2.5-pro">gemini-2.5-pro (정밀)</option>
                </select>
              </label>
              <div className="nw-field">
                <span>Gemini API 키 (OS 암호화 저장)</span>
                <div className="nw-key-row">
                  <input type="password" placeholder="AIza..." value={geminiInput} onChange={(e) => setGeminiInput(e.target.value)} />
                  <button type="button" disabled={busyCfg || !geminiInput.trim()} onClick={() => void saveGeminiKey(geminiInput)}>
                    키 저장
                  </button>
                  {status?.hasGeminiKey && (
                    <button type="button" disabled={busyCfg} onClick={() => void saveGeminiKey('')}>
                      삭제
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>

          <div className="nw-settings-foot">
            <button type="button" onClick={() => void window.hts.newsTest()}>테스트 알림</button>
            <span className="muted small nw-right">{msg || (dirtyCfg ? '저장하지 않은 변경이 있습니다.' : '')}</span>
            <button type="button" className="primary" disabled={!dirtyCfg || busyCfg} onClick={() => void saveCfg()}>
              저장
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
