/*
 * Update log
 * - [2026-12-24] type=feat - (user) 구성 방식 "4개 방식 공통 (데이터작업 + Edge AI)" (server mode unified): 출처 데이터작업 선별 /
 *   Edge AI 선별 / 순위 채움, 규칙 카드 = 데이터작업 몫, Edge AI 카드 = Edge AI 몫 (unified_sizes, 1~40), unified_warn 경고
 * - [2026-12-21] type=feat - (user 09:30 재평가) 방식별 예비 종목 수 표시 (composition.reserve)
 * - [2026-12-01] type=perf - storing the method target lists = ctlSet { quick } (user 2026-12-01: every save that waits on re-reads)
 * - [2026-11-27] type=feat - 대상 구성 (user 2026-11-27): the target symbols of a trading method composed from the scan - A (the
 *   scanner's picks) + the scan ranking up to the method's size (rule 30, Edge AI 50), VWAP = the union - with the user's
 *   always-include / always-exclude lists (kept from day to day). This card shows the composition the server makes (r016
 *   `targets get`: source, scan rank, score, eligible flag, fail reasons, tick coverage of every symbol), stores the edits
 *   (`targets config`) and applies it (`targets apply`: r004 + the three target lists, confirmed in a native dialog, effective
 *   after an r003 restart). Nothing is composed or judged in the app.
 * - [2026-11-30] type=feat - (user 2026-11-30) composition mode 'split' (server default): Select (g002 picks) / VWAP / Edge AI are
 *   separate selections of the scan job (g060), none in two lists; the method's target = the head of its list (split_sizes, rule
 *   25 / VWAP 15 / Edge AI 50), the watchlist rule -> VWAP -> Edge AI (the 40 tick subscriptions go to rule + VWAP). The card
 *   shows the mode (and switches it), its sizes, the sources, and why the ranking was used when the selection files are missing
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { staysHere, syncCode } from '../showCode';
import { fmtInt } from '../lib';
import { TRADE_STRATEGY_KO, type TradeStrategy } from '../../../shared/strategy';
import { METHOD_TARGET_KEYS, TARGET_SRC_UNIFIED_KO, targetSrcKo, targetsApplied, vrmApplied, type TargetsDoc } from '../../../shared/methodUnits';
import { ColGrip, ColGroup, ColTr, colTable, useColWidths } from './useColWidths';

const SIZE_KEY: Partial<Record<TradeStrategy, 'rule' | 'edge'>> = { rule: 'rule', edge: 'edge' };
const HOW: Record<TradeStrategy, string> = {
  rule: 'A(선별 종목) + 스캔 순위 다음 종목으로 채웁니다',
  edge: 'A(선별 종목) + 규칙 추가분 다음 순위 종목으로 채웁니다',
  vwap: 'A + 규칙 추가 종목 + Edge AI 추가 종목 (합집합)',
};
// [2026-11-30] split: every method its own selection (the scan job, g060), none in two lists
const HOW_SPLIT: Record<TradeStrategy, string> = {
  rule: 'Select (g002 선별 종목) 앞에서부터 - 틱 수집 대상',
  edge: 'EdgeAI 선별 (Edge AI 매매 모델 확률 순) 앞에서부터 - 1분봉 판정이라 틱 불필요',
  vwap: 'VWAP 선별 (분봉 VWAP 위에서 진행한 종목) 앞에서부터 - 틱 수집 대상',
};

// [2026-12-24] (user) unified: the four methods watch the same symbols
const HOW_UNIFIED = '4개 방식 공통: 데이터작업 선별(g002) + Edge AI 선별(g060) - 틱 수집도 같은 종목';
type Mode = 'split' | 'ranking' | 'unified';
const MODE_MSG: Record<Mode, string> = {
  split: '구성 방식: 방식별 분리 (다음 구성부터)',
  ranking: '구성 방식: 선별 + 순위 추가 (다음 구성부터)',
  unified: '구성 방식: 4개 방식 공통 (다음 구성부터)',
};

export function TargetCompose(props: { method: TradeStrategy; enabled: boolean; hostKey: string; onApplied: () => void }) {
  const composeCols = useColWidths('autoboth.cols.composeCols', 10);   // [2026-12-08] (user) move / resize columns
  const { method, enabled } = props;
  const [doc, setDoc] = useState<TargetsDoc | null>(null);
  const [err, setErr] = useState('');
  // [2026-11-29] the row clicked last: the other windows show it (AutoBotHtsH)
  const [picked, setPicked] = useState('');
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);
  const [code, setCode] = useState('');
  const [size, setSize] = useState('');
  const [msg, setMsg] = useState('');

  // [Codex review] a read that finishes after a newer one was started (connection switched meanwhile) is dropped
  const seq = useRef(0);
  // [Codex review] the connection a running action was started on: a step after an await stops when it changed meanwhile
  const hostRef = useRef(props.hostKey);
  hostRef.current = props.hostKey;
  const load = useCallback(async (): Promise<TargetsDoc | null> => {
    const mine = ++seq.current;
    const r = await window.api.targetsGet(undefined, method);
    if (mine !== seq.current) return null;
    if (r.data) {
      setDoc(r.data);
      setErr(r.data.ok ? '' : r.data.error || '');
      return r.data;
    }
    setErr(r.error || '구성을 읽지 못했습니다.');
    return null;
  }, [method]);
  useEffect(() => {
    setDoc(null);
    setErr('');
    if (enabled) void load();
  }, [enabled, props.hostKey, load]);
  useEffect(() => {
    setMsg('');
    setCode('');
    setSize('');
  }, [method]);

  const cfg = doc?.config;
  const comp = doc?.composition;
  const list = comp?.lists[method] || [];
  const noTick = useMemo(() => new Set(comp?.no_tick || []), [comp]);
  const split = comp?.mode === 'split';
  const unified = comp?.mode === 'unified';
  const cfgSplit = (cfg?.mode ?? 'split') === 'split';
  const cfgUnified = cfg?.mode === 'unified';
  const sizeKey = cfgSplit ? method : SIZE_KEY[method];
  // [2026-12-24] unified: the rule card holds the data job's share, the Edge AI card the Edge AI share (one common list)
  // (agy P2) the two shares together never above the 40 tick slots (the server refuses it too)
  const sizeMax = cfgUnified ? Math.max(1, 40 - (cfg?.unified_sizes?.[sizeKey === 'rule' ? 'edge' : 'rule'] ?? 20)) : 100;
  const sizeNow = cfg
    ? cfgSplit
      ? cfg.split_sizes?.[method]
      : sizeKey
        ? cfgUnified
          ? cfg.unified_sizes?.[sizeKey as 'rule' | 'edge']
          : cfg.sizes[sizeKey as 'rule' | 'edge']
        : undefined
    : undefined;
  const applied = targetsApplied(doc, method);
  // [2026-12-21] this method's apply is done: its list (and VRM when VWAP's apply takes it along) equals the stored one
  const follow = cfg?.vrm_follow_vwap !== false;
  // (Codex review 1) ... and every one of those targets is in r004 now: a list stored but a watchlist not written can be applied again
  // (Codex review 2) the server's own check of the plan (lists, r004 order, reserves); an older server without it: the lists + every
  // target watched
  const oneApplied =
    applied === null || !doc || !comp
      ? null
      : doc.method_plan && typeof doc.method_plan.applied === 'boolean'
        ? doc.method_plan.applied
        : applied &&
          (method !== 'vwap' || !follow || vrmApplied(doc) !== false) &&
          [...list, ...(method === 'vwap' && follow ? (comp.lists as Partial<Record<string, string[]>>).vrm || [] : [])].every((c) => doc.watch_now.includes(c));
  const allApplied = doc && comp ? (['rule', 'edge', 'vwap'] as const).every((m) => targetsApplied(doc, m)) && vrmApplied(doc) !== false && comp.watch.map((w) => w.code).join(',') === doc.watch_now.join(',') : null;
  const counts = useMemo(() => {
    if (!comp) return null;
    const rows = list.map((c) => comp.rows[c]).filter(Boolean);
    return {
      a: rows.filter((r) => r.src === 'A').length,
      edgeai: rows.filter((r) => r.src === 'edgeai').length,
      extra: rows.filter((r) => r.src === 'rule' || r.src === 'edge' || r.src === 'vwap').length,
      manual: rows.filter((r) => r.src === 'manual').length,
      eligible: rows.filter((r) => r.eligible).length,
      noTick: list.filter((c) => noTick.has(c)).length,
    };
  }, [comp, list, method, noTick]);

  /** stores a config change; the fresh document, or null when it was not stored */
  const change = async (patch: Record<string, unknown>, done: string): Promise<TargetsDoc | null> => {
    if (!enabled || busy) return null;
    setBusy(true);
    setMsg('');
    const host = hostRef.current;
    try {
      const r = await window.api.targetsConfig(patch);
      if (hostRef.current !== host) return null;
      if (!r.ok) {
        setMsg(`저장하지 못했습니다: ${r.error || r.data?.error || '알 수 없는 오류'}`);
        return null;
      }
      setMsg(done);
      const fresh = await load();
      return hostRef.current === host ? fresh : null;
    } finally {
      setBusy(false);
    }
  };
  // one code at a time, applied by the server on the lists stored now (an edit made elsewhere is not overwritten)
  const exclude = (c: string) => void change({ exclude_add: { [method]: [c] } }, `${c} 제외 (구성 적용 전까지는 저장만 된 상태)`);
  const restore = (c: string) => void change({ exclude_remove: { [method]: [c] } }, `${c} 제외 해제`);
  const include = () => {
    const c = code.trim().toUpperCase();
    if (!cfg || !/^[0-9A-Z]{6}$/.test(c)) return setMsg('종목코드 6자리를 넣으세요.');
    setCode('');
    void change({ include_add: { [method]: [c] } }, `${c} 항상 포함 (구성 적용 전까지는 저장만 된 상태)`);
  };
  const uninclude = (c: string) => void change({ include_remove: { [method]: [c] } }, `${c} 포함 해제`);
  const saveSize = () => {
    const n = Number(size);
    if (!sizeKey || !Number.isInteger(n) || n < 1 || n > sizeMax) return setMsg(`종목 수는 1~${sizeMax} 사이 정수입니다.`);
    setSize('');
    void change(
      cfgSplit ? { split_sizes: { [sizeKey]: n } } : cfgUnified ? { unified_sizes: { [sizeKey]: n } } : { sizes: { [sizeKey]: n } },
      cfgUnified ? `${sizeKey === 'rule' ? '데이터작업 선별' : 'Edge AI 선별'} ${n}종목 (공통 목록, 다음 구성부터)` : `목표 종목 수 ${n}`,
    );
  };
  const setMode = (mode: Mode) => void change({ mode }, MODE_MSG[mode]);
  const setAuto = (on: boolean) => {
    if (
      on &&
      !window.confirm(
        (cfgUnified
          ? '자동 구성을 켭니다.\n\n매일 장 마감 작업이 선별(g002 + Edge AI 선별 g060) 뒤에 감시목록과 4개 방식의 대상을 같은 종목으로 다시 만듭니다: 데이터작업 선별 + Edge AI 선별 (모자라면 스캔 순위로 채움).\n'
          : cfgSplit
          ? '자동 구성을 켭니다.\n\n매일 장 마감 작업이 선별(g002 + 매매 방식별 선별 g060) 뒤에 감시목록과 매매법별 대상을 다시 만듭니다: 규칙 = Select 앞, VWAP = VWAP 선별 앞, Edge AI = EdgeAI 선별 (서로 겹치지 않음).\n'
          : '자동 구성을 켭니다.\n\n매일 장 마감 작업이 선별(g002) 뒤에 이 구성으로 감시목록과 매매법별 대상을 다시 만듭니다 (감시 종목이 A 만이 아니라 순위 추가 종목까지 늘어납니다).\n' +
            '순위로 추가되는 종목은 대부분 선별에서 탈락한 종목입니다.\n') + '아래 구성 목록에서 확인하세요.\n\n켤까요?',
      )
    )
      return;
    if (on) return void change({ auto: true }, '자동 구성 켬 (다음 장 마감 작업부터)');
    void (async () => {
      const host = hostRef.current;
      // [Codex review] only when the switch was really stored, and from the lists stored NOW (not what the card read earlier)
      const fresh = await change({ auto: false }, '자동 구성 끔 (장 마감 작업은 선별 종목만 감시목록에 넣습니다)');
      if (!fresh) return;
      const doc = fresh;
      // the three stored lists stay as they are: tomorrow's picks outside them would not be bought
      const kept = (['rule', 'edge', 'vwap'] as const).filter((m) => (doc.stored[m] || []).length > 0);
      if (!kept.length) return;
      if (
        !window.confirm(
          `저장된 대상 목록이 남아 있습니다 (${kept.map((m) => `${TRADE_STRATEGY_KO[m]} ${doc.stored[m].length}종목`).join(', ')}).\n\n` +
            '그대로 두면 장 마감 작업이 넣는 새 선별 종목 중 이 목록에 없는 종목은 사지 않습니다.\n"전체(지정 없음)"로 되돌릴까요? (r003 재시작 후 적용)',
        )
      )
        return setMsg('자동 구성 끔 - 저장된 대상 목록은 그대로 둡니다 (새 선별 종목이 목록에 없으면 사지 않습니다)');
      if (hostRef.current !== host) return;
      const r = await window.api.ctlSet(Object.fromEntries(kept.map((m) => [METHOD_TARGET_KEYS[m], []])), { quick: true });
      if (hostRef.current !== host) return; // the answer of the connection left meanwhile is not shown on the new one
      setMsg(r.ok ? '자동 구성 끔 - 대상 목록을 전체(지정 없음)로 되돌렸습니다 (r003 재시작 후 적용)' : `대상 목록을 되돌리지 못했습니다: ${r.error || ''}`);
      props.onApplied();
      await load();
    })();
  };
  // [2026-12-21] (user: 방식 패널의 "구성 적용" = 그 방식만) one = this method's list only (the others' stored lists stay, r004 = the
  // union); all = every method (as before)
  const apply = async (scope: 'one' | 'all' = 'one') => {
    if (!enabled || busy || comp?.mode_fallback) return;
    setBusy(true);
    setMsg('');
    try {
      const r = await window.api.targetsApply(undefined, comp?.digest, scope === 'one' ? method : undefined);
      if (r.cancelled) return;
      if (!r.ok) setMsg(`적용하지 못했습니다: ${r.error || '알 수 없는 오류'}`);
      else {
        setMsg(scope === 'one'
          ? `적용했습니다 - ${TRADE_STRATEGY_KO[method]} 대상${r.data?.written?.includes('vrm') ? '(+ VRM)' : ''}과 감시목록을 저장했습니다. 다른 방식 대상은 그대로입니다 (r003 재시작 후 적용)`
          : '적용했습니다 - 감시목록과 모든 방식의 대상을 저장했습니다 (r003 재시작 후 적용)');
        props.onApplied();
      }
      await load();
    } finally {
      setBusy(false);
    }
  };

  if (!enabled) return null;
  return (
    <div className="tcompose">
      <div className="tc-head">
        <b>대상 구성</b>
        <span className="muted small">{unified ? HOW_UNIFIED : (split ? HOW_SPLIT : HOW)[method]}</span>
        {doc?.date && <span className="muted small">· 스캔 {doc.date.slice(0, 4)}-{doc.date.slice(4, 6)}-{doc.date.slice(6, 8)}</span>}
        <button type="button" className="chip link push-right" onClick={() => setOpen((o) => !o)}>
          {open ? '구성 목록 닫기 ▲' : '구성 목록 보기 ▼'}
        </button>
      </div>
      {err && <p className="badge-warn">{err}</p>}
      {doc?.config_state === 'broken' && <p className="badge-warn">구성 설정 파일을 읽을 수 없습니다 (자동 구성은 동작하지 않습니다).</p>}
      {comp?.mode_fallback && (
        <p className="badge-warn" title={comp.mode_fallback}>
          {comp.mode_fallback.includes('older picks')
            ? '방식별 선별 파일이 현재 Select와 일치하지 않습니다. 순위 목록은 참고용입니다. 종목 선별을 다시 실행해야 분리 구성을 적용할 수 있습니다.'
            : 'VWAP 또는 EdgeAI 선별 파일이 없습니다. 순위 목록은 참고용입니다. 종목 선별을 다시 실행해야 분리 구성을 적용할 수 있습니다.'}
        </p>
      )}
      {!!comp?.split_warn?.length && (
        <p className="badge-warn" title={comp.split_warn.join(', ')}>
          선별 결과가 빈 방식이 있습니다 ({comp.split_warn.map((w) => w.replace(/^edge/, 'Edge AI').replace(/^vwap/, 'VWAP')).join(', ')}) - 빈
          목록은 적용되지 않습니다. 해당 탭에 종목을 직접 추가하거나 그 매매 방식을 끄세요.
        </p>
      )}
      {!!comp?.unified_warn?.length && (
        <p className="badge-warn" title={comp.unified_warn.join('\n')}>
          {comp.unified_warn.join(' · ')}
        </p>
      )}
      {(() => {
        // (agy P2) VWAP / VRM codes the 40 tick slots left out (always-includes past the common list): said, not silent
        const cut = [...new Set([...(comp?.tick_cut?.vwap || []), ...(comp?.tick_cut?.vrm || [])])];
        return cut.length ? (
          <p className="badge-warn" title={cut.join(', ')}>
            VWAP / VRM 항상 포함 {cut.length}종목이 틱 수집 {comp?.tick_cap ?? 40}칸 밖이라 VWAP / VRM 대상에서 빠졌습니다 (60틱봉 없음): {cut.join(', ')}
          </p>
        ) : null;
      })()}
      {!!comp?.tick_short?.length && (
        <p className="badge-warn">
          규칙 / VWAP 대상 {comp.tick_short.length}종목이 틱 수집 {comp.tick_cap}종목 밖이라 틱이 없어 사지 못합니다 (항상 포함이 많음):{' '}
          {comp.tick_short.join(', ')}
        </p>
      )}
      {comp && counts && cfg && (
        <>
          <div className="tc-line">
            <span>
              {unified ? (
                <>
                  <b>{list.length}종목</b> = 데이터작업 선별 {counts.a} + Edge AI 선별 {counts.edgeai}
                  {counts.extra ? ` + 순위 채움 ${counts.extra}` : ''}
                </>
              ) : split ? (
                <>
                  <b>{list.length}종목</b> = {method === 'rule' ? 'Select' : method === 'vwap' ? 'VWAP 선별' : 'EdgeAI 선별'} {counts.a + counts.extra}
                  {comp.tabs ? ` (선별 ${(method === 'rule' ? comp.tabs.select : method === 'vwap' ? comp.tabs.vwap : comp.tabs.edge).length}종목 중)` : ''}
                </>
              ) : (
                <>
                  <b>{list.length}종목</b> = A {counts.a} + 순위 추가 {counts.extra}
                </>
              )}
              {counts.manual ? ` + 수동 포함 ${counts.manual}` : ''}
              {comp.excluded[method].length ? ` (제외 ${comp.excluded[method].length})` : ''}
            </span>
            {(comp.reserve?.[method]?.length ?? 0) > 0 && (
              <span className="muted small" title={`감시목록 뒤쪽에 넣는 예비 종목 (매수 대상 아님) - 09:30 재평가 때 약한 대상과 바뀔 수 있음: ${comp.reserve![method]!.join(', ')}`}>
                예비 {comp.reserve![method]!.length}
              </span>
            )}
            {!split && !unified && (
              <span className={counts.eligible < list.length ? 'badge-warn' : 'muted small'} title="스캔에서 선별 적격(eligible)으로 판정된 종목 수. 순위로 추가된 종목은 대부분 선별에서 탈락한 종목입니다">
                선별 적격 {counts.eligible} / {list.length}
              </span>
            )}
            {counts.noTick > 0 && (
              <span className="badge-warn" title={`틱 수집기는 감시목록 앞에서부터 ${comp.tick_cap}종목만 구독합니다 (적용 후 수집기 재시작 기준, 실제 구독은 수집기 탭에서 확인). 그 밖의 종목은 틱 신호가 없어 규칙 매매와 VWAP 매매가 사지 못합니다 (Edge AI 만 가능)`}>
                틱 수집 밖 {counts.noTick}
              </span>
            )}
            {(comp.short[method] ?? 0) > 0 && (split || sizeKey) && <span className="badge-warn">{split ? '선별 종목 부족' : '순위 종목 부족'} {comp.short[method]}</span>}
            {split && method === 'vwap' && (comp.vwap_fill ?? 0) > 0 && (
              <span className="muted small" title="규칙 목록이 목표 수보다 짧아(Select 부족) 남은 틱 수집 칸만큼 VWAP 대상을 더했습니다 (규칙 + VWAP 이 틱 40칸 안)">
                틱 빈칸 +{comp.vwap_fill}
              </span>
            )}
            {comp.dropped.length > 0 && (
              <span className="badge-warn" title={`감시목록 상한(100종목)을 넘어 구성에서 빠진 종목: ${comp.dropped.join(', ')}`}>
                상한 초과로 빠짐 {comp.dropped.length}
              </span>
            )}
            <span className={oneApplied ? 'muted small' : 'badge-warn'}>{oneApplied ? '저장된 대상과 같음' : '저장된 대상과 다름 (적용 전)'}</span>
          </div>
          <div className="tc-line muted small">
            감시목록 전체 {comp.watch.length}종목
            {doc.active_size ? ` · r003 동시 감시 ${Math.min(doc.active_size, comp.watch.length)}종목${comp.watch.length > doc.active_size ? ` (나머지 ${comp.watch.length - doc.active_size}종목은 대기)` : ''}` : ''}
            {' · '}감시 종목이 늘면 한 바퀴 도는 시간이 길어집니다 (종목당 약 0.6초)
          </div>
          <div className="tc-line">
            <label className="check" title="켜면 매일 장 마감 작업이 이 구성으로 감시목록(r004)과 세 방식의 대상을 다시 만듭니다. 끄면 선별 종목만 감시목록에 넣습니다(지금까지와 같음)">
              <input type="checkbox" checked={cfg.auto} disabled={busy} onChange={(e) => setAuto(e.target.checked)} /> 매일 자동 구성
            </label>
            <label className="check" title="방식별 분리 = Select / VWAP / EdgeAI 를 서로 겹치지 않는 종목으로 운용 (장 마감 작업의 매매 방식별 선별 g060). 선별 + 순위 추가 = 이전 방식 (A + 스캔 순위, VWAP = 합집합)">
              구성 방식
              <select value={cfg.mode ?? 'split'} disabled={busy} onChange={(e) => setMode(e.target.value as Mode)}>
                <option value="unified">4개 방식 공통 (데이터작업 + Edge AI)</option>
                <option value="split">방식별 분리</option>
                <option value="ranking">선별 + 순위 추가</option>
              </select>
            </label>
            {sizeKey && sizeNow !== undefined && (
              <span className="tc-size">
                {cfgUnified ? (sizeKey === 'rule' ? '데이터작업 선별 ' : 'Edge AI 선별 ') : '목표 '}
                {sizeNow}종목
                <input type="number" min={1} max={sizeMax} placeholder="변경" value={size} disabled={busy} onChange={(e) => setSize(e.target.value)} />
                <button type="button" disabled={busy || !size} onClick={saveSize}>
                  저장
                </button>
              </span>
            )}
            <span className="tc-size">
              <input type="text" maxLength={6} placeholder="종목코드" value={code} disabled={busy} onChange={(e) => setCode(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && include()} />
              <button type="button" disabled={busy || !code.trim()} onClick={include} title={`${TRADE_STRATEGY_KO[method]}에 항상 포함 (매일 유지)`}>
                항상 포함
              </button>
            </span>
            <button
              type="button"
              className="primary"
              disabled={busy || oneApplied === true || !!comp.mode_fallback}
              onClick={() => void apply('one')}
              title={`${TRADE_STRATEGY_KO[method]} 대상${method === 'vwap' && follow ? '(+ 따라가는 VRM 대상)' : ''}만 이 구성으로 저장하고, 감시목록(r004)을 네 방식 대상의 합으로 맞춥니다. 다른 방식의 저장 대상은 그대로 (확인 창, r003 재시작 후 적용)`}
            >
              {oneApplied ? `${TRADE_STRATEGY_KO[method]} 구성 적용됨` : `구성 적용 (${TRADE_STRATEGY_KO[method]}만)`}
            </button>
            <button type="button" className="chip link" disabled={busy || allApplied === true || !!comp.mode_fallback} onClick={() => void apply('all')} title="감시목록(r004)과 모든 방식의 대상 종목을 이 구성으로 한 번에 저장합니다 (예전 구성 적용, 확인 창, r003 재시작 후 적용)">
              {allApplied ? '전체 적용됨' : '전체 적용'}
            </button>
          </div>
          {(cfg.include[method].length > 0 || cfg.exclude[method].length > 0) && (
            <div className="tc-line">
              {cfg.include[method].length > 0 && (
                <span>
                  항상 포함:{' '}
                  {cfg.include[method].map((c) => (
                    <button key={c} type="button" className="chip" disabled={busy} title="누르면 포함을 해제합니다" onClick={() => uninclude(c)}>
                      {c} {comp.rows[c]?.name && comp.rows[c].name !== c ? comp.rows[c].name : ''} ×
                    </button>
                  ))}
                </span>
              )}
              {cfg.exclude[method].length > 0 && (
                <span>
                  항상 제외:{' '}
                  {cfg.exclude[method].map((c) => (
                    <button key={c} type="button" className="chip" disabled={busy} title="누르면 제외를 해제합니다" onClick={() => restore(c)}>
                      {c} ×
                    </button>
                  ))}
                </span>
              )}
            </div>
          )}
          {msg && <p className="muted small">{msg}</p>}
          {open && (
            <div className="table-wrap tc-table">
              <table {...colTable(composeCols, 'grid compact')}>
                <ColGroup cols={composeCols} />
                <thead>
                  <ColTr cols={composeCols} head>
                    <th className="num">#<ColGrip cols={composeCols} i={0} /></th>
                    <th>코드<ColGrip cols={composeCols} i={1} /></th>
                    <th>종목명<ColGrip cols={composeCols} i={2} /></th>
                    <th>출처<ColGrip cols={composeCols} i={3} /></th>
                    <th className="num" title={split ? '그 선별 목록 안의 순위' : unified ? '선별 종목은 그 선별 안의 순위, 순위 채움은 스캔 전체 순위' : '스캔 전체 순위 (점수순)'}>{split ? '선별 순위' : unified ? '순위' : '스캔 순위'}<ColGrip cols={composeCols} i={4} /></th>
                    <th className="num">점수<ColGrip cols={composeCols} i={5} /></th>
                    <th title="스캔의 선별 적격 판정">적격<ColGrip cols={composeCols} i={6} /></th>
                    <th title="스캔이 적은 탈락 사유">탈락 사유<ColGrip cols={composeCols} i={7} /></th>
                    <th title={`틱 수집기 구독 예정 여부: 감시목록 앞 ${comp.tick_cap}종목 (실제 구독은 수집기 탭)`}>틱 (예정)<ColGrip cols={composeCols} i={8} /></th>
                    <th><ColGrip cols={composeCols} i={9} /></th>
                  </ColTr>
                </thead>
                <tbody>
                  {list.map((c, i) => {
                    const r = comp.rows[c];
                    if (!r) return null;
                    return (
                      <ColTr cols={composeCols} key={c} className={staysHere() ? (picked === c ? 'sel' : '') : 'nohover'} onClick={(e) => (e.target as HTMLElement).closest('button, input, select') || (setPicked(c), syncCode(c))} title={staysHere() ? '누르면 다른 창(차트 · 현재가 등)에 이 종목 표시' : undefined}>
                        <td className="num">{i + 1}</td>
                        <td className="mono">{c}</td>
                        <td>{r.name}</td>
                        <td>
                          <span className={`tag ${r.src === 'A' ? 'apply-on' : r.src === 'manual' ? 'apply-record' : ''}`}>{unified ? TARGET_SRC_UNIFIED_KO[r.src] : targetSrcKo(r.src, split)}</span>
                        </td>
                        <td className="num">{r.rank ?? '-'}</td>
                        <td className="num">{r.score === null ? '-' : fmtInt(r.score)}</td>
                        <td className={r.eligible ? 'res-pass' : 'muted'}>{r.eligible === null ? '-' : r.eligible ? 'Y' : 'N'}</td>
                        <td className="reason" title={r.fail}>
                          {r.fail || '-'}
                        </td>
                        <td className={noTick.has(c) ? 'res-fail' : 'muted'}>{noTick.has(c) ? '밖' : '안'}</td>
                        <td>
                          <button type="button" className="chip" disabled={busy} title={`${TRADE_STRATEGY_KO[method]} 대상에서 항상 제외 (매일 유지)`} onClick={() => exclude(c)}>
                            제외
                          </button>
                        </td>
                      </ColTr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
      {!doc && !err && <p className="muted small">구성을 읽는 중…</p>}
    </div>
  );
}
