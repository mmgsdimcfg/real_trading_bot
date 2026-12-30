/*
 * Update log
 * - [2026-11-17] type=feat - Detail panel 700px by default (was 360px) and resizable with a drag handle on its left edge (double click =
 *   default; the width is remembered in localStorage). The diagram always opens at zoom 1 so the wider panel does not shrink it
 * - [2026-11-04] type=feat - Pipeline diagram (main view). Buy conditions in evaluation order (Condition.order) laid out top-down
 *   with dagre, stage bands behind them, _008 expanded into its sub-steps. No symbol selected: funnel - node width and bar follow
 *   today's block count, badges show blocked/passed polls. Symbol selected: passed nodes green, the stopping node red (or amber for
 *   a wait), unreached nodes gray, STEPS diagnostics as dashed outlines. Sell tab maps SELL TRIGGER / SELL HOLD the same way
 * - [2026-11-05] type=feat - Remote control (guide 2.2): the side panel's 설정값 table is an editor (ValuesEditor, values_meta from
 *   `r016 conditions`) with 저장/취소 - only the changed keys go to the server in one `set`. Each node header mirrors its first
 *   ENABLE_* constant as an ON/OFF toggle (edits the panel draft of that node, not saved until 저장), a yellow "미적용" dot when a
 *   saved override is not yet in the running bot, and a ◆ mark while an override is active. Unsaved edits pin the focused node;
 *   switching nodes asks before discarding them
 * - [2026-11-08] type=fix - Trigger / STEPS / silent / info-only keys follow the server's numbering (mapping keyRemapOf)
 * - [2026-11-16] type=feat - Side panel "막힌 항목": the selected symbol's last block of the node split into its failed checks (shared/
 *   blockCheck) - what failed, the measured value against the limit, and the r001 keys of that limit. Those rows of the settings
 *   table turn red (the threshold) / amber (related keys) with the comparison under the key and move to the top; a key chip scrolls
 *   to its row. Keys that are not in this node's list show their current value in the block list
 * - [2026-11-27] type=feat - The node-header toggle is the WHOLE-condition switch (적용 / 미적용, server BUY_CONDITION_OFF through
 *   useCondApply - confirm, saved at once, applied after an r003 restart), like the rule settings list: 필수 for a condition that
 *   cannot be switched off, 기록만, 재시작 대기, and the ENABLE_* option switches as a read-only "옵션 n/m" tag (edited in the side
 *   panel). Live day only - a past day ran with settings that are not known here
 * - [2026-12-07] type=feat - (user) 오늘 요약 line above the diagram: buy - watched / evaluated symbols, symbols past every
 *   condition, blocked polls (wait, pre-open), the most blocked condition, rule buy fills; sell - held, triggers / holds, the most
 *   triggered condition, rule sell fills and their realized P&L
 */

import { createContext, memo, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { NxtMark } from '../components/NxtTag';
import { Background, Controls, Handle, Position, ReactFlow, type Edge, type Node, type NodeProps } from '@xyflow/react';
import dagre from '@dagrejs/dagre';
import { useStore } from '../store';
import { accountRow } from '../../../shared/accountHold';
import { SymbolPicker } from '../components/SymbolPicker';
import { condIndex, editItemsFor, fmtInt, fmtKrw, isEnableItem, pnlClass, PSEUDO_LABEL, sortedConds, STAGE_LABEL } from '../lib';
import { netTrades, realizedByCode } from '../../../shared/fees';
import { EditorActions, focusValueRow, useValueEditing, ValuesEditor } from '../components/ValuesEditor';
import { COND_APPLY_KO, condApplyInfo, savedValue, type CondApply } from '../../../shared/control';
import { useCondApply } from '../components/useCondApply';
import { INFO_ONLY_BUY, SILENT_BUY, STEP_TO_COND, TRIGGER_COND, TRIGGER_SUBS, TRIGGER_SUB_LABEL, condKeyOf, keyRemapOf, remapKey } from '../../../shared/mapping';
import type { Condition, EvalEvent, Side, Snapshot, SymbolSummary } from '../../../shared/types';
import { fmtKstTime } from '../../../shared/time';
import { strategyOfTrade } from '../../../shared/strategy';
import { blockedKeyNotes, explainBlock, type BlockItem } from '../../../shared/blockCheck';

type NState = 'pass' | 'fail' | 'hold' | 'idle' | 'none';

interface CondData extends Record<string, unknown> {
  key: string;
  /** the entry trigger node (has the sub-step handle on the right) */
  trigger?: boolean;
  title: string;
  state: NState;
  badge?: string;
  bar?: number;
  dashed?: boolean;
  note?: string;
  diag?: 'P' | 'F';
  top?: boolean;
  focus?: boolean;
  width: number;
  sub?: boolean;
  /** ENABLE_* option switches inside the condition: on / total (read-only tag; edited in the side panel) */
  optOn?: number;
  optTotal?: number;
  optDirty?: boolean;
  optTip?: string;
  /** [2026-11-27] whole-condition state from the server (stored settings); undefined = not shown (sell side, past day, old server) */
  applyStored?: CondApply;
  /** the header toggle may switch the whole condition (server says switchable, live answer) */
  applySwitch?: boolean;
  /** switched off as a whole (BUY_CONDITION_OFF) - what the toggle flips */
  applyOffByList?: boolean;
  applyLocked?: boolean;
  applyRestart?: boolean;
  applyTip?: string;
  /** an override is saved but the running bot has not picked it up */
  pendingMark?: boolean;
  /** an override is active for one of the values */
  ovr?: boolean;
  /** [2026-11-27] the rule trade does not apply this condition ('off') / only records it ('record') - server state */
  notApplied?: 'off' | 'record';
  notAppliedWhy?: string;
}

/** node-header toggle -> PipelineView (keeps the memoized node free of callbacks in data) */
const ToggleCtx = createContext<{ toggle: (node: string) => void; disabled: boolean }>({ toggle: () => undefined, disabled: true });

interface NodeExt {
  notApplied?: 'off' | 'record';
  notAppliedWhy?: string;
  optOn?: number;
  optTotal?: number;
  optDirty?: boolean;
  optTip?: string;
  applyStored?: CondApply;
  applySwitch?: boolean;
  applyOffByList?: boolean;
  applyLocked?: boolean;
  applyRestart?: boolean;
  applyTip?: string;
  pendingMark?: boolean;
  ovr?: boolean;
}

interface BandData extends Record<string, unknown> {
  label: string;
  stage: string;
  width: number;
  height: number;
}

const ICON: Record<NState, string> = { pass: '✓', fail: '✕', hold: '…', idle: '·', none: '' };

const CondNode = memo(function CondNode({ id, data }: NodeProps<Node<CondData>>) {
  const tg = useContext(ToggleCtx);
  return (
    <div
      className={`cnode st-${data.state} ${data.dashed ? 'dashed' : ''} ${data.diag ? 'diag-' + data.diag : ''} ${data.focus ? 'focus' : ''} ${data.sub ? 'sub' : ''} ${data.notApplied === 'off' ? 'not-applied' : ''}`}
      style={{ width: data.width }}
    >
      {!data.sub && <Handle type="target" position={Position.Top} />}
      {data.sub && <Handle type="target" position={Position.Left} />}
      <div className="cnode-head">
        <span className="cnode-key">{data.key.startsWith('_') && !data.sub ? data.key : ''}</span>
        <span className="cnode-title">{data.title}</span>
        {data.pendingMark && <i className="pend-dot node" title="저장한 설정값이 실행 중인 봇에 아직 반영되지 않음 (재시작 필요)" />}
        {data.ovr && !data.pendingMark && (
          <i className="ovr-mark" title="오버라이드된 설정값 적용 중">
            ◆
          </i>
        )}
        {data.applyRestart && <i className="pend-dot" title={data.applyTip}>재시작 대기</i>}
        {/* the running bot differs from the stored state shown by the toggle, or no stored state is known */}
        {data.notApplied && data.notApplied !== data.applyStored && (
          <span className={`napply ${data.notApplied}`} title={data.notAppliedWhy}>
            {data.notApplied === 'off' ? '미적용' : '기록만'}
          </span>
        )}
        {data.state !== 'none' && <span className="cnode-icon">{ICON[data.state]}</span>}
        {(data.optTotal || 0) > 0 && (
          <span className={`nopt ${data.optOn === data.optTotal ? 'on' : 'off'} ${data.optDirty ? 'dirty' : ''}`} title={data.optTip}>
            옵션 {data.optOn}/{data.optTotal}
          </span>
        )}
        {data.applyStored &&
          (data.applySwitch ? (
            <button
              className={`ntoggle nodrag apply-${data.applyStored}`}
              disabled={tg.disabled}
              title={data.applyTip}
              onClick={(e) => {
                e.stopPropagation();
                tg.toggle(id);
              }}
            >
              {COND_APPLY_KO[data.applyStored]}
            </button>
          ) : (
            <span className={`napply ${data.applyLocked && data.applyStored === 'on' ? 'lock' : data.applyStored}`} title={data.applyTip}>
              {data.applyLocked && data.applyStored === 'on' ? '필수' : COND_APPLY_KO[data.applyStored]}
            </span>
          ))}
      </div>
      {(data.badge || data.note) && (
        <div className="cnode-badge">
          {data.top && <b className="top">최다</b>}
          {data.badge}
          {data.note && <span className="note">{data.note}</span>}
        </div>
      )}
      {data.bar !== undefined && data.bar > 0 && (
        <div className="cnode-bar">
          <i style={{ width: `${Math.max(2, data.bar * 100)}%` }} />
        </div>
      )}
      {!data.sub && <Handle type="source" position={Position.Bottom} />}
      {data.trigger && <Handle type="source" id="r" position={Position.Right} />}
    </div>
  );
});

const BandNode = memo(function BandNode({ data }: NodeProps<Node<BandData>>) {
  return (
    <div className={`band band-${data.stage}`} style={{ width: data.width, height: data.height }}>
      <span>{data.label}</span>
    </div>
  );
});

const nodeTypes = { cond: CondNode, band: BandNode };

const NODE_H = 58;
const SUB_H = 40;
const BASE_W = 250;
const EXTRA_W = 190;

interface ChainItem {
  key: string;
  stage: string;
  cond?: Condition;
}

function chainFor(conds: Condition[], side: Side): ChainItem[] {
  const items: ChainItem[] = conds.map((c) => ({ key: condKeyOf(c.no), stage: c.stage, cond: c }));
  if (side === 'buy') return [{ key: 'PREP', stage: 'PREP' }, ...items, { key: 'ORDER', stage: 'ORDER' }];
  return [...items, { key: 'SESSION_CLOSE', stage: 'ORDER' }, { key: 'ORDER', stage: 'ORDER' }];
}

/** state of each chain node for a selected symbol */
function buyStates(sym: SymbolSummary, keys: string[]): Map<string, NState> {
  const m = new Map<string, NState>();
  const ev = sym.lastEval;
  keys.forEach((k) => m.set(k, 'idle'));
  if (!ev) return m;
  const stopAt = ev.condKey === 'ORDER' ? keys.length - 1 : keys.indexOf(ev.condKey);
  keys.forEach((k, i) => {
    if (stopAt < 0) return;
    if (i < stopAt) m.set(k, 'pass');
    else if (i === stopAt) m.set(k, ev.condKey === 'ORDER' ? 'pass' : ev.result === 'hold' ? 'hold' : 'fail');
  });
  return m;
}

function sellStates(sym: SymbolSummary, keys: string[]): Map<string, NState> {
  const m = new Map<string, NState>();
  keys.forEach((k) => m.set(k, 'idle'));
  const ev = sym.lastSell;
  if (ev) m.set(ev.condKey, ev.result === 'hold' ? 'hold' : 'fail');
  if (sym.lastOrder && sym.lastOrder.side === 'sell') m.set('ORDER', sym.lastOrder.result === 'pass' ? 'pass' : 'hold');
  return m;
}

function build(snap: Snapshot | null, conds: Condition[], side: Side, sym: SymbolSummary | undefined, focus: string | null, ext: Map<string, NodeExt>) {
  const chain = chainFor(conds, side);
  const keys = chain.map((c) => c.key);
  const g = new dagre.graphlib.Graph();
  g.setGraph({ rankdir: 'TB', nodesep: 20, ranksep: 22, marginx: 20, marginy: 20 });
  g.setDefaultEdgeLabel(() => ({}));

  const buyStats = snap?.buyStats || {};
  const sellStats = snap?.sellStats || {};
  const countOf = (k: string) => (side === 'buy' ? buyStats[k]?.block || 0 : (sellStats[k]?.trigger || 0) + (sellStats[k]?.hold || 0));
  const max = Math.max(1, ...keys.map(countOf));
  const topKey = keys.reduce((a, k) => (countOf(k) > countOf(a) ? k : a), keys[0]);
  const states = sym ? (side === 'buy' ? buyStates(sym, keys) : sellStates(sym, keys)) : null;

  // app keys of the trigger / STEPS / silent / info-only conditions in the server's numbering (mapping keyRemap)
  const rm = keyRemapOf(conds, side);
  const trig = remapKey(rm, TRIGGER_COND);
  const infoOnly = new Set([...INFO_ONLY_BUY].map((k) => remapKey(rm, k)));
  const silent = new Set([...SILENT_BUY].map((k) => remapKey(rm, k)));
  const data = new Map<string, CondData>();
  for (const it of chain) {
    const k = it.key;
    const title = it.cond?.title || PSEUDO_LABEL[k] || k;
    const d: CondData = { key: k, title, state: 'none', width: BASE_W, focus: focus === k, trigger: side === 'buy' && k === trig, ...ext.get(k) };
    if (!sym) {
      const c = countOf(k);
      d.bar = c / max;
      d.width = BASE_W + EXTRA_W * d.bar;
      d.top = c > 0 && k === topKey;
      if (side === 'buy') {
        const st = buyStats[k];
        if (k === 'ORDER') d.badge = `전체 통과 ${fmtInt(snap?.symbols.reduce((a, s) => a + (s.furthestOrderToday >= conds.length ? 1 : 0), 0))}종목`;
        else d.badge = `막힘 ${fmtInt(st?.block || 0)} · 통과 ${fmtInt(st?.pass || 0)}${st?.hold ? ` · 대기 ${fmtInt(st.hold)}` : ''}${st?.preOpenBlock ? ` · 개장 전 ${fmtInt(st.preOpenBlock)}` : ''}`;
      } else {
        const st = sellStats[k];
        d.badge = k === 'ORDER' ? `매도 ${snap?.trades.filter((t) => t.side === 'SELL').length || 0}건` : `발동 ${st?.trigger || 0} · 보류 ${st?.hold || 0}`;
      }
    } else {
      d.state = states!.get(k) || 'idle';
      if (side === 'buy') {
        const n = sym.blockCounts[k];
        if (n) d.badge = `오늘 막힘 ${fmtInt(n)}`;
        if (sym.lastEval?.condKey === k || (k === 'ORDER' && sym.lastEval?.condKey === 'ORDER')) d.note = sym.lastEval.reason;
        if (k === 'ORDER' && sym.lastOrder && sym.lastOrder.side === 'buy') d.note = `${sym.lastOrder.tag} ${fmtKstTime(sym.lastOrder.ts)}`;
        const idx = keys.indexOf(k);
        if (sym.furthestOrderToday >= 0 && idx - 1 === sym.furthestOrderToday && k !== 'ORDER') d.note = (d.note ? d.note + ' · ' : '') + '오늘 여기까지 도달';
      } else {
        const n = sym.sellCounts[k];
        if (n) d.badge = `발동/보류 ${n}`;
        if (sym.lastSell?.condKey === k) d.note = sym.lastSell.reason;
      }
    }
    if (side === 'buy' && infoOnly.has(k)) {
      d.dashed = true;
      d.note = d.note || '반려 없음 (점수 정보)';
    }
    if (side === 'buy' && silent.has(k)) {
      d.dashed = true;
      d.note = d.note || '로그 없음 (silent)';
    }
    data.set(k, d);
    g.setNode(k, { width: d.width, height: NODE_H });
  }
  // STEPS diagnostics of the last rejected poll
  if (sym && side === 'buy' && sym.lastEval?.steps) {
    for (const [step, v] of Object.entries(sym.lastEval.steps)) {
      const k = STEP_TO_COND[step] && remapKey(rm, STEP_TO_COND[step]);
      const d = k && data.get(k);
      if (d && v !== '-' && d.state === 'idle') d.diag = v;
    }
  }
  for (let i = 1; i < keys.length; i++) g.setEdge(keys[i - 1], keys[i]);
  dagre.layout(g);

  const nodes: Node[] = [];
  const edges: Edge[] = [];
  const pos = new Map<string, { x: number; y: number }>();
  for (const k of keys) {
    const n = g.node(k);
    pos.set(k, { x: n.x, y: n.y });
    const d = data.get(k)!;
    nodes.push({ id: k, type: 'cond', position: { x: n.x - d.width / 2, y: n.y - NODE_H / 2 }, data: d, zIndex: 2 });
  }
  for (let i = 1; i < keys.length; i++) {
    const a = data.get(keys[i - 1])!;
    const b = data.get(keys[i])!;
    const on = a.state === 'pass' && (b.state === 'pass' || b.state === 'fail' || b.state === 'hold');
    edges.push({ id: `e${i}`, source: keys[i - 1], target: keys[i], className: on ? 'edge-on' : 'edge-off' });
  }

  const colRight = BASE_W / 2 + EXTRA_W / 2 + 60;
  // trigger (TRIGGER_COND in server numbering) sub-steps to the right of the trigger node
  if (side === 'buy' && pos.has(trig)) {
    const p = pos.get(trig)!;
    const subs = TRIGGER_SUBS.filter((s) => s !== 'legacy' || (buyStats[`${trig}/legacy`]?.block || 0) > 0);
    const subMax = Math.max(1, ...subs.map((s) => buyStats[`${trig}/${s}`]?.block || 0));
    subs.forEach((s, i) => {
      const id = `${trig}/${s}`;
      const st = buyStats[id];
      let state: NState = 'none';
      if (sym) {
        const ev = sym.lastEval;
        state = ev?.condKey === trig ? (ev.sub === s ? 'fail' : 'idle') : data.get(trig)!.state === 'pass' ? 'pass' : 'idle';
      }
      const d: CondData = {
        key: id,
        title: TRIGGER_SUB_LABEL[s],
        state,
        sub: true,
        width: 210,
        badge: sym ? undefined : `막힘 ${fmtInt(st?.block || 0)}${st?.preOpenBlock ? ` · 개장 전 ${fmtInt(st.preOpenBlock)}` : ''}`,
        bar: sym ? undefined : (st?.block || 0) / subMax,
        focus: focus === id,
      };
      const y = p.y - ((subs.length - 1) * (SUB_H + 8)) / 2 + i * (SUB_H + 8) - SUB_H / 2;
      nodes.push({ id, type: 'cond', position: { x: p.x + colRight, y }, data: d, zIndex: 2 });
      edges.push({ id: `es${i}`, source: trig, sourceHandle: 'r', target: id, className: 'edge-sub' });
    });
  }

  // stage bands
  const width = colRight + 210 + BASE_W / 2 + EXTRA_W / 2 + 140;
  const left = Math.min(...[...pos.values()].map((p) => p.x)) - BASE_W / 2 - EXTRA_W / 2 - 120;
  let i = 0;
  while (i < chain.length) {
    const stage = chain[i].stage;
    let j = i;
    while (j + 1 < chain.length && chain[j + 1].stage === stage) j++;
    const y0 = pos.get(chain[i].key)!.y - NODE_H / 2 - 9;
    const y1 = pos.get(chain[j].key)!.y + NODE_H / 2 + 9;
    nodes.push({
      id: `band-${i}`,
      type: 'band',
      position: { x: left, y: y0 },
      data: { label: STAGE_LABEL[stage] || stage, stage, width, height: y1 - y0 },
      selectable: false,
      draggable: false,
      zIndex: 0,
    });
    i = j + 1;
  }
  return { nodes, edges };
}

function lastEventAt(events: EvalEvent[] | undefined, key: string, side: Side): EvalEvent | undefined {
  if (!events) return undefined;
  const [k, sub] = key.split('/');
  for (let i = events.length - 1; i >= 0; i--) {
    const e = events[i];
    if (e.side === side && e.condKey === k && (!sub || e.sub === sub)) return e;
  }
  return undefined;
}

/** [2026-11-17] detail panel width: wider by default (the diagram keeps zoom 1), draggable, remembered per viewer */
const DETAIL_W_KEY = 'autoboth.pipeline.detailW';
const DETAIL_W_DEFAULT = 700;
const DETAIL_W_MIN = 300;
const FLOW_MIN_W = 320;

function readDetailW(): number {
  try {
    const v = Number(localStorage.getItem(DETAIL_W_KEY));
    return Number.isFinite(v) && v >= DETAIL_W_MIN ? v : DETAIL_W_DEFAULT;
  } catch {
    return DETAIL_W_DEFAULT;
  }
}

export function PipelineView() {
  const snap = useStore((s) => s.snapshot);
  // [2026-11-30] "제세금 포함": the symbol line's realized figure net of the estimated costs when on
  const net = useStore((s) => s.feesIncluded);
  const realBy = useMemo(() => (net ? realizedByCode(netTrades(snap?.trades || [], true)) : null), [snap, net]);
  const conditions = useStore((s) => s.conditions);
  const isLive = useStore((s) => s.status.live);
  const side = useStore((s) => s.side);
  const setSide = useStore((s) => s.setSide);
  const selected = useStore((s) => s.selected);
  const timeline = useStore((s) => s.timeline);
  const connected = useStore((s) => s.status.conn === 'connected');
  const overrideErrors = conditions?.override_errors || [];
  const [focus, setFocus] = useState<string | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const [detailW, setDetailW] = useState(readDetailW);
  const [dragging, setDragging] = useState(false);
  /** never wider than the body allows (window made smaller): the diagram keeps FLOW_MIN_W */
  const clampW = useCallback((w: number) => {
    const total = bodyRef.current?.clientWidth || window.innerWidth;
    return Math.round(Math.max(DETAIL_W_MIN, Math.min(w, total - FLOW_MIN_W)));
  }, []);
  const startDrag = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const handle = e.currentTarget;
    handle.setPointerCapture(e.pointerId);
    setDragging(true);
    const move = (ev: PointerEvent) => {
      const right = bodyRef.current?.getBoundingClientRect().right ?? window.innerWidth;
      setDetailW(clampW(right - ev.clientX));
    };
    const up = () => {
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', up);
      setDragging(false);
      setDetailW((w) => {
        try {
          localStorage.setItem(DETAIL_W_KEY, String(w));
        } catch {
          /* storage blocked - the width just is not remembered */
        }
        return w;
      });
    };
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', up);
  }, [clampW]);
  const resetW = useCallback(() => {
    setDetailW(clampW(DETAIL_W_DEFAULT));
    try {
      localStorage.removeItem(DETAIL_W_KEY);
    } catch {
      /* ignore */
    }
  }, [clampW]);

  const conds = useMemo(() => sortedConds(conditions, side), [conditions, side]);
  const sym = snap?.symbols.find((s) => s.code === selected);

  const focusKey = focus || (sym ? (side === 'buy' ? sym.lastEval?.condKey : sym.lastSell?.condKey) : null) || null;
  const condKey = focusKey ? focusKey.split('/')[0] : null;
  const cond = condKey ? condIndex(conditions, side).get(condKey) : undefined;
  const items = useMemo(() => editItemsFor(cond), [cond]);
  const ed = useValueEditing(items);
  const canEdit = connected && conditions?.source === 'server';

  // unsaved edits pin the node (a new snapshot must not move the panel to another condition)
  useEffect(() => {
    if (ed.dirty && !focus && focusKey) setFocus(focusKey);
  }, [ed.dirty, focus, focusKey]);

  const changeFocus = (next: string | null): boolean => {
    if (next === focusKey) return true;
    if (ed.dirty && !window.confirm('저장하지 않은 설정값 변경이 있습니다. 버리고 이동할까요?')) return false;
    ed.cancel();
    setFocus(next);
    return true;
  };

  // header toggles + marks of every node
  const ext = useMemo(() => {
    const m = new Map<string, NodeExt>();
    for (const c of conds) {
      const k = condKeyOf(c.no);
      const meta = Object.values(c.values_meta || {});
      const e: NodeExt = { pendingMark: meta.some((v) => v.pending), ovr: meta.some((v) => v.has_override) };
      // [2026-11-27] what the bot does with the condition. [Codex round 3] Only on the live day (a past day ran with the
      // settings of that day, which are not known here): the running bot's own state when it reports one, else the stored
      // settings - and the tooltip says which of the two it is
      const run = c.apply_running;
      const ap = side === 'buy' && isLive ? run ?? c.apply : undefined;
      if (ap === 'off' || ap === 'record') {
        e.notApplied = ap;
        e.notAppliedWhy =
          (run ? '실행 중인 봇 기준' : '저장된 설정 기준 (실행 중인 봇의 상태는 확인할 수 없음)') +
          ': 규칙 매매가 이 조건으로 매수를 막지 않습니다' +
          (!run && (c.off_by || []).length ? ` (${(c.off_by || []).join(', ')})` : '') +
          ' - 제어 탭 > 규칙 매매 > 세부 설정';
      }
      // the ENABLE_* option switches inside the condition (what they would be after 저장 for the node being edited)
      const sw = editItemsFor(c)
        .filter((i) => isEnableItem(i))
        .map((it) => {
          const saved = savedValue(it) === true;
          const on = k === condKey && it.key in ed.drafts ? ed.drafts[it.key] === true : saved;
          // [2026-12-01] dirty = an unsaved change (a stored value waiting for the condition JSON is not one)
          return { key: it.key, on, dirty: k === condKey && it.key in ed.changes };
        });
      if (sw.length) {
        e.optOn = sw.filter((x) => x.on).length;
        e.optTotal = sw.length;
        e.optDirty = sw.some((x) => x.dirty);
        e.optTip = [`이 조건 안의 옵션 스위치 ${sw.length}개 중 ${e.optOn}개 켜짐 (조건 자체를 끄는 표시가 아닙니다) - 노드를 눌러 오른쪽 패널에서 바꿉니다`, ...sw.map((x) => `${x.key} = ${x.on ? 'ON' : 'OFF'}${x.dirty ? ' (저장 전)' : ''}`)].join('\n');
      }
      // [2026-11-27] the whole-condition switch, as in the rule settings list (stored settings; live day only)
      const a = side === 'buy' && isLive ? condApplyInfo(c) : null;
      if (a && a.stored !== null) {
        e.applyStored = a.stored;
        e.applySwitch = a.editable;
        e.applyOffByList = a.offByList;
        e.applyLocked = a.locked;
        e.applyRestart = a.restartPending;
        e.applyTip = [
          `조건 전체: ${COND_APPLY_KO[a.stored]} - ${a.stored === 'on' ? '통과하지 못하면 매수하지 않습니다' : a.stored === 'record' ? '평가 · 기록만 하고 매수를 막지 않습니다' : '매수를 막지 않습니다'}`,
          a.offByList ? '조건 전체가 꺼져 있음 (적용 해제 목록 BUY_CONDITION_OFF)' : '',
          a.offBySettings.length ? `${a.offByList ? '그 밖에' : '조건은 켜져 있지만'} 설정값 때문에 ${a.stored === 'record' ? '기록만' : '막지 않음'}: ${a.offBySettings.join(', ')}` : '',
          a.locked ? `필수 - 끌 수 없음${a.lockedReason ? `: ${a.lockedReason}` : ''}` : '',
          `실행 중인 봇: ${a.running === null ? '확인할 수 없음 (봇이 꺼져 있거나 이전 버전)' : COND_APPLY_KO[a.running]}${a.restartPending ? ' -> 저장된 설정은 r003 재시작 후 적용' : ''}`,
          a.editable ? `누르면 조건 전체를 ${a.offByList ? '다시 사용' : '적용 해제'}합니다 (확인 후 바로 저장, r003 재시작 후 적용)` : !a.locked ? '서버의 실시간 조건 목록일 때만 바꿀 수 있습니다' : '',
        ]
          .filter(Boolean)
          .join('\n');
      }
      m.set(k, e);
    }
    return m;
  }, [conds, condKey, ed.drafts, ed.changes, isLive, side]);

  // [2026-11-27] the header toggle switches the WHOLE condition (server BUY_CONDITION_OFF) - same request as the rule settings
  // window: confirmed, saved at once (not a panel draft), applied after an r003 restart
  const condApply = useCondApply();
  const toggleCtx = {
    disabled: !canEdit || condApply.busy,
    toggle: (node: string) => {
      const target = conds.find((c) => condKeyOf(c.no) === node);
      if (!target || side !== 'buy' || !isLive) return;
      const a = condApplyInfo(target);
      if (!a.editable) return;
      void condApply.setCondApply(target, a.offByList);
    },
  };

  const { nodes, edges } = useMemo(() => build(snap, conds, side, sym, focus, ext), [snap, conds, side, sym, focus, ext]);
  const ev = focusKey && sym ? lastEventAt(timeline?.code === sym.code ? timeline.events : undefined, focusKey, side) : undefined;
  const stat = focusKey ? (side === 'buy' ? snap?.buyStats[focusKey] : undefined) : undefined;
  // [2026-11-16] the checks that failed in the last block of this node, with values; current settings from every condition
  const blocks = useMemo<BlockItem[]>(() => {
    if (side !== 'buy' || !ev || ev.result !== 'fail') return [];
    const valueOf = (k: string) => {
      for (const c of [...(conditions?.buy || []), ...(conditions?.sell || [])]) if (c.values && k in c.values) return c.values[k];
      return undefined;
    };
    return explainBlock(ev.reason, valueOf, items.map((i) => i.key), ev.raw);
  }, [side, ev, conditions, items]);
  const alerts = useMemo(() => blockedKeyNotes(blocks), [blocks]);
  const itemKeys = useMemo(() => new Set(items.map((i) => i.key)), [items]);
  // blocked thresholds first, then related keys, then the rest (display order only)
  const shownItems = useMemo(() => {
    const rank = (k: string) => (alerts[k]?.includes('막힘:') ? 0 : alerts[k] ? 1 : 2);
    return [...items].sort((a, b) => rank(a.key) - rank(b.key));
  }, [items, alerts]);
  const valueText = (k: string) => {
    for (const c of [...(conditions?.buy || []), ...(conditions?.sell || [])]) if (c.values && k in c.values) return JSON.stringify(c.values[k]);
    return '?';
  };
  const sstat = focusKey && side === 'sell' ? snap?.sellStats[focusKey] : undefined;
  // [2026-12-07] (user) today's summary line above the diagram - the whole day, all symbols (the node bars' totals)
  const summary = useMemo(() => {
    if (!snap) return null;
    const titleOf = (k: string) => conds.find((c) => condKeyOf(c.no) === k)?.title || PSEUDO_LABEL[k] || k;
    const top = (e: [string, number][]) => e.filter(([k, v]) => !k.includes('/') && v > 0).sort((a, b) => b[1] - a[1])[0];
    const syms = snap.symbols;
    const ruleTrades = netTrades(snap.trades || [], net).filter((t) => strategyOfTrade(t) === 'rule');
    if (side === 'buy') {
      const st = Object.entries(snap.buyStats || {}).filter(([k]) => !k.includes('/'));
      const block = st.reduce((a, [, v]) => a + (v.block || 0), 0);
      const pre = st.reduce((a, [, v]) => a + (v.preOpenBlock || 0), 0);
      const hold = st.reduce((a, [, v]) => a + (v.hold || 0), 0);
      const t = top(st.map(([k, v]) => [k, v.block || 0]));
      const total = conditions?.buy.length || 0;
      return {
        parts: [
          `감시 ${fmtInt(syms.length)}종목 · 평가 ${fmtInt(syms.filter((x) => x.lastEval).length)}종목`,
          `조건 전부 통과 ${fmtInt(syms.filter((x) => total > 0 && x.furthestOrderToday >= total).length)}종목`,
          `막힘 합 ${fmtInt(block)}회${hold ? ` · 대기 ${fmtInt(hold)}회` : ''}${pre ? ` · 개장 전 막힘 ${fmtInt(pre)}회` : ''}`,
          t ? `최다 막힘 ${titleOf(t[0])} ${fmtInt(t[1])}회` : '',
          `규칙 매수 체결 ${fmtInt(ruleTrades.filter((x) => x.side === 'BUY').length)}건`,
        ],
        pnl: null as number | null,
      };
    }
    const st = Object.entries(snap.sellStats || {}).filter(([k]) => !k.includes('/'));
    const trig = st.reduce((a, [, v]) => a + (v.trigger || 0), 0);
    const hold = st.reduce((a, [, v]) => a + (v.hold || 0), 0);
    const t = top(st.map(([k, v]) => [k, v.trigger || 0]));
    const sells = ruleTrades.filter((x) => x.side === 'SELL');
    return {
      parts: [
        `보유 ${fmtInt(syms.filter((x) => x.position || accountRow(snap, x.code)).length)}종목`,
        `발동 합 ${fmtInt(trig)}회 · 보류 ${fmtInt(hold)}회`,
        t ? `최다 발동 ${titleOf(t[0])} ${fmtInt(t[1])}회` : '',
        `규칙 매도 체결 ${fmtInt(sells.length)}건`,
      ],
      pnl: sells.reduce((a, x) => a + (x.pnlKrw || 0), 0),
    };
  }, [snap, side, conds, conditions, net]);

  return (
    <div className="pipeline">
      <div className="toolbar">
        <div className="seg">
          <button className={side === 'buy' ? 'on' : ''} onClick={() => { if (side !== 'buy' && changeFocus(null)) setSide('buy'); }}>
            매수 파이프라인 ({conditions?.buy.length || 0})
          </button>
          <button className={side === 'sell' ? 'on' : ''} onClick={() => { if (side !== 'sell' && changeFocus(null)) setSide('sell'); }}>
            매도 파이프라인 ({conditions?.sell.length || 0})
          </button>
        </div>
        <SymbolPicker />
        {sym && (
          <span className="symline">
            {(() => {
              const a = accountRow(snap, sym.code);
              return a ? `보유 ${a.qty}주 @ ${fmtInt(a.avg)}` : sym.position ? `보유 ${sym.position.qty}주 @ ${fmtInt(sym.position.buyPrice)}` : '미보유';
            })()}
            {(() => {
              const rz = realBy ? (realBy.get(sym.code) ?? sym.realizedKrw) : sym.realizedKrw;
              return rz ? ` · 실현 ${fmtKrw(rz)}${net ? ' (제세금 포함)' : ''}` : '';
            })()}
            {side === 'buy' && sym.lastEval ? ` · 마지막 평가 ${fmtKstTime(sym.lastEval.ts)}` : ''}
          </span>
        )}
        {condApply.msg && <span className="small apply-msg">{condApply.msg}</span>}
        <span className="legend">
          {sym ? (
            side === 'buy' ? (
              <>
                <i className="lg pass">✓ 통과</i>
                <i className="lg fail">✕ 막힘</i>
                <i className="lg hold">… 대기</i>
                <i className="lg idle">· 미도달</i>
                <i className="lg diag">진단 P/F (점선)</i>
              </>
            ) : (
              <>
                <i className="lg fail">✕ 발동</i>
                <i className="lg hold">… 보류</i>
                <i className="lg idle">· 해당 없음</i>
              </>
            )
          ) : (
            <span className="muted">노드 너비·막대 = 오늘 정규장 막힌 폴링 수 (개장 전 별도 표기)</span>
          )}
        </span>
      </div>
      {summary && (
        <div className="pipe-summary small" title="오늘 전체 종목 합계 (노드 막대와 같은 수치) - 매도 쪽 실현 손익은 규칙 매매만">
          <b>오늘 요약</b>
          {summary.parts.filter(Boolean).map((t) => (
            <span key={t}>{t}</span>
          ))}
          {summary.pnl !== null && summary.pnl !== 0 && (
            <span>
              규칙 실현 손익 <b className={pnlClass(summary.pnl)}>{fmtKrw(summary.pnl)}</b>
              {net ? ' (제세금 포함)' : ''}
            </span>
          )}
        </div>
      )}
      <div className="pipeline-body" ref={bodyRef}>
        <div className="flow">
          {!snap && <div className="empty-overlay">데이터 없음 - 설정/연결 탭에서 서버에 연결하거나 로컬 폴더를 여세요.</div>}
          <ToggleCtx.Provider value={toggleCtx}>
          <ReactFlow
            key={side}
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            fitView
            // [2026-11-17] always start at zoom 1 (the wider detail panel must not shrink the diagram) - +/- and pinch still zoom
            fitViewOptions={{ padding: 0.04, minZoom: 1, maxZoom: 1 }}
            minZoom={0.2}
            panOnScroll
            zoomOnScroll={false}
            zoomOnPinch
            nodesDraggable={false}
            nodesConnectable={false}
            elementsSelectable={false}
            onNodeClick={(_e, n) => n.type === 'cond' && changeFocus(n.id === focus ? null : n.id)}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={24} size={1} />
            <Controls showInteractive={false} />
          </ReactFlow>
          </ToggleCtx.Provider>
        </div>
        <div
          className={`detail-splitter${dragging ? ' dragging' : ''}`}
          onPointerDown={startDrag}
          onDoubleClick={resetW}
          title="끌어서 설명 패널 폭 조절 (두 번 누르면 기본 폭)"
        />
        <aside className="detail" style={{ width: detailW }}>
          {!focusKey && <p className="muted">노드를 누르면 조건 설명과 마지막 로그 원문을 보여 줍니다.</p>}
          {focusKey && (
            <>
              <h3>
                {focusKey.startsWith('_') ? focusKey + ' ' : ''}
                {cond?.title || PSEUDO_LABEL[focusKey] || focusKey}
              </h3>
              {cond && (
                <div className="kv">
                  <span>함수</span>
                  <code>{cond.func}</code>
                  <span>단계</span>
                  <span>{cond.stage}</span>
                  <span>평가 순서</span>
                  <span>{cond.order}</span>
                </div>
              )}
              {cond?.description && <p className="desc">{cond.description}</p>}
              {stat && (
                <p>
                  오늘 전체: 막힘 {fmtInt(stat.block)} · 통과 {fmtInt(stat.pass)}
                  {stat.hold ? ` · 대기 ${fmtInt(stat.hold)}` : ''}
                  {stat.preOpenBlock ? ` · 개장 전 막힘 ${fmtInt(stat.preOpenBlock)}` : ''}
                </p>
              )}
              {sstat && (
                <p>
                  오늘 전체: 발동 {sstat.trigger} · 보류 {sstat.hold}
                </p>
              )}
              {sym && (
                <>
                  <h4>
                    {sym.code} {sym.name} {sym.nxt && <NxtMark />} - 이 조건의 마지막 로그
                  </h4>
                  {ev ? (
                    <>
                      <p>
                        {fmtKstTime(ev.ts)} [{ev.tag}] {ev.reason}
                      </p>
                      {blocks.length > 0 && (
                        <div className="blocklist">
                          <div className="bl-head">막힌 항목 ({blocks.length}) - 빨간 설정값을 바꾸면 이 항목의 기준이 바뀝니다</div>
                          {blocks.map((b) => (
                            <div key={b.code} className="bl-item">
                              <div className="bl-label">✕ {b.label}</div>
                              {(b.actual || b.limit) && (
                                <div className="bl-cmp">
                                  {b.actual && <span>현재 <b className="bad">{b.actual}</b></span>}
                                  {b.limit && <span>기준 <b>{b.limit}</b></span>}
                                </div>
                              )}
                              {b.keys.length > 0 && (
                                <div className="bl-keys">
                                  {b.keys.map((k, i) => (itemKeys.has(k) ? (
                                    <button key={k} className={`bl-key${i === 0 ? ' main' : ''}`}
                                      title={canEdit ? '설정값 표의 이 줄로 이동해 값 입력칸을 선택합니다' : '설정값 표의 이 줄로 이동'}
                                      onClick={() => focusValueRow(k)}>
                                      {i === 0 && canEdit ? `✎ ${k} 수정` : k}
                                    </button>
                                  ) : (
                                    <span key={k} className={`bl-key off${i === 0 ? ' main' : ''}`} title="이 노드의 설정값 목록에 없는 키 - 현재값만 표시">
                                      {k} = {valueText(k)}
                                    </span>
                                  )))}
                                </div>
                              )}
                              <div className="bl-code mono">{b.code}</div>
                            </div>
                          ))}
                        </div>
                      )}
                      <pre className="raw">{ev.raw}</pre>
                    </>
                  ) : (
                    <p className="muted">오늘 이 조건에 해당하는 로그가 없습니다 (최근 2,000건 기준).</p>
                  )}
                </>
              )}
              {items.length > 0 && (
                <>
                  <h4>설정값</h4>
                  {overrideErrors.length > 0 && (
                    <div className="callout warn small">
                      서버가 거부한 오버라이드 항목:
                      <ul>
                        {overrideErrors.map((e) => (
                          <li key={e}>{e}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {!canEdit && (
                    <p className="muted small">
                      {connected ? '서버의 r016 조건 JSON이 아니어서 읽기 전용입니다 (설정/연결 탭에서 조건 JSON 새로고침).' : '서버에 연결되어 있지 않아 읽기 전용입니다.'}
                    </p>
                  )}
                  <ValuesEditor items={shownItems} ed={ed} disabled={!canEdit} alerts={alerts} />
                  {canEdit && items.some((i) => i.editable) && (
                    <>
                      <EditorActions ed={ed} disabled={!canEdit} />
                      <p className="muted small">저장한 값은 서버 오버라이드 파일에 기록되고, r003을 재시작해야 봇에 반영됩니다 (핫리로드 없음).</p>
                    </>
                  )}
                </>
              )}
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
