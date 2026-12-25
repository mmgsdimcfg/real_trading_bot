/*
 * Update log
 * - [2026-12-24] type=fix - a str value the server stored in another form (r016 normalizes "09:30" -> "0930", EDGE_ENTRY_*) shows the
 *   stored form at once (the draft becomes the accepted value) instead of waiting out the settle time
 * - [2026-12-18] type=feat - EditItem.doc: what the key is (r001 source comment, `schema`), shown under the key (user 2026-12-18)
 * - [2026-12-09] type=feat - EditItem.readonlyNote: a read-only row says where the key is changed (설정 > 고급: the control tab keys)
 * - [2026-11-05] type=feat - r001 value editor (guide 2.2): one row per key - key + base/saved override + "미적용" mark, a widget
 *   picked by type (bool toggle, int/float/str input with a "= 0.40%" hint for *_PCT, list/dict JSON textarea), a [기본값] button
 *   (unset) and the row error (input error or the server's `rejected` message verbatim). Nothing is sent while typing:
 *   useValueEditing().save() sends only the changed keys in one `set` call; input errors block the save
 * - [2026-12-01] type=perf - save (user 2026-12-01: ~1.7 s) = ctlSet { quick }: done once stored (~0.4 s). A stored key keeps
 *   showing what was typed (not counted as a change) until the condition JSON re-read in the background carries it, 15 s at most
 * - [2026-12-01] type=perf - 기본값 (unset) the same way (user 2026-12-01): done once removed, the row shows the default at once
 *   (its "저장값" / [기본값] hidden) until the re-read lists have no override for it
 */

import { Fragment, useEffect, useMemo, useState } from 'react';
import { collectChanges, fmtValue, initialDraft, parseDraft, pctHint, type Draft, type ValueType } from '../../../shared/control';
import { EDGE_LIVE_GATE_KEYS, EDGE_LIVE_KEY, EDGE_LIVE_ON_WARNING } from '../../../shared/paper';
import { useStore } from '../store';

export interface EditItem {
  key: string;
  type: ValueType;
  base: unknown;
  override: unknown;
  has_override: boolean;
  pending: boolean;
  editable: boolean;
  /** shown for read-only rows */
  current?: unknown;
  /** [2026-12-09] why a row is read-only / where it is changed (shown instead of "읽기 전용") */
  readonlyNote?: string;
  /** [2026-12-18] what the key is (r001 source comment) */
  doc?: string;
}

/** [2026-12-01] how long a stored value may wait for the condition JSON before its draft is dropped anyway */
const SETTLE_MS = 15000;

export function useValueEditing(items: EditItem[]) {
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [serverErrors, setServerErrors] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState('');
  const bumpHistory = useStore((s) => s.bumpHistory);

  // [2026-12-01] (user 2026-12-01: the value editor's save took ~1.7 s) a stored key keeps showing what was typed until the
  // condition JSON (re-read in the background) carries it - then its draft is dropped; it never counts as a change meanwhile.
  // Given up after SETTLE_MS (the draft is dropped and the server's value shows)
  const [settling, setSettling] = useState<Record<string, number>>({});
  /** [2026-12-01] keys reset to the default (unset) whose re-read has not come yet: shown without their old override */
  const [clearing, setClearing] = useState<Record<string, true>>({});
  const all = useMemo(() => collectChanges(items, drafts), [items, drafts]);
  const collected = useMemo(() => {
    if (!Object.keys(settling).length) return all;
    const changes = { ...all.changes };
    for (const k of Object.keys(settling)) delete changes[k];
    return { changes, errors: all.errors };
  }, [all, settling]);
  useEffect(() => {
    const keys = Object.keys(settling);
    if (!keys.length) return;
    const now = Date.now();
    // carried = the saved value now equals the draft (not a change any more) - for a reset: the key has no override any more;
    // or waited long enough
    const carried = (k: string) => (clearing[k] ? items.some((i) => i.key === k && !i.has_override) : !(k in all.changes));
    const done = keys.filter((k) => carried(k) || now - settling[k] > SETTLE_MS);
    if (done.length) {
      setDrafts((d) => {
        const n = { ...d };
        for (const k of done) delete n[k];
        return n;
      });
      setSettling((s) => {
        const n = { ...s };
        for (const k of done) delete n[k];
        return n;
      });
      setClearing((c) => {
        const n = { ...c };
        for (const k of done) delete n[k];
        return n;
      });
    }
    if (done.length === keys.length) return;
    const id = window.setTimeout(() => setSettling((s) => ({ ...s })), SETTLE_MS); // look again once the wait is over
    return () => window.clearTimeout(id);
  }, [all, settling, clearing, items]);
  const dirty = Object.keys(collected.changes).length > 0 || Object.keys(collected.errors).length > 0;
  const errors = { ...serverErrors, ...collected.errors };

  const setDraft = (key: string, v: Draft) => {
    setDrafts((d) => ({ ...d, [key]: v }));
    setServerErrors(({ [key]: _drop, ...rest }) => rest);
    setSettling(({ [key]: _s, ...rest }) => rest); // typed again: a change of its own
    setClearing(({ [key]: _c, ...rest }) => rest);
  };
  const cancel = () => {
    setDrafts({});
    setSettling({});
    setClearing({});
    setServerErrors({});
    setMsg('');
  };
  const save = async () => {
    if (Object.keys(collected.errors).length) {
      setMsg('입력 오류가 있는 행을 고친 뒤 저장하세요.');
      return;
    }
    const changes = collected.changes;
    if (!Object.keys(changes).length) return;
    // [2026-11-25] Edge AI live orders: the same warning as the control tab's own checkbox, whichever editor switches it on
    if (changes[EDGE_LIVE_KEY] === true && !window.confirm(EDGE_LIVE_ON_WARNING)) {
      setMsg('저장하지 않았습니다.');
      return;
    }
    // ... and the Edge-AI-only strategy (real orders by the model signal alone), like the control tab's own switch
    if (
      String(changes.TRADING_STRATEGY_MODE ?? '').toLowerCase() === 'edge' &&
      !window.confirm(
        'TRADING_STRATEGY_MODE=edge: Edge AI 신호만으로 실제 매수 / 매도 주문을 냅니다 (규칙 매매 없음).\n' +
          '과거 검증은 모두 손실이었습니다. r003 재시작 후 적용됩니다.\n\n바꿀까요?',
      )
    ) {
      setMsg('저장하지 않았습니다.');
      return;
    }
    setSaving(true);
    setMsg('저장 중…');
    try {
      // [2026-12-01] quick: answered once stored (+ the mode states); the condition JSON follows in the background
      const r = await window.api.ctlSet(changes, { quick: true });
      const accepted = Object.keys(r.data?.accepted || {});
      const rejected = r.data?.rejected || {};
      const at = Date.now();
      setSettling((s) => ({ ...s, ...Object.fromEntries(accepted.map((k) => [k, at])) }));
      const normalized = Object.entries(r.data?.accepted || {}).filter(([k, v]) => typeof v === 'string' && v !== changes[k]);
      if (normalized.length) setDrafts((d) => ({ ...d, ...Object.fromEntries(normalized) }) as Record<string, Draft>);
      setClearing((c) => Object.fromEntries(Object.entries(c).filter(([k]) => !accepted.includes(k))) as Record<string, true>);
      setServerErrors(rejected);
      if (accepted.length) bumpHistory();
      if (r.ok) setMsg(`${accepted.length}건 저장 - r003 재시작 후 반영됩니다.`);
      else if (Object.keys(rejected).length) setMsg(`${accepted.length}건 저장, ${Object.keys(rejected).length}건 거부 (행의 서버 메시지 참고)`);
      else setMsg(`저장 실패: ${r.error}`);
    } finally {
      setSaving(false);
    }
  };
  const unset = async (key: string) => {
    // [2026-11-25] these decide whether Edge AI live buys can start (their defaults: Edge AI 매매 on, 자동 매도 손절만, 실제 매매 off)
    if (
      EDGE_LIVE_GATE_KEYS.includes(key) &&
      !window.confirm(
        `${key} 를 기본값으로 되돌립니다.\n\n이 값은 Edge AI 실제 매매(EDGE_LIVE_ORDERS)가 새로 살 수 있는 조건에 들어갑니다 ` +
          '(Edge AI 매매 켜짐 + 실제 매매 켜짐 + 자동 매도 전체). 저장된 실제 매매 설정이 켜져 있으면 되돌린 뒤 r003 재시작 때 ' +
          '실제 매수가 시작될 수 있습니다. 제어 탭에서 확인하세요.\n\n되돌릴까요?',
      )
    )
      return;
    setMsg('기본값으로 되돌리는 중…');
    // [2026-12-01] quick (user 2026-12-01: ~1.7 s): done once removed; the row shows the default at once (a settling draft of the
    // base value, its "저장값" / [기본값] hidden) until the re-read lists carry it - like a save
    const r = await window.api.ctlUnset([key], { quick: true });
    const it = items.find((i) => i.key === key);
    if (r.ok) {
      if (it) {
        setDrafts((d) => ({ ...d, [key]: initialDraft({ ...it, has_override: false }) }));
        setSettling((s) => ({ ...s, [key]: Date.now() }));
        setClearing((c) => ({ ...c, [key]: true }));
      } else {
        setDrafts(({ [key]: _d, ...rest }) => rest);
        setSettling(({ [key]: _s, ...rest }) => rest);
      }
      setServerErrors(({ [key]: _e, ...rest }) => rest);
      bumpHistory();
      setMsg(`${key} 기본값으로 되돌림 - r003 재시작 후 반영됩니다.`);
    } else setMsg(`되돌리기 실패: ${r.error}`);
  };
  return { drafts, setDraft, errors, dirty, changes: collected.changes, clearing, saving, msg, save, cancel, unset, setDrafts };
}

export type ValueEditing = ReturnType<typeof useValueEditing>;

function Widget({ it, ed, disabled }: { it: EditItem; ed: ValueEditing; disabled: boolean }) {
  const d = it.key in ed.drafts ? ed.drafts[it.key] : initialDraft(it);
  if (!it.editable) return <span className="ro mono">{fmtValue(it.current ?? it.base)}</span>;
  if (it.type === 'bool') {
    return (
      <label className="toggle" title={d === true ? '켜짐' : '꺼짐'}>
        <input type="checkbox" disabled={disabled} checked={d === true} onChange={(e) => ed.setDraft(it.key, e.target.checked)} />
        <span>{d === true ? 'ON' : 'OFF'}</span>
      </label>
    );
  }
  if (it.type === 'list' || it.type === 'dict' || it.type === 'null') {
    return (
      <textarea
        className="mono"
        spellCheck={false}
        rows={Math.min(5, Math.max(1, Math.ceil(String(d).length / 34)))}
        disabled={disabled}
        value={String(d)}
        onChange={(e) => ed.setDraft(it.key, e.target.value)}
      />
    );
  }
  const p = parseDraft(it.type, d);
  const hint = p.ok ? pctHint(it.key, p.value) : '';
  return (
    <div className="vinput">
      <input
        className="mono"
        spellCheck={false}
        disabled={disabled}
        inputMode={it.type === 'str' ? 'text' : 'decimal'}
        value={String(d)}
        onChange={(e) => ed.setDraft(it.key, e.target.value)}
      />
      {hint && <span className="muted small">{hint}</span>}
    </div>
  );
}

/** [2026-11-16] alerts: key -> note of the last block ("막힘: ..." = the threshold that stopped the buy, red; "관련: ..." = keys of the same
 *  check, amber). Rows get id "vrow-<key>" so the block list can scroll to them. */
/** [2026-11-16] focus the value box of one row (block list "이 값 수정") */
export function focusValueRow(key: string) {
  const row = document.getElementById(`vrow-${key}`);
  if (!row) return;
  row.scrollIntoView({ block: 'center', behavior: 'smooth' });
  const box = row.querySelector<HTMLInputElement | HTMLTextAreaElement>('.vw input:not([type=checkbox]), .vw textarea, .vw input');
  if (box && !box.disabled) setTimeout(() => { box.focus(); if ('select' in box) box.select(); }, 250);
}

export function ValuesEditor({ items, ed, disabled, alerts }: { items: EditItem[]; ed: ValueEditing; disabled: boolean; alerts?: Record<string, string> }) {
  return (
    <table className="values edit">
      <tbody>
        {items.map((it) => {
          const err = ed.errors[it.key];
          const changed = it.key in ed.changes;
          const hasOverride = it.has_override && !ed.clearing[it.key]; // [2026-12-01] reset, its re-read still on the way
          const alert = alerts?.[it.key];
          const alertCls = alert ? (alert.includes('막힘:') ? 'blocked' : 'related') : '';
          return (
            <Fragment key={it.key}>
              <tr id={`vrow-${it.key}`} className={`${err ? 'verr-row' : ''} ${changed ? 'changed' : ''} ${it.editable ? '' : 'readonly'} ${alertCls}`}>
                <td>
                  <div className="vk mono">
                    {it.key}
                    {it.pending && (
                      <i className="pend-dot" title="저장됐지만 실행 중인 봇에는 아직 반영되지 않음 (재시작 필요)">
                        미적용
                      </i>
                    )}
                  </div>
                  {it.doc && <div className="vdoc">{it.doc}</div>}
                  <div className="vb">
                    기본 {fmtValue(it.base)}
                    {pctHint(it.key, it.base) && ` (${pctHint(it.key, it.base).slice(2)})`}
                    {hasOverride && <b> · 저장값 {fmtValue(it.override)}</b>}
                    {!it.editable && (it.readonlyNote ? <> · 읽기 전용 - {it.readonlyNote}</> : ' · 읽기 전용')}
                  </div>
                  {alert && <div className="vblock">{alert}</div>}
                </td>
                <td className="vw">
                  <Widget it={it} ed={ed} disabled={disabled} />
                </td>
                <td className="va">
                  {it.editable && hasOverride && (
                    <button className="mini" disabled={disabled} onClick={() => void ed.unset(it.key)} title="오버라이드를 지우고 기본값으로 (unset)">
                      기본값
                    </button>
                  )}
                </td>
              </tr>
              {err && (
                <tr className="verr">
                  <td colSpan={3}>{err}</td>
                </tr>
              )}
            </Fragment>
          );
        })}
      </tbody>
    </table>
  );
}

/** Save / cancel bar under an editor. */
export function EditorActions({ ed, disabled }: { ed: ValueEditing; disabled: boolean }) {
  return (
    <div className="actions editor-actions">
      <button className="primary" disabled={disabled || ed.saving || !ed.dirty} onClick={() => void ed.save()}>
        저장{Object.keys(ed.changes).length ? ` (${Object.keys(ed.changes).length})` : ''}
      </button>
      <button disabled={ed.saving || !ed.dirty} onClick={ed.cancel}>
        취소
      </button>
      {ed.msg && <span className="muted small">{ed.msg}</span>}
    </div>
  );
}
