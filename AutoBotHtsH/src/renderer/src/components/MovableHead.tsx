// Update log
// - [2026-12-08] type=feat (user 2026-12-08) every table of the HTS windows: header click still sorts where a table sorts (onClick),
//   right click on a header = menu with a check per column (show / hide, at least one stays) and "기본 순서 · 넓이로" (opts.<oKey>,
//   opts.<wKey> and opts.<oKey>Hide cleared); useCols gives the shown order. Used by the order book, 관심(목록) / 관심(요약), 순위,
//   VI, 뉴스, the order window lists (체결 / 잔고 / 미체결) besides the current price window tabs and the investor table
// - [2026-12-08] type=feat (user 2026-12-08) table header whose columns move (drag a header) and resize (drag the right edge, double
//   click = default), order / widths kept in the window's opts; used by the current price window 체결 / 일별 tabs and the investor
//   table (also in the stock info window)

import { useLayoutEffect, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { useStore, type Win } from '../store';
import { useOutsideClose } from '../hooks';
import { placePop } from './FloatPop';

export function colOrder<K extends string>(saved: unknown, all: readonly K[]): K[] {
  const keep = Array.isArray(saved) ? (saved.filter((k, i) => all.includes(k as K) && saved.indexOf(k) === i) as K[]) : [];
  return [...keep, ...all.filter((k) => !keep.includes(k))];
}

export function moveCol<K>(order: K[], from: K, to: K): K[] {
  if (from === to) return order;
  const out = order.filter((k) => k !== from);
  const at = out.indexOf(to);
  // dropping on a column to the right puts it after that column, to the left before it
  out.splice(order.indexOf(from) < order.indexOf(to) ? at + 1 : at, 0, from);
  return out;
}

/** the hidden columns that may be hidden: known keys only, and never all of them */
export function hiddenCols<K extends string>(saved: unknown, all: readonly K[]): K[] {
  const h = Array.isArray(saved) ? (all.filter((k) => saved.includes(k)) as K[]) : [];
  return h.length >= all.length ? [] : h;
}

export type ColDef = {
  label: ReactNode;
  /** the name in the right-click menu when label is not plain text */
  name?: string;
  num?: boolean;
  title?: string;
  /** a header click (sorting) */
  onClick?: () => void;
  cls?: string;
};

/** the full order (hidden ones included) and the shown columns of a table */
export function useCols<K extends string>(win: Win, oKey: string, all: readonly K[]): { full: K[]; shown: K[] } {
  const full = colOrder<K>(win.opts[oKey], all);
  const hidden = hiddenCols<K>(win.opts[`${oKey}Hide`], all);
  return { full, shown: full.filter((k) => !hidden.includes(k)) };
}

/** a table header whose columns move (drag a header) and resize (drag its right edge, double click = default); right click = column
 *  menu. Order, widths and hidden columns are kept in the window's opts under oKey / wKey / oKey + 'Hide'; the fit column is only as
 *  wide as its text until a width is set */
export function MovableHead<K extends string>({
  win,
  cols,
  all,
  oKey,
  wKey,
  fit,
  children,
}: {
  win: Win;
  cols: Record<K, ColDef>;
  /** every column key in the default order */
  all: readonly K[];
  oKey: string;
  wKey: string;
  fit?: K;
  /** more header rows (e.g. a sum row), drawn under the column names */
  children?: ReactNode;
}) {
  const { full, shown } = useCols(win, oKey, all);
  const hKey = `${oKey}Hide`;
  const hidden = hiddenCols<K>(win.opts[hKey], all);
  const saved = (win.opts[wKey] || {}) as Partial<Record<K, number>>;
  const [drag, setDrag] = useState<{ key: K; w: number } | null>(null);
  const [over, setOver] = useState<K | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const width = (k: K) => (drag?.key === k ? drag.w : saved[k]);
  const setOpts = useStore.getState().setOpts;
  const mime = `text/x-qcol-${oKey}`.toLowerCase();   // dataTransfer types are lower case

  const startResize = (e: React.MouseEvent, k: K) => {
    e.preventDefault();
    e.stopPropagation();
    const th = (e.currentTarget as HTMLElement).parentElement as HTMLElement;
    const x0 = e.clientX;
    const w0 = th.getBoundingClientRect().width;
    let w = w0;
    const move = (ev: MouseEvent) => {
      w = Math.max(28, Math.round(w0 + ev.clientX - x0));
      setDrag({ key: k, w });
    };
    const up = () => {
      window.removeEventListener('mousemove', move);
      window.removeEventListener('mouseup', up);
      setDrag(null);
      if (w !== w0) setOpts(win.id, { [wKey]: { ...saved, [k]: w } });
    };
    window.addEventListener('mousemove', move);
    window.addEventListener('mouseup', up);
  };
  const resetWidth = (k: K) => {
    const next = { ...saved };
    delete next[k];
    setOpts(win.id, { [wKey]: next });
  };
  const toggle = (k: K) => {
    const next = hidden.includes(k) ? hidden.filter((x) => x !== k) : [...hidden, k];
    if (next.length < all.length) setOpts(win.id, { [hKey]: next });
  };
  const nameOf = (k: K) => cols[k].name || (typeof cols[k].label === 'string' ? (cols[k].label as string) : k) || k;
  const changed = Array.isArray(win.opts[oKey]) || hidden.length > 0 || Object.keys(saved).length > 0;

  return (
    <thead>
      <tr className="mh-row">
        {shown.map((k) => {
          const w = width(k);
          const c = cols[k];
          return (
            <th
              key={k}
              className={`${c.num ? 'num' : ''}${c.onClick ? ' sortable' : ''}${c.cls ? ` ${c.cls}` : ''}${k === fit && w === undefined ? ' fit' : ''}${over === k ? ' col-drop' : ''}`}
              style={w !== undefined ? { width: w, minWidth: w, maxWidth: w } : undefined}
              draggable
              title={`${c.title ? `${c.title}\n` : ''}${c.onClick ? '누르면 정렬 · ' : ''}끌어서 칼럼 이동 · 오른쪽 경계를 끌어 넓이 조절 (두 번 누르면 기본 넓이) · 우클릭: 칼럼 보이기 / 기본값`}
              onClick={c.onClick}
              onContextMenu={(e) => (e.preventDefault(), e.stopPropagation(), setMenu({ x: e.clientX, y: e.clientY }))}
              onDragStart={(e) => {
                e.stopPropagation();
                e.dataTransfer.setData(mime, k);
                e.dataTransfer.effectAllowed = 'move';
              }}
              onDragOver={(e) => {
                if (!e.dataTransfer.types.includes(mime)) return;
                e.preventDefault();
                e.stopPropagation();
                setOver(k);
              }}
              onDragLeave={() => setOver((v) => (v === k ? null : v))}
              onDrop={(e) => {
                if (!e.dataTransfer.types.includes(mime)) return;
                e.preventDefault();
                e.stopPropagation();
                setOver(null);
                const from = e.dataTransfer.getData(mime) as K;
                if (cols[from]) setOpts(win.id, { [oKey]: moveCol(full, from, k) });
              }}
              onDragEnd={() => setOver(null)}
            >
              {c.label}
              <span className="col-resize" onMouseDown={(e) => startResize(e, k)} onClick={(e) => e.stopPropagation()} onDoubleClick={(e) => (e.stopPropagation(), resetWidth(k))} />
            </th>
          );
        })}
      </tr>
      {children}
      {menu &&
        createPortal(
            <ColMenu at={menu} onClose={() => setMenu(null)}>
              {full.map((k) => (
                <label key={k} className="ctx-item check">
                  <span>
                    <input type="checkbox" checked={!hidden.includes(k)} disabled={!hidden.includes(k) && shown.length <= 1} onChange={() => toggle(k)} /> {nameOf(k)}
                  </span>
                </label>
              ))}
              <button
                className="ctx-item"
                disabled={!changed}
                onClick={() => (setOpts(win.id, { [oKey]: undefined, [wKey]: undefined, [hKey]: undefined }), setMenu(null))}
                title="칼럼 순서 · 넓이 · 숨김을 처음 상태로"
              >
                기본 순서 · 넓이로
              </button>
            </ColMenu>,
          document.body,
        )}
    </thead>
  );
}

function ColMenu({ at, onClose, children }: { at: { x: number; y: number }; onClose: () => void; children: ReactNode }) {
  const ref = useOutsideClose<HTMLDivElement>(true, onClose);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const { left, top } = placePop({ left: at.x, right: at.x, top: at.y, bottom: at.y }, el.offsetWidth, el.offsetHeight, window.innerWidth, window.innerHeight);
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
    el.style.visibility = 'visible';
  }, [at.x, at.y]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div ref={ref} className="ctx-menu" style={{ position: 'fixed', left: 0, top: 0, visibility: 'hidden' }} onMouseDown={(e) => e.stopPropagation()} onContextMenu={(e) => e.preventDefault()}>
      <div className="ctx-head muted small">칼럼 보이기</div>
      {children}
    </div>
  );
}
