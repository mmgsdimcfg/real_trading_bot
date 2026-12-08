// Update log
// - [2026-12-08] type=feat (user 2026-12-08) table header whose columns move (drag a header) and resize (drag the right edge, double
//   click = default), order / widths kept in the window's opts; used by the current price window 체결 / 일별 tabs and the investor
//   table (also in the stock info window)

import { useState } from 'react';
import { useStore, type Win } from '../store';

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

export type ColDef = { label: string; num?: boolean; title?: string };

/** a table header whose columns move (drag a header) and resize (drag its right edge, double click = default). Order and widths
 *  are kept in the window's opts under oKey / wKey; the fit column is only as wide as its text until a width is set */
export function MovableHead<K extends string>({
  win,
  cols,
  order,
  oKey,
  wKey,
  fit,
  children,
}: {
  win: Win;
  cols: Record<K, ColDef>;
  order: K[];
  oKey: string;
  wKey: string;
  fit?: K;
  /** more header rows (e.g. a sum row), drawn under the column names */
  children?: React.ReactNode;
}) {
  const saved = (win.opts[wKey] || {}) as Partial<Record<K, number>>;
  const [drag, setDrag] = useState<{ key: K; w: number } | null>(null);
  const [over, setOver] = useState<K | null>(null);
  const width = (k: K) => (drag?.key === k ? drag.w : saved[k]);
  const setOpts = useStore.getState().setOpts;
  const mime = `text/x-qcol-${oKey}`;

  const startResize = (e: React.MouseEvent, k: K) => {
    e.preventDefault();
    e.stopPropagation();
    const th = (e.currentTarget as HTMLElement).parentElement as HTMLElement;
    const x0 = e.clientX;
    const w0 = th.getBoundingClientRect().width;
    let w = w0;
    const move = (ev: MouseEvent) => {
      w = Math.max(36, Math.round(w0 + ev.clientX - x0));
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

  return (
    <thead>
      <tr>
        {order.map((k) => {
          const w = width(k);
          return (
            <th
              key={k}
              className={`${cols[k].num ? 'num' : ''}${k === fit && w === undefined ? ' fit' : ''}${over === k ? ' col-drop' : ''}`}
              style={w !== undefined ? { width: w, minWidth: w } : undefined}
              draggable
              title={`${cols[k].title ? `${cols[k].title}\n` : ''}끌어서 칼럼 이동 · 오른쪽 경계를 끌어 넓이 조절 (두 번 누르면 기본 넓이)`}
              onDragStart={(e) => {
                e.dataTransfer.setData(mime, k);
                e.dataTransfer.effectAllowed = 'move';
              }}
              onDragOver={(e) => {
                if (!e.dataTransfer.types.includes(mime)) return;
                e.preventDefault();
                setOver(k);
              }}
              onDragLeave={() => setOver((v) => (v === k ? null : v))}
              onDrop={(e) => {
                e.preventDefault();
                setOver(null);
                const from = e.dataTransfer.getData(mime) as K;
                if (cols[from]) setOpts(win.id, { [oKey]: moveCol(order, from, k) });
              }}
              onDragEnd={() => setOver(null)}
            >
              {cols[k].label}
              <span className="col-resize" onMouseDown={(e) => startResize(e, k)} onDoubleClick={() => resetWidth(k)} />
            </th>
          );
        })}
      </tr>
      {children}
    </thead>
  );
}

