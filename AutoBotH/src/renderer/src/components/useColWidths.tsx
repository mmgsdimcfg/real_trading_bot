/*
 * Update log
 * - [2026-12-08] type=feat - (user 2026-12-08) columns also move: drag a header onto another (ColTr head) - the order is kept
 *   per table (localStorage <key>.order, original column indices); ColTr reorders the cells of a full row (a row with a different
 *   cell count, e.g. colSpan, stays as written); widths stay per original column; "열 초기화" resets widths and order
 * - [2026-11-27] type=feat - Drag-to-resize table columns (user 2026-11-27, symbol board): useColWidths keeps one px width per
 *   column (localStorage), ColGrip is the handle on the right edge of a header cell. Until a column is first dragged the table keeps
 *   its default (percentage) widths; the first drag freezes every column at the width it has on screen, so only the dragged one
 *   changes. Double click on a handle = back to the default widths.
 * - [2026-11-27] type=feat - Helpers for tables without fixed widths (trade results, holdings): colTable (ref + fixed layout once
 *   a column was dragged), ColGroup, ColReset ("열 너비 초기화", shown only while widths are set)
 */

import { Children, cloneElement, Fragment, isValidElement, useCallback, useEffect, useRef, useState } from 'react';
import type { CSSProperties, HTMLAttributes, MouseEvent as ReactMouseEvent, ReactElement, ReactNode, RefObject } from 'react';

export const COL_MIN = 32;
export const COL_MAX = 1200;

/** stored widths are used only when they are n finite numbers in range (a changed column count drops them) */
export function validColWidths(v: unknown, n: number): number[] | null {
  if (!Array.isArray(v) || v.length !== n) return null;
  if (!v.every((x) => typeof x === 'number' && Number.isFinite(x) && x >= COL_MIN && x <= COL_MAX)) return null;
  return v.map((x) => Math.round(x as number));
}

function load(key: string, n: number): number[] | null {
  try {
    return validColWidths(JSON.parse(localStorage.getItem(key) || 'null'), n);
  } catch {
    return null;
  }
}

/** a stored order is used only when it is a permutation of 0..n-1 */
export function validColOrder(v: unknown, n: number): number[] | null {
  if (!Array.isArray(v) || v.length !== n) return null;
  const seen = new Set<number>();
  for (const x of v) {
    if (typeof x !== 'number' || !Number.isInteger(x) || x < 0 || x >= n || seen.has(x)) return null;
    seen.add(x);
  }
  return v as number[];
}

/** original index `from` dropped on original index `to`: to the right goes after it, to the left before it */
export function moveColIndex(perm: number[], from: number, to: number): number[] {
  if (from === to) return perm;
  const out = perm.filter((k) => k !== from);
  const at = out.indexOf(to);
  out.splice(perm.indexOf(from) < perm.indexOf(to) ? at + 1 : at, 0, from);
  return out;
}

function loadOrder(key: string, n: number): number[] | null {
  try {
    return validColOrder(JSON.parse(localStorage.getItem(`${key}.order`) || 'null'), n);
  } catch {
    return null;
  }
}

function saveOrder(key: string, o: number[] | null): void {
  try {
    if (o) localStorage.setItem(`${key}.order`, JSON.stringify(o));
    else localStorage.removeItem(`${key}.order`);
  } catch {
    /* storage unavailable */
  }
}

function save(key: string, w: number[] | null): void {
  try {
    if (w) localStorage.setItem(key, JSON.stringify(w));
    else localStorage.removeItem(key);
  } catch {
    /* storage unavailable: the widths last for this window only */
  }
}

export interface ColWidths {
  tableRef: RefObject<HTMLTableElement>;
  /** px width per column, null = default widths */
  widths: number[] | null;
  /** sum of the widths (the table's own width), undefined = default */
  total: number | undefined;
  startDrag: (e: ReactMouseEvent, i: number) => void;
  reset: () => void;
  /** [2026-12-08] column count, shown order (original indices), whether the order was changed, move, the column dragged over */
  n: number;
  perm: number[];
  moved: boolean;
  move: (from: number, to: number) => void;
  over: number | null;
  setOver: (i: number | null) => void;
  mime: string;
}

export function useColWidths(storageKey: string, n: number): ColWidths {
  const tableRef = useRef<HTMLTableElement>(null);
  const [widths, setWidths] = useState<number[] | null>(() => load(storageKey, n));
  const [order, setOrder] = useState<number[] | null>(() => loadOrder(storageKey, n));
  const [over, setOver] = useState<number | null>(null);
  const perm = order || Array.from({ length: n }, (_, i) => i);
  const permRef = useRef(perm);
  permRef.current = perm;
  const cur = useRef(widths);
  cur.current = widths;
  const stop = useRef<(() => void) | null>(null);
  useEffect(() => () => stop.current?.(), []);

  const startDrag = useCallback(
    (e: ReactMouseEvent, i: number) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      let base = cur.current;
      if (!base) {
        const ths = tableRef.current ? Array.from(tableRef.current.querySelectorAll('thead th')) : [];
        if (ths.length !== n) return;
        // the header cells are in the shown order: store them per original column
        const shown = ths.map((t) => Math.max(COL_MIN, Math.round((t as HTMLElement).offsetWidth)));
        base = new Array(n).fill(COL_MIN);
        permRef.current.forEach((orig, j) => (base![orig] = shown[j]));
      }
      const from = base;
      const x0 = e.clientX;
      const prevCursor = document.body.style.cursor;
      document.body.style.cursor = 'col-resize';
      let moved = false;
      const move = (ev: MouseEvent) => {
        const next = from.slice();
        next[i] = Math.round(Math.min(COL_MAX, Math.max(COL_MIN, from[i] + ev.clientX - x0)));
        moved = true;
        cur.current = next;
        setWidths(next);
      };
      // the click that ends a drag must not reach the header (it would change the sort order)
      const eatClick = (ev: MouseEvent) => {
        ev.stopPropagation();
        ev.preventDefault();
      };
      const up = () => {
        stop.current?.();
        if (moved) {
          save(storageKey, cur.current);
          window.addEventListener('click', eatClick, true);
          setTimeout(() => window.removeEventListener('click', eatClick, true), 0);
        }
      };
      stop.current = () => {
        window.removeEventListener('mousemove', move);
        window.removeEventListener('mouseup', up);
        document.body.style.cursor = prevCursor;
        stop.current = null;
      };
      window.addEventListener('mousemove', move);
      window.addEventListener('mouseup', up);
    },
    [n, storageKey],
  );

  const reset = useCallback(() => {
    cur.current = null;
    setWidths(null);
    save(storageKey, null);
    setOrder(null);
    saveOrder(storageKey, null);
  }, [storageKey]);

  const move = useCallback(
    (from: number, to: number) => {
      const next = moveColIndex(permRef.current, from, to);
      const plain = next.every((k, i) => k === i);
      setOrder(plain ? null : next);
      saveOrder(storageKey, plain ? null : next);
    },
    [storageKey],
  );

  return {
    tableRef,
    widths,
    total: widths ? widths.reduce((a, b) => a + b, 0) : undefined,
    startDrag,
    reset,
    n,
    perm,
    moved: !!order,
    move,
    over,
    setOver,
    mime: `text/x-col-${storageKey}`.toLowerCase(),   // dataTransfer types are lower case
  };
}

/** handle on the right edge of a header cell (the cell must be positioned - .grid th is sticky) */
export function ColGrip(props: { cols: ColWidths; i: number }) {
  return (
    <span
      className="col-grip"
      title="끌어서 열 너비 조절 · 두 번 누르면 기본 너비 · 순서로 (머리글을 끌면 열 이동)"
      onMouseDown={(e) => props.cols.startDrag(e, props.i)}
      draggable={false}
      onDragStart={(e) => (e.preventDefault(), e.stopPropagation())}
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => {
        e.stopPropagation();
        props.cols.reset();
      }}
    />
  );
}

/** props of a <table> whose columns size themselves until one is dragged: then fixed layout at the stored widths */
export function colTable(cols: ColWidths, className: string): { ref: RefObject<HTMLTableElement>; className: string; style: CSSProperties | undefined } {
  return { ref: cols.tableRef, className: cols.widths ? `${className} cols-fixed` : className, style: cols.total ? { width: cols.total } : undefined };
}

/** first child of such a table */
export function ColGroup(props: { cols: ColWidths }) {
  if (!props.cols.widths) return null;
  return (
    <colgroup>
      {props.cols.perm.map((i) => (
        <col key={i} style={{ width: props.cols.widths![i] }} />
      ))}
    </colgroup>
  );
}

/** "열 너비 초기화" line above a table, only while its widths were changed */
export function ColReset(props: { cols: ColWidths }) {
  if (!props.cols.widths && !props.cols.moved) return null;
  return (
    <div className="col-reset">
      <button type="button" className="chip link" onClick={props.cols.reset} title="이 표의 모든 열을 기본 너비 · 순서로 되돌립니다">
        열 초기화
      </button>
    </div>
  );
}

/** the cells of a row: fragments (a helper returning <><td/><td/></>) are opened, empty slots dropped */
function flatCells(children: ReactNode): ReactNode[] {
  const out: ReactNode[] = [];
  Children.toArray(children).forEach((c) => {
    if (isValidElement(c) && c.type === Fragment) {
      flatCells((c.props as { children?: ReactNode }).children).forEach((x, j) => out.push(isValidElement(x) ? cloneElement(x, { key: `${String(c.key)}.${j}` }) : x));
    } else out.push(c);
  });
  return out;
}

/** [2026-12-08] a table row whose cells follow the table's column order. `head`: the header row - its cells can be dragged onto
 *  each other to move a column (a click still sorts). A row whose cell count differs from the table's (colSpan rows) stays as written */
export function ColTr({ cols, head, children, ...rest }: { cols: ColWidths; head?: boolean; children?: ReactNode } & HTMLAttributes<HTMLTableRowElement>) {
  const cells = flatCells(children);
  if (cells.length !== cols.n) return <tr {...rest}>{children}</tr>;
  const out = cols.perm.map((i) => {
    const c = cells[i];
    if (!head || !isValidElement(c)) return c;
    const el = c as ReactElement<HTMLAttributes<HTMLElement>>;
    return cloneElement(el, {
      draggable: true,
      className: `${el.props.className || ''} col-move${cols.over === i ? ' col-drop' : ''}`.trim(),
      onDragStart: (e) => {
        e.dataTransfer.setData(cols.mime, String(i));
        e.dataTransfer.effectAllowed = 'move';
      },
      onDragOver: (e) => {
        if (!e.dataTransfer.types.includes(cols.mime)) return;
        e.preventDefault();
        if (cols.over !== i) cols.setOver(i);
      },
      onDragLeave: () => cols.over === i && cols.setOver(null),
      onDrop: (e) => {
        if (!e.dataTransfer.types.includes(cols.mime)) return;
        e.preventDefault();
        cols.setOver(null);
        const from = Number(e.dataTransfer.getData(cols.mime));
        if (Number.isInteger(from) && from >= 0 && from < cols.n) cols.move(from, i);
      },
      onDragEnd: () => cols.setOver(null),
    });
  });
  return <tr {...rest}>{out}</tr>;
}
