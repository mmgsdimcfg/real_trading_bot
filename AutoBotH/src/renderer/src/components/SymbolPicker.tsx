import { useStore } from '../store';
import { accountRow } from '../../../shared/accountHold';
import type { PendingSymbol } from '../pendingSymbols';
import { quoteText, type LiveQuote } from '../../../shared/liveQuote';

/** [2026-11-12] "11,650 ▲ 60 (+0.52%)" for the option text (an <option> cannot hold coloured markup) */
const quoteLine = (q: LiveQuote) => {
  const x = quoteText(q);
  return `${x.price} ${x.change} ${x.pct}`.replace(/\s+/g, ' ');
};

/** [2026-12-04] text color by the day's change (user 2026-12-04): up = var(--gain), down = var(--loss), flat / no quote = default.
 *  The whole line takes the color - an <option> cannot color only the price part */
const dirClass = (q: LiveQuote | undefined) => {
  const d = q ? quoteText(q).dir : 0;
  return d > 0 ? 'up' : d < 0 ? 'down' : '';
};

/** [2026-11-30] `only`: list only the symbols it accepts (the timeline's method tab = that method's targets); the selected one stays
 *  [2026-12-28] `pending`: target symbols listed while the day's log names none (before r003 starts) */
/** [2026-12-30] (user) the bot chart's list too: `value` / `onPick` = its own symbol (else the shared selection), `recent` = codes seen
 *  lately that are not in the day's list, `className` / `title` / `empty` = its look */
export function SymbolPicker({
  allowAll = true,
  only,
  pending,
  value,
  onPick,
  recent,
  className = '',
  title,
  empty = '종목 선택…',
}: {
  allowAll?: boolean;
  only?: (code: string) => boolean;
  pending?: PendingSymbol[];
  value?: string;
  onPick?: (code: string) => void;
  recent?: string[];
  className?: string;
  title?: string;
  empty?: string;
}) {
  const snap = useStore((s) => s.snapshot);
  const shared = useStore((s) => s.selected);
  const selected = value ?? shared;
  const select = useStore((s) => s.select);
  const quotes = useStore((s) => s.quotes);
  const listed = new Set([...(snap?.symbols || []).map((s) => s.code), ...(pending || []).map((s) => s.code)]);
  const extra = (recent || []).filter((c) => !listed.has(c));
  const shown = selected && onPick && !listed.has(selected) && !extra.includes(selected) ? '' : selected || '';
  return (
    <select
      className={`picker ${className} ${selected ? dirClass(quotes[selected]) : ''}`.replace(/ +/g, ' ').trim()}
      value={shown}
      title={title}
      onChange={(e) => (onPick ? e.target.value && onPick(e.target.value) : select(e.target.value || null))}
    >
      {allowAll && <option value="" className="flat">전체 종목 (깔때기)</option>}
      {!allowAll && <option value="" className="flat">{empty}</option>}
      {snap?.symbols.filter((s) => !only || only(s.code) || s.code === selected).map((s) => (
        <option key={s.code} value={s.code} className={dirClass(quotes[s.code]) || 'flat'}>
          {s.position || accountRow(snap, s.code) ? '● ' : ''}
          {s.code} {s.name}
          {s.nxt ? ' [NXT]' : ''}
          {quotes[s.code] ? `  ${quoteLine(quotes[s.code])}` : ''}
        </option>
      ))}
      {pending?.filter((s) => !only || only(s.code) || s.code === selected).map((s) => (
        <option key={s.code} value={s.code} className="flat">
          {`${s.code} ${s.name} (봇 시작 전)`.replace(/ +/g, ' ')}
        </option>
      ))}
      {extra.map((c) => (
        <option key={c} value={c} className={dirClass(quotes[c]) || 'flat'}>
          {accountRow(snap, c) ? '● ' : ''}
          {`${c} ${accountRow(snap, c)?.name || ''} (최근)`.replace(/ +/g, ' ')}
          {quotes[c] ? `  ${quoteLine(quotes[c])}` : ''}
        </option>
      ))}
    </select>
  );
}
