import { useStore } from '../store';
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

/** [2026-11-30] `only`: list only the symbols it accepts (the timeline's method tab = that method's targets); the selected one stays */
export function SymbolPicker({ allowAll = true, only }: { allowAll?: boolean; only?: (code: string) => boolean }) {
  const snap = useStore((s) => s.snapshot);
  const selected = useStore((s) => s.selected);
  const select = useStore((s) => s.select);
  const quotes = useStore((s) => s.quotes);
  return (
    <select className={`picker ${selected ? dirClass(quotes[selected]) : ''}`.trim()} value={selected || ''} onChange={(e) => select(e.target.value || null)}>
      {allowAll && <option value="" className="flat">전체 종목 (깔때기)</option>}
      {!allowAll && <option value="" className="flat">종목 선택…</option>}
      {snap?.symbols.filter((s) => !only || only(s.code) || s.code === selected).map((s) => (
        <option key={s.code} value={s.code} className={dirClass(quotes[s.code]) || 'flat'}>
          {s.position ? '● ' : ''}
          {s.code} {s.name}
          {s.nxt ? ' [NXT]' : ''}
          {quotes[s.code] ? `  ${quoteLine(quotes[s.code])}` : ''}
        </option>
      ))}
    </select>
  );
}
