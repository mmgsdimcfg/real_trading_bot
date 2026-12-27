import { useEffect, useMemo, useState } from 'react';
import { useStore } from './store';
import type { SymbolSummary } from '../../shared/types';
import { targetCodesOf, type MethodTargets } from '../../shared/methodUnits';

/*
 * Update log
 * - [2026-12-28] type=fix - (user 2026-12-28: 타임라인 / 봇 차트에 대상 종목이 안 보임) the symbol lists come from the day's r003 log, so
 *   before r003 starts they were empty. While the day has no symbol yet, the methods' target lists are offered instead
 */

export interface PendingSymbol {
  code: string;
  name: string;
}

/** names of the watchlist (r004) by code, kept while the app runs */
const names: Record<string, string> = {};

/** the targets to list while the day's log names no symbol; [] once it does (or the snapshot is not read yet) */
export function pendingSymbols(symbols: SymbolSummary[] | undefined, targets: MethodTargets | undefined, botRunning: boolean | null, nameBy: Record<string, string>): PendingSymbol[] {
  if (!symbols || symbols.length) return [];
  return targetCodesOf(targets, botRunning).map((code) => ({ code, name: nameBy[code] || '' }));
}

export function usePendingSymbols(targets: MethodTargets | undefined, botRunning: boolean | null): PendingSymbol[] {
  const symbols = useStore((s) => s.snapshot?.symbols);
  const [ver, setVer] = useState(0);
  const list = useMemo(() => pendingSymbols(symbols, targets, botRunning, names), [symbols, targets, botRunning, ver]);
  // the names are read once per set of codes without one (an answer without them is not asked again)
  const missing = list.filter((s) => !s.name).map((s) => s.code).join(',');
  useEffect(() => {
    if (!missing) return;
    let alive = true;
    void window.api
      .watchlistGet()
      .then((r) => {
        if (!r.ok || !r.data) return;
        for (const w of r.data.codes) if (w.name) names[w.code] = w.name;
        if (alive) setVer((v) => v + 1);
      })
      .catch(() => undefined);
    return () => {
      alive = false;
    };
  }, [missing]);
  return list;
}
