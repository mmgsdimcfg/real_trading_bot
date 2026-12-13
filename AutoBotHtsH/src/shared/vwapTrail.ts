export interface ObvCheck {
  bar?: string;
  peak?: number;
  activatedAt?: string;
  signalAt?: string;
  ready: boolean;
  ma5Ok: boolean;
  prevClose?: number;
  prevMa5?: number;
  close?: number;
  ma5?: number;
  macdOk: boolean;
  hist: (number | undefined)[];
  obvOk: boolean;
  obv?: number;
  obvLow?: number;
}

export interface VwapTrailPosition {
  entry?: number;
  entryAt: string;
  excluded: boolean;
  carried: boolean;
  check?: ObvCheck;
  exit?: { at: string; price?: number; reason?: string };
}

export interface VwapTrailResponse {
  ok: boolean;
  position: VwapTrailPosition | null;
  error?: string;
}

const num = (v: unknown): number | undefined => typeof v === 'number' && Number.isFinite(v) ? v : undefined;
const str = (v: unknown): string | undefined => typeof v === 'string' && v ? v : undefined;

/** Select the last position in the selected day's VWAP ledger for this symbol. */
export function parseVwapTrail(log: string, code: string): VwapTrailPosition | null {
  let position: VwapTrailPosition | null = null;
  for (const line of log.split('\n')) {
    let r: Record<string, unknown>;
    try {
      const row: unknown = JSON.parse(line);
      if (!row || typeof row !== 'object') continue;
      r = row as Record<string, unknown>;
    } catch {
      continue;
    }
    if (r.code !== code) continue;
    const at = str(r.ts);
    if ((r.event === 'ENTRY' || r.event === 'CARRY') && at) {
      position = {
        entry: num(r.entry), entryAt: at, carried: r.event === 'CARRY',
        excluded: r.nxt === true || (typeof r.session === 'string' && r.session !== 'regular'),
      };
    } else if (r.event === 'VWAP_OBV_CHECK' && position && !position.excluded && !position.exit && r.entry_ts === position.entryAt) {
      position.check = {
        bar: str(r.bar), peak: num(r.peak), activatedAt: str(r.activated_at), signalAt: str(r.signal_at),
        ready: r.ready === true, ma5Ok: r.ma5_ok === true,
        prevClose: num(r.prev_close), prevMa5: num(r.prev_ma5), close: num(r.close), ma5: num(r.ma5),
        macdOk: r.macd_ok === true, hist: Array.from({ length: 3 }, (_, i) => num(Array.isArray(r.hist) ? r.hist[i] : undefined)),
        obvOk: r.obv_ok === true, obv: num(r.obv), obvLow: num(r.obv_low),
      };
    } else if (r.event === 'EXIT' && position && !position.exit && at) {
      position.exit = { at, price: num(r.exit), reason: str(r.reason) };
    } else if (r.event === 'CARRIED' && position && !position.exit) {
      position.carried = true;
    }
  }
  return position;
}

export function vwapTrailStatus(position: VwapTrailPosition | null): string {
  if (!position) return '데이터 부족';
  if (position.excluded || position.carried && !position.exit) return '적용 대상 아님';
  if (position.exit) return '청산 완료';
  if (position.check?.signalAt) return '청산 신호 확정';
  if (!position.check) return '데이터 부족';
  if (!position.check.ready) return '데이터 부족';
  return position.check.activatedAt ? '활성' : '대기';
}
