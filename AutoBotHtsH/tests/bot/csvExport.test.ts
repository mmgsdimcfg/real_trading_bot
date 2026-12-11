/*
 * Update log
 * - [2026-12-12] type=test - Unit tests for shared/csvExport (#10)
 */

import { describe, expect, it } from 'vitest';
import { csvCell, fillsRowsCsv, positionsRowsCsv, tradesRowsCsv } from '../../src/bot/shared/csvExport';
import { kstToEpoch } from '../../src/bot/shared/time';

describe('csvExport', () => {
  it('neutralizes formula prefixes while keeping signed numeric values plain', () => {
    expect(csvCell('=SUM(A1:A2)')).toBe("'=SUM(A1:A2)");
    expect(csvCell('@cmd')).toBe("'@cmd");
    expect(csvCell('+CMD()')).toBe("'+CMD()");
    expect(csvCell(-12500)).toBe('-12500');
    expect(csvCell('-12500')).toBe('-12500');
    expect(csvCell('삼성,전자')).toBe('"삼성,전자"');
  });

  it('formats trades, positions, and fills CSV with UTF-8 BOM', () => {
    const tCsv = tradesRowsCsv(
      [{ code: '005930', name: '삼성전자', side: 'SELL', ts: kstToEpoch('2026-12-12', '09:30:00'), price: 72000, qty: 10, buyPrice: 70000, pnlKrw: 18500, pnlPct: 2.64, reason: '익절', raw: '' }],
      true,
    );
    expect(tCsv.startsWith('\uFEFF시각,종목코드,종목명')).toBe(true);
    expect(tCsv).toContain('005930,삼성전자,매도,규칙 매매,72000,10,70000,18500,2.64,익절');

    const pCsv = positionsRowsCsv([{ code: '005930', name: '삼성전자', origin: '봇', buyPrice: 70000, qty: 5, price: 71000, krw: 5000, pct: 1.43 }], false);
    expect(pCsv).toContain('005930,삼성전자,봇,,70000,5,71000,5000,1.43');

    const fCsv = fillsRowsCsv([{ time: '093012', code: '005930', name: '삼성전자', side: 'buy', price: 70000, qty: 5, amount: 350000, ordPrice: 70000, ordQty: 5 }]);
    expect(fCsv).toContain('09:30:12,005930,삼성전자,매수,70000,5,350000,70000,5');
  });
});
