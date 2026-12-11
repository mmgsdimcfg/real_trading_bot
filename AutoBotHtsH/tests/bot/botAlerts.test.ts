/*
 * Update log
 * - [2026-12-12] type=test - Unit tests for shared/botAlerts (#3)
 */

import { describe, expect, it } from 'vitest';
import {
  DEFAULT_BOT_ALERT_CONFIG,
  detectBotStatusAlerts,
  detectSnapshotAlerts,
  formatBotAlertKakao,
  normalizeBotAlertConfig,
  scrubBotAlertText,
} from '../../src/bot/shared/botAlerts';
import type { ControlState, R016Status } from '../../src/bot/shared/control';
import type { Snapshot } from '../../src/bot/shared/types';

function makeControl(running: boolean, overrides: Partial<ControlState> = {}): ControlState {
  const status: R016Status = {
    generated_at: '2026-12-12T09:10:00',
    service: { available: true, main_pid: 4321 },
    running,
    external_r003: [],
    env: {},
    dry_run: false,
    risk_profile: 'neutral',
    override_count: 0,
    override_errors: [],
    pending: {},
    pending_restart: false,
  };
  return { status, busy: null, ...overrides };
}

function makeSnap(partial: Partial<Snapshot> = {}): Snapshot {
  return {
    date: '20261212',
    generatedAt: Date.now(),
    symbols: [],
    buyStats: {},
    sellStats: {},
    trades: [],
    unknown: [],
    warnings: 0,
    lines: 0,
    files: [],
    ...partial,
  };
}

describe('botAlerts config and scrubbing', () => {
  it('defaults to opt-in disabled and normalizes partial inputs', () => {
    const def = normalizeBotAlertConfig(undefined);
    expect(def).toEqual(DEFAULT_BOT_ALERT_CONFIG);
    expect(def.enabled).toBe(false);

    const partial = normalizeBotAlertConfig({ enabled: true, kakao: true, kinds: { orderFail: false } });
    expect(partial.enabled).toBe(true);
    expect(partial.kakao).toBe(true);
    expect(partial.popup).toBe(true);
    expect(partial.kinds.orderFail).toBe(false);
    expect(partial.kinds.botStop).toBe(true);
  });

  it('scrubs account numbers, bearer tokens, and keys while keeping stock codes and KRW amounts', () => {
    const raw = '계좌 50123456-01 appkey=PSabcdef1234567890 Bearer tok12345 005930 매수 150,000원 12345678';
    const clean = scrubBotAlertText(raw);
    expect(clean).not.toContain('50123456-01');
    expect(clean).not.toContain('PSabcdef1234567890');
    expect(clean).not.toContain('tok12345');
    expect(clean).not.toContain('12345678');
    expect(clean).toContain('005930');
    expect(clean).toContain('150,000원');
  });

  it('formats Kakao alert within 200 characters', () => {
    const msg = formatBotAlertKakao({
      id: '1',
      key: 'k1',
      kind: 'tradeFill',
      at: 1,
      title: '삼성전자 매수 체결',
      detail: `${'가나다라마바사 '.repeat(40)} 50123456-01`,
      severity: 'info',
    });
    expect(msg.length).toBeLessThanOrEqual(200);
    expect(msg.endsWith('…')).toBe(true);
    expect(msg).not.toContain('50123456-01');
  });
});

describe('detectBotStatusAlerts', () => {
  it('fires only when transitioning from running true to false', () => {
    expect(detectBotStatusAlerts(null, makeControl(false), 1000)).toEqual([]);
    expect(detectBotStatusAlerts(makeControl(false), makeControl(true), 2000)).toEqual([]);

    const crashAlerts = detectBotStatusAlerts(makeControl(true), makeControl(false), 50_000);
    expect(crashAlerts).toHaveLength(1);
    expect(crashAlerts[0].kind).toBe('botStop');
    expect(crashAlerts[0].severity).toBe('error');

    const manualAlerts = detectBotStatusAlerts(
      makeControl(true),
      makeControl(false, { lastAction: { verb: 'stop', ok: true, message: 'stopped', at: 55_000 } }),
      60_000,
    );
    expect(manualAlerts).toHaveLength(1);
    expect(manualAlerts[0].severity).toBe('warn');
  });
});

describe('detectSnapshotAlerts', () => {
  it('ignores initial fills on null prev or date change and alerts on new live fills & failures', () => {
    const trade1 = { code: '005930', name: '삼성전자', side: 'BUY' as const, ts: 1000, price: 70000, qty: 10, reason: '규칙 매수', raw: '' };
    const trade2 = { code: '000660', name: 'SK하이닉스', side: 'SELL' as const, ts: 2000, price: 200000, qty: 5, reason: '익절', pnlKrw: 25000, raw: '' };
    const paperTrade = { ...trade2, code: '035420', paper: true };

    expect(detectSnapshotAlerts(null, makeSnap({ trades: [trade1] }))).toEqual([]);

    const prev = makeSnap({ trades: [trade1] });
    const next = makeSnap({
      trades: [trade1, trade2, paperTrade],
      symbols: [
        {
          code: '005930',
          name: '삼성전자',
          watch: 'active',
          furthestOrderToday: 0,
          blockCounts: {},
          sellCounts: {},
          realizedKrw: 0,
          evalCount: 1,
          lastOrder: { id: 1, ts: 2500, code: '005930', side: 'buy', tag: 'ORDER', condKey: 'ORDER', result: 'fail', reason: '주문거부 50123456-01', raw: 'fail raw' },
        },
      ],
    });
    const evs = detectSnapshotAlerts(prev, next, { lossEnabled: true, lossLimitKrw: 100_000, now: 3000 });
    expect(evs.map((e) => e.kind)).toEqual(['tradeFill', 'orderFail']);
    expect(evs[0].title).toContain('SK하이닉스');
    expect(evs[1].detail).not.toContain('50123456-01');
  });

  it('alerts on daily loss 85% and 100% thresholds', () => {
    const warnSnap = makeSnap({
      trades: [{ code: '005930', name: '삼성전자', side: 'SELL', ts: 1000, price: 70000, qty: 10, reason: '손절', pnlKrw: -90_000, raw: '' }],
    });
    const ev85 = detectSnapshotAlerts(warnSnap, warnSnap, { lossEnabled: true, lossLimitKrw: 100_000, now: 1000 });
    expect(ev85).toHaveLength(1);
    expect(ev85[0].kind).toBe('dailyLossWarn');
    expect(ev85[0].severity).toBe('warn');

    const hitSnap = makeSnap({
      trades: [{ code: '005930', name: '삼성전자', side: 'SELL', ts: 2000, price: 70000, qty: 10, reason: '손절', pnlKrw: -110_000, raw: '' }],
    });
    const ev100 = detectSnapshotAlerts(hitSnap, hitSnap, { lossEnabled: true, lossLimitKrw: 100_000, now: 2000 });
    expect(ev100).toHaveLength(1);
    expect(ev100[0].severity).toBe('error');
  });
});
