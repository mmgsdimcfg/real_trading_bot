// [2026-12-25] (user dual-basis-swing-20261225 step 2) per-method bar bases (server r001 <M>_BASIS_1M / _60T)
import { describe, expect, it } from 'vitest';
import { edgeBasisViewOf, edgeBookOf, paperPrefixOf } from '../../src/bot/shared/paper';
import { ALL_BASIS_KEYS, basisClickPlan, basisKeys, basisLabel, BASIS_DUAL_READY, parseBarBasis, type BasisState } from '../../src/bot/shared/barBasis';

const f = (effective: boolean, running: boolean | null = null, pending = false) => ({ effective, running, pending });
const st = (m1: boolean, t60: boolean): BasisState => ({ m1: f(m1), t60: f(t60) });

describe('barBasis', () => {
  it('keys per method', () => {
    expect(basisKeys('rule')).toEqual({ m1: 'RULE_BASIS_1M', t60: 'RULE_BASIS_60T' });
    expect(ALL_BASIS_KEYS).toHaveLength(8);
    expect(BASIS_DUAL_READY).toEqual(['edge']);   // [2026-12-25] step 3
  });

  it('parses r016 get values; an older server without the keys = null', () => {
    const data = {
      values: {
        RULE_BASIS_1M: { effective: false, running: true, pending: true },
        RULE_BASIS_60T: { effective: true, running: false, pending: true },
        VRM_BASIS_1M: { effective: false, running: null, pending: false },
        VRM_BASIS_60T: { effective: true, running: null, pending: false },
        EDGE_BASIS_1M: { effective: 'x' },
      },
    };
    const p = parseBarBasis(data)!;
    expect(Object.keys(p).sort()).toEqual(['rule', 'vrm']);
    expect(p.rule).toEqual({ m1: f(false, true, true), t60: f(true, false, true) });
    expect(parseBarBasis({ values: {} })).toBeNull();
    expect(parseBarBasis(null)).toBeNull();
  });

  it('labels', () => {
    const s: BasisState = { m1: f(false, true), t60: f(true, false) };
    expect(basisLabel(s, 'effective')).toBe('60틱봉');
    expect(basisLabel(s, 'running')).toBe('1분봉');
    expect(basisLabel(st(true, true), 'effective')).toBe('1분봉 + 60틱봉');
    expect(basisLabel(st(true, false), 'running')).toBeNull();
  });

  it('the only basis cannot be unchecked (the method switch turns a method off)', () => {
    const p = basisClickPlan('rule', st(false, true), 't60');
    expect('refuse' in p && p.refuse).toContain('자동매매 스위치');
  });

  it('before the dual runners a click on the other basis switches the basis', () => {
    const p = basisClickPlan('vwap', st(false, true), 'm1');
    expect('set' in p && p.set).toEqual({ VWAP_BASIS_1M: true, VWAP_BASIS_60T: false });
    expect('confirm' in p && p.confirm).toContain('4단계');
    expect('confirm' in p && p.confirm).toContain('실전 매수 판정');
    // [2026-12-25] Edge AI is dual ready since step 3 (see the next test)
  });

  it('Edge AI (dual ready since step 3): the other basis is added, not switched', () => {
    const p = basisClickPlan('edge', st(false, true), 'm1');
    expect('set' in p && p.set).toEqual({ EDGE_BASIS_1M: true, EDGE_BASIS_60T: true });
    expect('confirm' in p && p.confirm).toContain('60틱봉 와 함께');
  });

  it('paper book prefixes: the 1-minute Edge AI book', () => {
    expect(paperPrefixOf('edge')).toBe('edge_only');
    expect(paperPrefixOf('edge_1m')).toBe('edge_only_1m');
    expect(paperPrefixOf('vwap')).toBe('vwap_paper');
    expect(paperPrefixOf('vrm')).toBe('vrm_paper');
    expect(paperPrefixOf('x')).toBe('edge_only');
    expect([edgeBookOf('60t'), edgeBookOf('1m'), edgeBasisViewOf('1m'), edgeBasisViewOf(null)]).toEqual(['edge', 'edge_1m', '1m', '60t']);
  });

  it('with both on, unchecking one keeps the other', () => {
    const p = basisClickPlan('vrm', st(true, true), 'm1');
    expect('set' in p && p.set).toEqual({ VRM_BASIS_1M: false, VRM_BASIS_60T: true });
  });
});
