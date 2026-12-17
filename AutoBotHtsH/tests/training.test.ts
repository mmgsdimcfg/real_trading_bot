import { expect, it } from 'vitest';
import { parseTraining } from '../src/bot/shared/training';

const id = '20261217_163015';
const sample = {model_id:id, promotion:{base:{n:100}, kept:{n:10,win_rate:0.3,mean_net:-0.5},auc_oos:0.78,checks:{uplift_mean_net:-0.1}},promoted:false,args:{min_uplift:0}};
it('keeps OOS units and explains failed checks', () => {
  const r = parseTraining(JSON.stringify(sample),id);
  expect(r.kept.net).toBe(-0.5);
  expect(r.kept.win).toBe(0.3);
  expect(r.auc).toBe(0.78);
  expect(r.reason).toContain('순수익');
});
it('handles empty Python statistics and blocked trades', () => {
  const r = parseTraining(JSON.stringify({...sample,no_trade:true,no_trade_reason:'exit_search_unvalidated'}).replace('-0.5','NaN'),id);
  expect(r.kept.net).toBeNull();
  expect(r.status).toBe('매수 차단');
  expect(r.reason).toContain('청산');
});
it('rejects corrupt or mismatched runs', () => {
  expect(() => parseTraining('{',id)).toThrow();
  expect(() => parseTraining(JSON.stringify(sample),'other')).toThrow();
});
