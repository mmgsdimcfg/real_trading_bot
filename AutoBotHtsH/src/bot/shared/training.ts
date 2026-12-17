export type EdgeRole = 'gate' | 'trade';

export function parseTraining(text: string, id: string) {
  // Python's json writer allows non-finite statistics for empty selections.
  const m = JSON.parse(text.replace(/"(?:\\.|[^"\\])*"|-?Infinity|NaN/g, v => v.startsWith('"') ? v : 'null'));
  const p = m?.promotion;
  if (m?.model_id !== id || !p?.base || !p.kept) throw new Error('학습 기록 형식 오류');
  const num = (v: unknown) => typeof v === 'number' && Number.isFinite(v) ? v : null;
  const stats = (s: any) => ({
    n: num(s.n), win: num(s.win_rate), net: num(s.mean_net), pf: num(s.pf)
  });
  const a = m.args ?? {}, c = p.checks ?? {};
  const reasons: string[] = [];
  if (m.no_trade_reason === 'exit_search_unvalidated') reasons.push('청산 조건 검증 실패');
  else if (m.no_trade) reasons.push('매수 기준 없음');
  if (m.promoted === false) {
    if (p.kept.n < a.min_kept) reasons.push('선별 표본 부족');
    if (num(c.uplift_mean_net) !== null && c.uplift_mean_net < a.min_uplift) reasons.push('순수익 개선 미달');
    if (num(c.uplift_win_rate) !== null && c.uplift_win_rate <= 0) reasons.push('승률 개선 없음');
    if (num(c.fold_improved_ratio) !== null && c.fold_improved_ratio < a.min_fold_ratio) reasons.push('개선 구간 부족');
    if (a.require_positive && num(c.kept_mean_net_lcb95) !== null && c.kept_mean_net_lcb95 <= 0) reasons.push('수익 하한 0 이하');
  }
  return {
    id, events: num(m.n_events), range: String(m.date_range ?? '—'), auc: num(p.auc_oos),
    base: stats(p.base), kept: stats(p.kept), tp: num(m.label?.tp), sl: num(m.label?.sl),
    status: m.no_trade ? '매수 차단' : m.promoted === true ? '승인' : m.promoted === false ? '미승인' : '미상',
    reason: reasons.join(' · ')
  };
}

export type TrainingRow = ReturnType<typeof parseTraining>;
export type TrainingResult = { rows: TrainingRow[]; skipped: number; error?: string };
