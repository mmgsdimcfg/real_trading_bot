import { useEffect, useRef, useState } from 'react';
import type { EdgeRole, TrainingResult, TrainingRow } from '../../../shared/training';
import './training.css';

function fmt(n: number | null, digits = 0, unit = '') {
  return n == null ? '—' : n.toLocaleString('ko-KR', { minimumFractionDigits: digits, maximumFractionDigits: digits }) + unit;
}
function metrics(s: TrainingRow['kept']) {
  return <>
    <td>{fmt(s.win == null ? null : s.win * 100, 2, '%')}</td>
    <td>{fmt(s.net, 4, '%')}</td>
    <td>{fmt(s.pf, 3)}</td>
  </>;
}

export function TrainingHistory() {
  const dialog = useRef<HTMLDialogElement>(null);
  const [role, select] = useState<EdgeRole>('gate');
  const [revision, refresh] = useState(0);
  const [data, setData] = useState<TrainingResult>();
  useEffect(() => {
    if (!revision) return;
    let active = true;
    setData(undefined);
    window.api.getTrainingHistory(role).then(result => {
      if (active) setData(result);
    }).catch(() => {
      if (active) setData({ rows: [], skipped: 0, error: '이력을 불러오지 못했습니다.' });
    });
    return () => { active = false; };
  }, [role, revision]);
  const latest = data?.rows[0];
  return <>
    <button type="button" onClick={() => { dialog.current?.showModal(); refresh(v => v + 1); }}>Edge AI 학습 성과</button>
    <dialog className="training-history" ref={dialog} aria-label="Edge AI 학습 성과" onClose={() => { refresh(0); setData(undefined); }}>
      <header><strong>Edge AI 학습 성과</strong>
        <select aria-label="모델" value={role} onChange={e => select(e.target.value as EdgeRole)}>
          <option value="gate">Gate · 상승 신호 선별</option>
          <option value="trade">Trade · 순수익 예측</option>
        </select>
        <button type="button" disabled={!data} onClick={() => refresh(v => v + 1)}>새로고침</button>
        <button type="button" style={{marginLeft:'auto'}} onClick={() => dialog.current?.close()}>닫기</button>
      </header>
      <p>최근 20회 · 학습에 쓰지 않은 기간의 검증 결과입니다. 가상매매 손익과 다르며 기간·청산 조건에 따라 달라집니다.</p>
      {!data ? '불러오는 중…' : data.error || (!latest ? '표시할 학습 이력이 없습니다.' :
        <div className="training-scroll">
          <table>
            <thead><tr><th rowSpan={2}>학습 일시</th><th rowSpan={2}>전체 표본<br/>증감</th><th rowSpan={2}>AUC</th>
              <th colSpan={3}>선별 전</th><th colSpan={3}>선별 후</th><th rowSpan={2}>선별 / 검증</th><th rowSpan={2}>판정 및 사유</th></tr>
              <tr>{[0,1].map(i => <MetricsHead key={i}/>)}</tr></thead>
            <tbody>{data.rows.map((r,i) => {
              const prev = data.rows[i+1]?.events;
              const delta = prev != null && r.events != null ? r.events - prev : null;
              return <tr key={r.id}>
                <td>{r.id.replace(/(....)(..)(..)_(..)(..)(..)/, '$1-$2-$3 $4:$5:$6')}
                  <small>{r.range} · 익절 {fmt(r.tp,1,'%')} / 손절 {fmt(r.sl,1,'%')}</small></td>
                <td>{fmt(r.events)}<small>{delta && delta > 0 ? '+' : ''}{fmt(delta)}</small></td>
                <td>{fmt(r.auc,3)}</td>{metrics(r.base)}{metrics(r.kept)}
                <td>{fmt(r.kept.n)} / {fmt(r.base.n)}</td><td><b>{r.status}</b><small>{r.reason}</small></td>
              </tr>;
            })}</tbody>
          </table>
        </div>)}
      {!!data?.skipped && <p>읽지 못한 기록 {data.skipped}건 제외</p>}
      <p>증감은 직전 표시 기록 대비입니다. PF는 총이익 ÷ 총손실의 절댓값, AUC는 예측 순위의 구분력입니다. — 는 값 없음입니다.</p>
    </dialog>
  </>;
}

function MetricsHead() {
  return <><th>승률</th><th>평균 순수익률</th><th>PF</th></>;
}
