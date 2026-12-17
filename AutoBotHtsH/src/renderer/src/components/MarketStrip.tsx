import { useState } from 'react';
import { pointsOf, kst, type Point, type Flows } from '../../../shared/chartContext';
import './MarketStrip.css';

const fmt = (v: number) => v.toLocaleString('ko-KR',{minimumFractionDigits:2, maximumFractionDigits:2});
function IndexLine({ name, bars, error, color }: { name: string; bars: Point[]; error?: string; color: string }) {
  const [cursor, hover] = useState<number | null>(null);
  const rows = pointsOf(bars);
  if (!rows.length) return <section><b>{name}</b><p>{error || '시세 없음'}</p></section>;
  const last = rows[rows.length-1];
  const first = rows[0];
  const prices = rows.map(p => p.c);
  const low = Math.min(...prices), high = Math.max(...prices);
  const x = (i: number) => rows.length === 1 ? 50 : i*100/(rows.length-1);
  const y = (v: number) => high === low ? 32 : 58-52*(v-low)/(high-low);
  const i = Math.round((cursor ?? 1)*(rows.length-1));
  const p = rows[i];
  const path = rows.map((r,j) => x(j)+','+y(r.c)).join(' ');
  return <section>
    <div><b>{name}</b><strong>{fmt(p.c)}</strong></div>
    <div className="ms-sub"><span>{kst(p.t)}</span><span title={error || '한국 시간 · 최근 최대 100개 1분봉'}>{error || (name.startsWith('나스닥') ? '1분 · 약 10분 지연' : '1분봉')}</span></div>
    <svg viewBox="0 0 100 64" preserveAspectRatio="none" aria-label={name+' 시간대별 지수'}
      onMouseLeave={() => hover(null)} onMouseMove={e => {
        const b = e.currentTarget.getBoundingClientRect();
        hover(Math.min(1,Math.max(0,(e.clientX-b.left)/b.width)));
      }}>
      <path d="M0 6H100 M0 32H100 M0 58H100" stroke="currentColor" opacity=".13" vectorEffect="non-scaling-stroke" />
      <polygon points={x(0)+',64 '+path+' '+x(rows.length-1)+',64'} fill={color} opacity=".1"/>
      <polyline points={path} fill="none" stroke={color} strokeWidth="1.65" vectorEffect="non-scaling-stroke"/>
      <line x1={x(i)} x2={x(i)} y1="0" y2="64" stroke="currentColor" opacity=".45" vectorEffect="non-scaling-stroke" />
      <ellipse cx={x(i)} cy={y(p.c)} rx="1.2" ry="3" fill={color}/>
    </svg>
    <div className="ms-sub"><span>{kst(first.t).slice(-5)}</span><span>{kst(last.t).slice(-5)}</span></div>
  </section>;
}

function TradingVolume({ flows, error }: { flows: Flows[]; error?: string }) {
  const [date, setDate] = useState('');
  const days = flows.filter(r => r.gross?.some(g => g.buy != null || g.sell != null)).sort((a,b) => b.date.localeCompare(a.date));
  const row = days.find(r => r.date === date) ?? days[0];
  const peak = Math.max(1,...(row?.gross ?? []).flatMap(g => [g.buy ?? 0,g.sell ?? 0]));
  return <section>
    <div><b>투자자별 매매 · 주</b>{row && <select aria-label="투자자 매매일" value={row.date} onChange={e => setDate(e.target.value)}>
      {days.map(d => <option key={d.date}>{d.date}</option>)}
    </select>}</div>
    {!row ? <p>{error || '매수·매도 수량 미제공'}</p> : <>
      <div className="ms-sub"><b className="ms-sell">매도</b>{error || '일별 총수량'}<b className="ms-buy">매수</b></div>
      {row.gross?.map((g,i) => <div className="ms-pair" key={i}>
        <span><i style={{width:(g.sell ?? 0)*100/peak+'%'}}/>{g.sell?.toLocaleString() ?? '—'}</span>
        <b>{['개인','외국인','기관'][i]}</b>
        <span><i style={{width:(g.buy ?? 0)*100/peak+'%'}}/>{g.buy?.toLocaleString() ?? '—'}</span>
      </div>)}
    </>}
  </section>;
}

export function MarketStrip({series, flows, errors, code}: {series: Point[][]; flows: Flows[]; errors: string[]; code:string}) {
  return <div className="ms-wrap"><div className="ms-grid">
    {['코스피','코스닥','나스닥100 선물'].map((name,i) => <IndexLine key={name} name={name} color={['#3294e8','#16aa92','#a081ed'][i]} bars={series[i] || []} error={errors[i]}/>)}
    <TradingVolume key={code} flows={flows} error={errors[3]}/>
  </div></div>;
}
