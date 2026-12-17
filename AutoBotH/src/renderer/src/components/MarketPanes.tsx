// Update log
// - [2026-12-18] type=feat owner=copilot (user 2026-12-18) 투자자 row follows the bar unit: tick / minute bars draw the newest day's
//   running net buying by bar (외국계 순매수 + 외국인 / 기관 추정가집계, solid) and each day's 일합계 net buying (개인 / 외국인 / 기관,
//   dashed); D / W / M / Y keep the period sums of gross buy / sell. Every row keeps its name / values in a header strip at the top
//   left above its plot (two lines for the investor row)
import type { ReactElement } from 'react';
import { dayNets, flowMap, intraAt, periodKey, type ContextData, type IntraFlow, type PaneProps } from '../../../shared/chartContext';

const colors = ['#238fe1','#149c88','#9670e3'];
const GLOBAL_COLOR = '#e08a1e';
const groups = ['개인','외국인','기관'];
const fmt = (n:number|null|undefined, d=0) => n==null ? '—' : n.toLocaleString('ko-KR',{minimumFractionDigits:d,maximumFractionDigits:d});
const sfmt = (n:number|null|undefined) => n==null ? '—' : (n>0?'+':'')+fmt(n);
const KST = 9*3600000;
const kstDay = (t:number) => Math.floor((t+KST)/86400000);
const hmsAt = (t:number) => new Date(t+KST).toISOString().slice(11,19).replace(/:/g,'');
/** header strip of the investor row: two text lines, the plot starts below it */
const HEAD = 31;

export function MarketPanes({slots,cursor,kind,n,left,width,top,height,data,code}:PaneProps & {data:ContextData}) {
  const intra = kind==='min'||kind==='tick';
  const row = height/4;
  const fontSize = Math.min(11, Math.max(8,width/65));
  const times = slots.map(s=>periodKey(s.b.t,kind,n));
  const at = cursor ?? slots[slots.length-1]?.b.t;
  const flowKind = intra?'day':kind;
  const totals = flowMap(data.flows,kind);
  const selected = totals.get(periodKey(at,flowKind));
  const days = slots.map(s=>periodKey(s.b.t,flowKind));
  const flowLines = Array.from({length:6},(_,i)=>days.map(day=>totals.get(day)?.[i]));
  const numbers = flowLines.flat().filter((v):v is number=>v!=null);
  const max = Math.max(1,...numbers);
  const label = (s:string, y=13) => <text x={left+5} y={y} fontSize="11" fill="currentColor" fontWeight="600">{s}</text>;
  const axis = (s:string,y:number) => <text x={left+width+3} y={y} className="pc-axis" fontSize="10">{s}</text>;
  const frame = <rect x={left} y={3} width={width} height={row-4} stroke="currentColor" strokeOpacity=".14" fill="none"/>;
  function trace(values:(number|undefined|null)[], y:(v:number)=>number, color:string, dashed=false) {
    let path = '', prev=false;
    values.forEach((v,i)=>{
      if(v==null){prev=false;return;}
      const x=slots[i].x;
      path+=(prev?'L':'M')+x+','+y(v);
      if(!prev) path+='h0.6';
      prev=true;
    });
    return <path d={path} fill="none" stroke={color} strokeWidth="1.35" strokeDasharray={dashed?'4 2':undefined}/>;
  }
  return <g pointerEvents="none" transform={'translate(0 '+top+')'}>
    {['코스피','코스닥','나스닥100 선물'].map((name,j)=>{
      const prices = new Map<number,number>();
      for(const p of data.series[j]??[]) if(p.c>0) prices.set(periodKey(p.t,kind,n),p.c);
      const values=times.map(t=>prices.get(t));
      const valid=values.filter((v):v is number=>v!=null);
      const high=Math.max(...valid), low=Math.min(...valid);
      const y=(v:number)=>high===low?row*.62:row-5-(v-low)/(high-low)*Math.max(2,row-23);
      const message=data.errors[j] || (!valid.length?'표시 구간 자료 없음':'');
      return <g key={name} transform={'translate(0 '+j*row+')'}>
        {frame}
        {label(name+'   '+fmt(prices.get(periodKey(at,kind,n)),2)+(j===2&&intra?'   약 10분 지연':'')+'   '+message)}
        {!!valid.length && <>
          {trace(values,y,colors[j])}
          {axis(fmt(high,2),14)}
          {row>34 && axis(fmt(low,2),row-4)}
        </>}
      </g>;
    })}
    <g transform={'translate(0 '+3*row+')'}>
      {frame}
      {intra ? <IntraFlows {...{slots,at,kind,n,left,width,row,fontSize,code,data,label,axis,trace}}/> : <>
        {label(code+' 투자자 매매 · 주   '+({day:'일',week:'주',month:'월',year:'년'} as Record<string,string>)[kind]+'봉 합계   '+(data.errors[3] || (!numbers.length?'자료 없음':'')))}
        {groups.map((group,i)=><g key={group}>
          <text x={left+5+i*width/3} y={26} fill={colors[i]} fontSize={fontSize}>{group} {width>600?'매수 ':''}{fmt(selected?.[2*i])} / {width>600?'매도 ':''}{fmt(selected?.[2*i+1])}</text>
          {trace(flowLines[2*i],v=>row-4-v/max*Math.max(1,row-HEAD-4),colors[i])}
          {trace(flowLines[2*i+1],v=>row-4-v/max*Math.max(1,row-HEAD-4),colors[i],true)}
        </g>)}
        {axis('실선 매수',14)}{axis('점선 매도',29)}
      </>}
    </g>
  </g>;
}

type Trace = (values:(number|undefined|null)[], y:(v:number)=>number, color:string, dashed?:boolean) => ReactElement;

/** tick / minute bars: the newest day's running net buying by bar end + every day's 일합계 net buying */
function IntraFlows({slots,at,kind,n,left,width,row,fontSize,code,data,label,axis,trace}:{
  slots:PaneProps['slots']; at:number|undefined; kind:PaneProps['kind']; n:number; left:number; width:number; row:number; fontSize:number;
  code:string; data:ContextData; label:(s:string,y?:number)=>ReactElement; axis:(s:string,y:number)=>ReactElement; trace:Trace;
}) {
  const rows:IntraFlow[] = data.intraday ?? [];
  const nets = dayNets(data.flows);
  const lastDay = slots.length ? kstDay(slots[slots.length-1].b.t) : NaN;
  const span = kind==='tick' ? 0 : Math.max(1,n)*60000;
  /** running totals as of the end of the bar that starts at t (only the newest day has them) */
  const live = (t:number) => {
    if (!rows.length || kstDay(t)!==lastDay) return undefined;
    const hms = hmsAt(span ? t+span-1000 : t);
    return {global:intraAt(rows,hms,'global'), foreign:intraAt(rows,hms,'foreign'), institution:intraAt(rows,hms,'institution')};
  };
  const lv = slots.map(s=>live(s.b.t));
  const dv = slots.map(s=>nets.get(kstDay(s.b.t)));
  const solid = [lv.map(v=>v?.global), lv.map(v=>v?.foreign), lv.map(v=>v?.institution)];
  const dashed = [0,1,2].map(i=>dv.map(v=>v?.[i]));
  const all = [...solid,...dashed].flat().filter((v):v is number=>v!=null);
  const maxAbs = Math.max(1,...all.map(Math.abs));
  const y0 = HEAD+2, y1 = row-4, mid = (y0+y1)/2, half = Math.max(1,(y1-y0)/2);
  const y = (v:number) => mid - v/maxAbs*half;
  const cur = at==null ? undefined : (slots.find(s=>s.b.t===at)?.b.t ?? at);
  const curLive = cur==null ? undefined : live(cur);
  const curNet = cur==null ? undefined : nets.get(kstDay(cur));
  const wide = width>620;
  const stamp = cur==null ? '' : new Date(cur+KST).toISOString().slice(5,10);
  const hm = cur==null ? '' : new Date(cur+KST).toISOString().slice(11,16);
  const unit = kind==='tick' ? '틱' : n+'분';
  const err = data.errors[3] || (!all.length ? '자료 없음' : '');
  const parts: {text:string; color?:string}[] = [];
  if (curLive && (curLive.global!=null || curLive.foreign!=null || curLive.institution!=null)) {
    parts.push({text:hm+' 장중'});
    parts.push({text:(wide?'외국계 ':'외계 ')+sfmt(curLive.global), color:GLOBAL_COLOR});
    parts.push({text:(wide?'외국인(추정) ':'외인 ')+sfmt(curLive.foreign), color:colors[1]});
    parts.push({text:(wide?'기관(추정) ':'기관 ')+sfmt(curLive.institution), color:colors[2]});
  }
  if (curNet) {
    parts.push({text:stamp+' 일합계'});
    groups.forEach((g,i)=>parts.push({text:g+' '+sfmt(curNet[i]), color:colors[i]}));
  }
  return <>
    {label(code+' 투자자 순매수 · 주 · '+unit+'봉 연동   '+(wide?'실선 장중 누적(외국계·추정가집계)  점선 일합계   ':'')+err)}
    <text x={left+5} y={26} fontSize={fontSize} fill="currentColor">
      {parts.length ? parts.map((p,k)=><tspan key={k} dx={k?8:0} fill={p.color}>{p.text}</tspan>) : <tspan>{err||'—'}</tspan>}
    </text>
    {all.length>0 && <>
      <line x1={left} x2={left+width} y1={mid} y2={mid} stroke="currentColor" strokeOpacity=".25" strokeDasharray="2 3"/>
      {dashed.map((v,i)=><g key={'d'+i}>{trace(v,y,colors[i],true)}</g>)}
      {trace(solid[0],y,GLOBAL_COLOR)}
      {trace(solid[1],y,colors[1])}
      {trace(solid[2],y,colors[2])}
      {axis('+'+fmt(maxAbs),y0+9)}
      {axis('0',mid+3)}
      {row>60 && axis('-'+fmt(maxAbs),y1)}
    </>}
  </>;
}
