// Update log
// - [2026-12-18] type=feat owner=copilot (user 2026-12-18: the investor row was hard to tell apart) 투자자 누적 순매수: one solid line
//   per investor from 0 at the first bar on screen (investorCum), the name and total at each line's end, the cursor bar's own net
//   buying in the header (red buy / blue sell, 만 / 억), a zero line. Replaces the gross buy / sell lines and the intraday mix of
//   solid / dashed lines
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
    return <path d={path} fill="none" stroke={color} strokeWidth="1.6" strokeDasharray={dashed?'4 2':undefined}/>;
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
      <InvestorRow {...{slots,at,kind,n,left,width,row,fontSize,code,data,label,trace}}/>
    </g>
  </g>;
}

type Trace = (values:(number|undefined|null)[], y:(v:number)=>number, color:string, dashed?:boolean) => ReactElement;

/** [2026-12-18] 12,345 -> +1.2만, 123,456,789 -> +1.2억 (shares) */
export const compactQty = (v:number|null|undefined, sign=true) => {
  if (v==null || !Number.isFinite(v)) return '—';
  const a = Math.abs(v), s = sign && v>0 ? '+' : v<0 ? '-' : '';
  if (a>=1e8) return s+(a/1e8).toFixed(a>=1e9?0:1)+'억';
  if (a>=1e4) return s+(a/1e4).toFixed(a>=1e5?0:1)+'만';
  return s+a.toLocaleString('ko-KR');
};
const SHORT = ['개인','외인','기관'];

/**
 * [2026-12-18] (user 2026-12-18: the investor row was hard to read) 투자자 누적 순매수: one line per investor (개인 / 외국인 / 기관),
 * 0 at the first bar on screen and adding each bar's net buying, so the investor who keeps buying climbs and the one who sells
 * falls; the end of each line carries its name and total. D / W / M / Y: the bar's period net (buy - sell). Tick / minute: each
 * past day adds its 일합계 at the day's last bar; the newest day follows the running 외국인 / 기관 추정가집계 by bar end (개인 has
 * no intraday figure). Header line 2: the cursor bar's own net buying (+ today's 외국계 running total on minute bars).
 */
export function investorCum(slots:PaneProps['slots'], kind:PaneProps['kind'], n:number, data:ContextData) {
  const intra = kind==='min'||kind==='tick';
  const lines:(number|undefined)[][] = [[],[],[]];
  /** the bar's own net buying (D/W/M/Y: its period; minute: the day's 일합계 or today's running estimate) */
  const own:((number|null|undefined)[]|undefined)[] = [];
  const cum = [0,0,0];
  const seen = [false,false,false];
  if (!intra) {
    const totals = flowMap(data.flows,kind);
    let prevKey:number|undefined;
    slots.forEach((s,i)=>{
      const key = periodKey(s.b.t,kind);
      const v = totals.get(key);
      const net = v ? [0,1,2].map(g=>v[2*g]==null||v[2*g+1]==null?null:v[2*g]!-v[2*g+1]!) : undefined;
      own[i] = net;
      for (let g=0; g<3; g++) {
        const x = net?.[g];
        if (x!=null && key!==prevKey) { cum[g]+=x; seen[g]=true; }
        lines[g][i] = seen[g] ? cum[g] : undefined;
      }
      prevKey = key;
    });
    return {lines, own};
  }
  const rows:IntraFlow[] = data.intraday ?? [];
  const nets = dayNets(data.flows);
  const lastDay = slots.length ? kstDay(slots[slots.length-1].b.t) : NaN;
  const span = kind==='tick' ? 0 : Math.max(1,n)*60000;
  slots.forEach((s,i)=>{
    const day = kstDay(s.b.t);
    const dayEnd = i===slots.length-1 || kstDay(slots[i+1].b.t)!==day;
    const net = nets.get(day);
    if (day===lastDay && rows.length) {
      const hms = hmsAt(span ? s.b.t+span-1000 : s.b.t);
      const live = [undefined, intraAt(rows,hms,'foreign'), intraAt(rows,hms,'institution')];
      own[i] = live;
      for (let g=0; g<3; g++) {
        const x = live[g];
        if (x!=null) seen[g]=true;
        lines[g][i] = seen[g] ? cum[g]+(x??0) : undefined;
      }
      return;
    }
    own[i] = net;
    for (let g=0; g<3; g++) {
      const x = net?.[g];
      if (dayEnd && x!=null) { cum[g]+=x; seen[g]=true; }
      lines[g][i] = seen[g] ? cum[g] : undefined;
    }
  });
  // a minute chart adds a past day at its last bar: the bars before it are 0 so far (when the line has data at all)
  for (const ln of lines) if (ln.some(v=>v!=null)) for (let i=0; i<ln.length && ln[i]==null; i++) ln[i]=0;
  return {lines, own};
}

function InvestorRow({slots,at,kind,n,left,width,row,fontSize,code,data,label,trace}:{
  slots:PaneProps['slots']; at:number|undefined; kind:PaneProps['kind']; n:number; left:number; width:number; row:number; fontSize:number;
  code:string; data:ContextData; label:(s:string,y?:number)=>ReactElement; trace:Trace;
}) {
  const intra = kind==='min'||kind==='tick';
  const {lines, own} = investorCum(slots,kind,n,data);
  const all = lines.flat().filter((v):v is number=>v!=null);
  const lo = Math.min(0,...all), hi = Math.max(0,...all);
  const y0 = HEAD+3, y1 = row-5;
  const y = (v:number) => hi===lo ? (y0+y1)/2 : y1-(v-lo)/(hi-lo)*(y1-y0);
  const ci = Math.max(0, at==null ? slots.length-1 : slots.findIndex(s=>s.b.t===at));
  const cur = slots[ci]?.b.t;
  const err = data.errors[3] || (!all.length ? '자료 없음' : '');
  const unit = intra ? (kind==='tick'?'틱':n+'분')+'봉 · 지난 날은 일합계' : ({day:'일',week:'주',month:'월',year:'년'} as Record<string,string>)[kind]+'봉별';
  const today = intra && cur!=null && slots.length && kstDay(cur)===kstDay(slots[slots.length-1].b.t) && !!data.intraday?.length;
  const when = cur==null ? '' : new Date(cur+KST).toISOString().slice(intra?5:2, intra?16:10).replace('T',' ');
  const g0 = today && cur!=null ? intraAt(data.intraday!, hmsAt(kind==='tick'?cur:cur+Math.max(1,n)*60000-1000), 'global') : undefined;
  // end labels: the last value of each line, pushed apart so they never overlap
  const ends = [0,1,2].map(g=>{
    let k = lines[g].length-1;
    while (k>=0 && lines[g][k]==null) k--;
    return k<0 ? null : {g, v:lines[g][k]!, y:y(lines[g][k]!)};
  }).filter((e):e is {g:number;v:number;y:number}=>!!e).sort((a,b)=>a.y-b.y);
  for (let k=1; k<ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k-1].y+11);
  return <>
    {label(code+' 투자자 누적 순매수 (주, 화면 첫 봉부터) · '+unit+'   '+err)}
    <text x={left+5} y={26} fontSize={fontSize} fill="currentColor">
      <tspan>{when}{intra&&!today?' 일합계':today?' (외인·기관 추정)':''}</tspan>
      {[0,1,2].map(g=><tspan key={g} dx={9} fill={colors[g]} fontWeight="600">{groups[g]} <tspan fill={(own[ci]?.[g]??0)>0?'#e55353':(own[ci]?.[g]??0)<0?'#338be5':undefined}>{compactQty(own[ci]?.[g])}</tspan></tspan>)}
      {g0!=null && <tspan dx={9} fill={GLOBAL_COLOR}>외국계 {compactQty(g0)}</tspan>}
    </text>
    {all.length>0 && <>
      <line x1={left} x2={left+width} y1={y(0)} y2={y(0)} stroke="currentColor" strokeOpacity=".35" strokeDasharray="2 3"/>
      {[0,1,2].map(g=><g key={g}>{trace(lines[g],y,colors[g])}</g>)}
      {ends.map(e=><text key={e.g} x={left+width+3} y={Math.min(y1+3,e.y+3)} fontSize="10" fontWeight="600" fill={colors[e.g]}>{SHORT[e.g]} {compactQty(e.v)}</text>)}
    </>}
  </>;
}
