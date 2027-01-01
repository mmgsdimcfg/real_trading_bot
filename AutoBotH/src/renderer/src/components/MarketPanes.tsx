// Update log
// - [2027-01-01] type=fix (user: past days showed 0 / a fixed value) investor row of tick / minute bars: every day by itself - a past day is
//   its own 일합계 (dashed, labelled), the newest trading day its running estimates from 0. The running rows carry no date: they belong to
//   the newest day of the index / daily investor data (liveDay), not to the last day on screen (a chart moved to the past drew them there)
// - [2027-01-01] type=feat (user) the values at the crosshair, like the price chart: a dot on each line, a value box beside the vertical
//   line, a value tag on the right axis (the newest value without a cursor), the level under the mouse; change against the previous
//   close. Minute / tick bars read the last index value known at the bar's end; a held value (after 15:30, a holiday) is dashed and
//   says its time
// - [2026-12-18] type=feat owner=copilot (user 2026-12-18: the investor row was hard to tell apart) 투자자 누적 순매수: one solid line
//   per investor from 0 at the first bar on screen (investorCum), the name and total at each line's end, the cursor bar's own net
//   buying in the header (red buy / blue sell, 만 / 억), a zero line. Replaces the gross buy / sell lines and the intraday mix of
//   solid / dashed lines
// - [2026-12-18] type=feat owner=copilot (user 2026-12-18) 투자자 row follows the bar unit: tick / minute bars draw the newest day's
//   running net buying by bar (외국계 순매수 + 외국인 / 기관 추정가집계, solid) and each day's 일합계 net buying (개인 / 외국인 / 기관,
//   dashed); D / W / M / Y keep the period sums of gross buy / sell. Every row keeps its name / values in a header strip at the top
//   left above its plot (two lines for the investor row)
import type { ReactElement } from 'react';
import { dayNets, flowMap, intraAt, isHeld, periodKey, pointAt, slotEnd, type ContextData, type IntraFlow, type PaneProps, type Point } from '../../../shared/chartContext';

const colors = ['#238fe1','#149c88','#9670e3'];
const GLOBAL_COLOR = '#e08a1e';
const groups = ['개인','외국인','기관'];
const fmt = (n:number|null|undefined, d=0) => n==null ? '—' : n.toLocaleString('ko-KR',{minimumFractionDigits:d,maximumFractionDigits:d});
const KST = 9*3600000;
const kstDay = (t:number) => Math.floor((t+KST)/86400000);
const hmsAt = (t:number) => new Date(t+KST).toISOString().slice(11,19).replace(/:/g,'');
const mdhm = (t:number) => new Date(t+KST).toISOString().slice(5,16).replace('T',' ');
const UP = 'var(--up)', DOWN = 'var(--down)';
const tone = (v:number|null|undefined) => v==null||v===0 ? undefined : v>0 ? UP : DOWN;
/** text width of mixed Korean / digits at 11 px */
const textW = (s:string) => [...s].reduce((w,c)=>w+(c.charCodeAt(0)>0x2e80?11:6.3),0);
/** value of an index at one chart bar: v, the value it is measured against, and when it is from */
export type IndexAt = {v:number; ref?:number; held:boolean; when:string};
/** the index value of every chart bar (undefined where nothing is known) */
export function indexAt(slots:PaneProps['slots'], kind:PaneProps['kind'], n:number, series:Point[], refs:Point[]=[]): (IndexAt|undefined)[] {
  if (kind==='min'||kind==='tick') return slots.map(s=>{
    const end = slotEnd(s.b,kind,n), p = pointAt(series,end);
    if (!p) return undefined;
    const daily = (p.span??0)>=86400000;
    // a day row of the futures index is known only the next morning: the row before it, not the one known at its start
    const ref = daily ? refs.filter(r=>r.t<p.t).pop() : pointAt(refs,p.t);
    const held = daily||isHeld(p,end), span = (p.span??0)/60000;
    return {v:p.c, ref:ref?.c, held, when:daily?mdhm(p.t).slice(0,5)+' 일봉 종가':held?mdhm((p.to??p.t)-60000)+' 기준':span>(kind==='min'?Math.max(1,n):1)?span+'분봉 값':''};
  });
  const at = new Map<number,number>();
  for (const p of series) if (p.c>0) at.set(periodKey(p.t,kind,n),p.c);
  const keys = [...at.keys()].sort((a,b)=>a-b);
  const before = new Map(keys.map((k,i)=>[k,i?at.get(keys[i-1]):undefined]));
  return slots.map(s=>{
    const k = periodKey(s.b.t,kind,n), v = at.get(k);
    return v==null ? undefined : {v, ref:before.get(k), held:false, when:''};
  });
}
/** header strip of the investor row: two text lines, the plot starts below it */
const HEAD = 31;

export function MarketPanes({slots,cursor,cursorI,mouseY,kind,n,left,width,top,height,data,code}:PaneProps & {data:ContextData}) {
  const intra = kind==='min'||kind==='tick';
  const row = height/4;
  const fontSize = Math.min(11, Math.max(8,width/65));
  const found = cursor==null ? -1 : slots[cursorI??-1]?.b.t===cursor ? cursorI! : slots.findIndex(s=>s.b.t===cursor);
  const ci = found<0 ? slots.length-1 : found;
  const label = (s:string, y=13) => <text x={left+5} y={y} fontSize="11" fill="currentColor" fontWeight="600">{s}</text>;
  const axis = (s:string,y:number) => <text x={left+width+3} y={y} className="pc-axis" fontSize="10">{s}</text>;
  const frame = <rect x={left} y={3} width={width} height={row-4} stroke="currentColor" strokeOpacity=".14" fill="none"/>;
  /** value tag on the right axis, like the price chart's */
  const tag = (y:number, text:string, cls:string, color?:string) => <g key={cls+text+y} className={'pc-tag pc-tag-'+cls}>
    <rect x={left+width+2} y={y-8} width={textW(text)+8} height={16} rx={3} style={color?{fill:color}:undefined}/>
    <text x={left+width+6} y={y+4}>{text}</text>
  </g>;
  /** value box beside the vertical line, on the side with more room */
  const box = (rows:{text:string;color?:string;value:string;tone?:string}[], y:number, h:number) => {
    const s = slots[ci];
    const w = Math.max(...rows.map(r=>textW(r.text+' '+r.value)))+12, bh = rows.length*14+5;
    const x = s.x<left+width/2 ? s.x+8 : s.x-8-w;
    const by = Math.max(2,Math.min(h-bh-2,y-bh/2));
    return <g className="mp-box">
      <rect x={x} y={by} width={w} height={bh} rx={3}/>
      {rows.map((r,i)=><text key={i} x={x+6} y={by+14*(i+1)} fontSize="11"><tspan fill={r.color} fontWeight="600">{r.text}</tspan> <tspan fill={r.tone} fontWeight="600">{r.value}</tspan></text>)}
    </g>;
  };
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
      const pts=indexAt(slots,kind,n,data.series[j]??[],data.refs?.[j]);
      const values=pts.map(p=>p?.v);
      const valid=values.filter((v):v is number=>v!=null);
      const high=Math.max(...valid), low=Math.min(...valid);
      const y=(v:number)=>high===low?row*.62:row-5-(v-low)/(high-low)*Math.max(2,row-23);
      const message=data.errors[j] || (!valid.length?'표시 구간 자료 없음':'');
      const cur=pts[ci], diff=cur?.ref?cur.v-cur.ref:undefined;
      const change=diff==null||!cur?.ref?'':(diff>0?'+':'')+fmt(diff,2)+' ('+(diff>0?'+':'')+(diff/cur.ref*100).toFixed(2)+'%)';
      // a held stretch is dashed; it starts at the last traded bar so the line has no gap
      const live=values.map((v,i)=>pts[i]?.held?undefined:v);
      const held=values.map((v,i)=>pts[i]?.held||pts[i+1]?.held?v:undefined);
      const my=mouseY==null?-1:mouseY-j*row, inPlot=my>=18&&my<=row-5&&high>low;
      return <g key={name} transform={'translate(0 '+j*row+')'}>
        {frame}
        <text x={left+5} y={13} fontSize="11" fill="currentColor" fontWeight="600">
          {name} {fmt(cur?.v,2)}{change && <tspan dx={6} fill={tone(diff)}>{change}</tspan>}
          <tspan dx={9} fontWeight="400">{[cur?.when,j===2&&intra?'약 10분 지연':'',message].filter(Boolean).join(' · ')}</tspan>
        </text>
        {!!valid.length && <>
          {trace(live,y,colors[j])}
          {trace(held,y,colors[j],true)}
          {axis(fmt(high,2),14)}
          {row>34 && high>low && axis(fmt(low,2),row-4)}
          {inPlot && <line x1={left} x2={left+width} y1={my} y2={my} className="pc-cross"/>}
          {cur && <circle cx={slots[ci].x} cy={y(cur.v)} r="3" fill={colors[j]}/>}
          {inPlot ? tag(my,fmt(low+(row-5-my)/Math.max(2,row-23)*(high-low),2),'cross') : cur && tag(y(cur.v),fmt(cur.v,2),'index',colors[j])}
          {found>=0 && cur && box([{text:name,color:colors[j],value:fmt(cur.v,2)+(diff!=null&&cur.ref?' '+(diff>0?'+':'')+(diff/cur.ref*100).toFixed(2)+'%':''),tone:tone(diff)}],y(cur.v),row)}
        </>}
      </g>;
    })}
    <g transform={'translate(0 '+3*row+')'}>
      {frame}
      <InvestorRow {...{slots,ci,kind,n,left,width,row,fontSize,code,data,label,trace,box,hover:found>=0}}/>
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
 * [2027-01-01] the KST day the running intraday rows belong to, undefined = not known / none. KIS sends them without a date, for the
 * newest session: the newest day of the index bars and the daily investor rows. A row later than `now` on today's date is still the
 * session before (KIS has not started the new day).
 */
export function liveDay(data:ContextData, now=Date.now()): number|undefined {
  const rows = data.intraday ?? [];
  if (!rows.length) return undefined;
  const days = [0,1].flatMap(j=>{ const p=data.series[j]?.[data.series[j].length-1]; return p ? [kstDay(p.t)] : []; });
  for (const f of data.flows) if (/^\d{8}$/.test(f.date)) days.push(Math.floor(Date.UTC(+f.date.slice(0,4),+f.date.slice(4,6)-1,+f.date.slice(6))/86400000));
  if (!days.length) return undefined;
  const day = Math.max(...days);
  return day>kstDay(now) || (day===kstDay(now) && rows[rows.length-1].hms>hmsAt(now)) ? undefined : day;
}
/** a past day on screen: slots from .. to, its net buying 개인 / 외국인 / 기관 */
export type DaySpan = {from:number; to:number; net:(number|null)[]};
/**
 * [2026-12-18] 투자자 순매수, one line per investor. D / W / M / Y: running total from 0 at the first bar on screen, adding each bar's
 * period net (buy - sell). [2027-01-01] Tick / minute: each day by itself - `days` = the past days' 일합계 (KIS has no earlier times),
 * lines = the newest day's running 외국인 / 기관 추정가집계 by bar end (개인 has no intraday figure). own = the bar's own value, live =
 * it is a running estimate.
 */
export function investorCum(slots:PaneProps['slots'], kind:PaneProps['kind'], n:number, data:ContextData, now=Date.now()) {
  const intra = kind==='min'||kind==='tick';
  const lines:(number|undefined)[][] = [[],[],[]];
  /** the bar's own net buying (D/W/M/Y: its period; minute: the day's 일합계 or today's running estimate) */
  const own:((number|null|undefined)[]|undefined)[] = [];
  const live:boolean[] = [];
  const days:DaySpan[] = [];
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
    return {lines, own, live, days};
  }
  const rows:IntraFlow[] = data.intraday ?? [];
  const nets = dayNets(data.flows);
  // the day of the rows is judged at the time they were fetched: an old answer must not become today's when its clock times come round
  const today = liveDay(data,data.intradayAt??now);
  // today's own total is a running figure until the market has closed: not a 일합계
  const open = hmsAt(now)<'154000' ? kstDay(now) : undefined;
  const span = kind==='tick' ? 0 : Math.max(1,n)*60000;
  slots.forEach((s,i)=>{
    const day = kstDay(s.b.t);
    if (day===today) {
      const hms = hmsAt(span ? s.b.t+span-1000 : s.b.t2??s.b.t);
      const v = [undefined, intraAt(rows,hms,'foreign'), intraAt(rows,hms,'institution')];
      own[i] = v; live[i] = true;
      for (let g=0; g<3; g++) lines[g][i] = v[g];
      return;
    }
    const net = day===open ? undefined : nets.get(day);
    own[i] = net;
    if (!net) return;
    const last = days[days.length-1];
    if (last?.to===i-1 && kstDay(slots[i-1].b.t)===day) last.to = i;
    else days.push({from:i,to:i,net});
  });
  for (const ln of lines) ln.length = slots.length;
  return {lines, own, live, days};
}

function InvestorRow({slots,ci,kind,n,left,width,row,fontSize,code,data,label,trace,box,hover}:{
  slots:PaneProps['slots']; ci:number; kind:PaneProps['kind']; n:number; left:number; width:number; row:number; fontSize:number;
  code:string; data:ContextData; label:(s:string,y?:number)=>ReactElement; trace:Trace;
  box:(rows:{text:string;color?:string;value:string;tone?:string}[],y:number,h:number)=>ReactElement; hover:boolean;
}) {
  const intra = kind==='min'||kind==='tick';
  const {lines, own, live, days} = investorCum(slots,kind,n,data);
  const all = [...lines.flat(),...days.flatMap(d=>d.net)].filter((v):v is number=>v!=null);
  const lo = Math.min(0,...all), hi = Math.max(0,...all);
  const y0 = HEAD+3, y1 = row-5;
  const y = (v:number) => hi===lo ? (y0+y1)/2 : y1-(v-lo)/(hi-lo)*(y1-y0);
  const cur = slots[ci]?.b.t;
  const err = data.errors[3] || (!all.length ? '자료 없음' : '');
  const unit = intra ? (kind==='tick'?'틱':n+'분')+'봉' : ({day:'일',week:'주',month:'월',year:'년'} as Record<string,string>)[kind]+'봉별';
  const today = !!live[ci];
  const when = cur==null ? '' : new Date(cur+KST).toISOString().slice(intra?5:2, intra?16:10).replace('T',' ');
  const g0 = today && cur!=null ? intraAt(data.intraday!, hmsAt(kind==='tick'?slots[ci].b.t2??cur:cur+Math.max(1,n)*60000-1000), 'global') : undefined;
  // end labels: the last value of each line, pushed apart so they never overlap
  const ends = [0,1,2].map(g=>{
    let k = hover ? ci : lines[g].length-1; // the cursor bar's running total, else the newest
    if (intra) {                            // each day by itself: no value of another day
      const v = own[k]?.[g];
      return v==null ? null : {g, v, y:y(v)};
    }
    while (k>=0 && lines[g][k]==null) k--;
    return k<0 ? null : {g, v:lines[g][k]!, y:y(lines[g][k]!)};
  }).filter((e):e is {g:number;v:number;y:number}=>!!e).sort((a,b)=>a.y-b.y);
  const dots = ends.map(e=>({...e}));
  for (let k=1; k<ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k-1].y+11);
  const over = ends.length ? ends[ends.length-1].y-y1 : 0;  // pushed below the pane: the whole group moves up
  if (over>0) for (let k=ends.length-1, top=y1; k>=0; k--, top-=11) ends[k].y = Math.min(ends[k].y, top);
  return <>
    {label(code+(intra?' 투자자 순매수 (주, 날짜별) · 지난 날은 하루 합계 · ':' 투자자 누적 순매수 (주, 화면 첫 봉부터) · ')+unit+'   '+err)}
    <text x={left+5} y={26} fontSize={fontSize} fill="currentColor">
      <tspan>{intra&&!today?when.slice(0,5)+(own[ci]?' 일합계':' 자료 없음'):when}{today?' (외인·기관 추정)':''}</tspan>
      {[0,1,2].map(g=><tspan key={g} dx={9} fill={colors[g]} fontWeight="600">{groups[g]} <tspan fill={(own[ci]?.[g]??0)>0?'#e55353':(own[ci]?.[g]??0)<0?'#338be5':undefined}>{compactQty(own[ci]?.[g])}</tspan></tspan>)}
      {g0!=null && <tspan dx={9} fill={GLOBAL_COLOR}>외국계 {compactQty(g0)}</tspan>}
    </text>
    {all.length>0 && <>
      <line x1={left} x2={left+width} y1={y(0)} y2={y(0)} stroke="currentColor" strokeOpacity=".35" strokeDasharray="2 3"/>
      {[0,1,2].map(g=><g key={g}>{trace(lines[g],y,colors[g])}</g>)}
      {days.map(d=>{
        const x1=slots[d.from].x, x2=Math.max(x1+2,slots[d.to].x);
        return <g key={d.from}>
          {d.net.map((v,g)=>v!=null && <line key={g} x1={x1} x2={x2} y1={y(v)} y2={y(v)} stroke={colors[g]} strokeWidth="1.6" strokeDasharray="4 2"/>)}
          {x2-x1>70 && <text x={x1+3} y={y1} fontSize="10" className="pc-axis">{mdhm(slots[d.from].b.t).slice(0,5)} 일합계</text>}
        </g>;
      })}
      {ends.map(e=><text key={e.g} x={left+width+3} y={Math.min(y1+3,e.y+3)} fontSize="10" fontWeight="600" fill={colors[e.g]}>{SHORT[e.g]} {compactQty(e.v)}</text>)}
      {hover && dots.length>0 && <>
        {dots.map(e=><circle key={e.g} cx={slots[ci].x} cy={e.y} r="3" fill={colors[e.g]}/>)}
        {box([...(intra&&!today?[{text:when.slice(0,5)+' 일합계',value:''}]:[]),...[...dots].sort((a,b)=>a.g-b.g).map(e=>({text:groups[e.g],color:colors[e.g],value:compactQty(e.v),tone:tone(e.v)}))],(y0+y1)/2,row)}
      </>}
    </>}
  </>;
}
