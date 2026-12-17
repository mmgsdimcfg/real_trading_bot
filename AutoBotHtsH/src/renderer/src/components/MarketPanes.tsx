import { flowMap, periodKey, type ContextData, type PaneProps } from '../../../shared/chartContext';

const colors = ['#238fe1','#149c88','#9670e3'];
const groups = ['개인','외국인','기관'];
const fmt = (n:number|null|undefined, d=0) => n==null ? '—' : n.toLocaleString('ko-KR',{minimumFractionDigits:d,maximumFractionDigits:d});

export function MarketPanes({slots,cursor,kind,n,left,width,top,height,data,code}:PaneProps & {data:ContextData}) {
  const intra = kind==='min'||kind==='tick';
  const row = height/4;
  const fontSize = Math.min(11, Math.max(8,width/65));
  const times = slots.map(s=>periodKey(s.b.t,kind,n));
  const at = cursor ?? slots[slots.length-1]?.b.t;
  const flowKind = intra?'day':kind;
  const totals = flowMap(data.flows,kind);
  const selected = totals.get(periodKey(at,flowKind));
  const stamp = at ? new Date(at+9*3600000).toISOString().slice(5,10) : '';
  const days = slots.map(s=>periodKey(s.b.t,flowKind));
  const flowLines = Array.from({length:6},(_,i)=>days.map(day=>totals.get(day)?.[i]));
  const numbers = flowLines.flat().filter((v):v is number=>v!=null);
  const max = Math.max(1,...numbers);
  const label = (s:string) => <text x={left+5} y={13} fontSize="11" fill="currentColor" fontWeight="600">{s}</text>;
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
      {label(code+' 투자자 매매 · 주   '+(intra?stamp+' 일합계 (분별 미제공)':'조회일 합계')+'   '+(data.errors[3] || (!numbers.length?'자료 없음':'')))}
      {intra ? <g transform={'translate('+left+' 0)'}>
        {groups.map((group,i)=>{
          const buy=selected?.[2*i], sell=selected?.[2*i+1];
          const w=width/3;
          return <g key={group} transform={'translate('+i*w+' 0)'}>
            <text x={4} y={28} fill="currentColor" fontSize={fontSize}>{group} {width>600?'매수 ':''}{fmt(buy)} / {width>600?'매도 ':''}{fmt(sell)}</text>
            {[buy,sell].map((v,k)=><rect key={k} x={4} y={31+k*6} width={Math.max(0,w-14)*(v??0)/max} height={4} fill={k?'#338be5':'#e55353'}/>)}
          </g>;
        })}
      </g> : <>
        {groups.map((group,i)=><g key={group}>
          <text x={left+5+i*width/3} y={26} fill={colors[i]} fontSize={fontSize}>{group} {width>600?'매수 ':''}{fmt(selected?.[2*i])} / {width>600?'매도 ':''}{fmt(selected?.[2*i+1])}</text>
          {trace(flowLines[2*i],v=>row-4-v/max*Math.max(1,row-34),colors[i])}
          {trace(flowLines[2*i+1],v=>row-4-v/max*Math.max(1,row-34),colors[i],true)}
        </g>)}
        {axis('실선 매수',14)}{axis('점선 매도',29)}
      </>}
    </g>
  </g>;
}
