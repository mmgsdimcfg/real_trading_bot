// Update log
// - [2027-01-01] type=fix (user: the same as AutoBotHtsH) tick / minute bars: the 1-minute index bars with the 10- / 60-minute bars and the
//   daily closes of r018 chart_context `older` in front of them (an older server sends none: the 1-minute bars alone)
import { useState,useEffect,useMemo,type CSSProperties } from 'react';
import { useStore } from '../store';
import { barPoints,indexPoints,type PaneProps,type ContextData } from '../../../shared/chartContext';
import { MarketPanes } from './MarketPanes';

type Bars={t:number;c:number}[];
/** r018 chart_context(period=min) per index: the coarser bars in front of the 1-minute ones, error = why some are missing / old */
type Older={min10?:Bars;min60?:Bars;day?:Bars;error?:string};
/** the answer of a minute chart as points that say when their value is known (the newest index is the futures) */
export function withOlder(d:ContextData&{older?:Older[]}):ContextData {
  const daily=d.series.map((_,i)=>barPoints(d.older?.[i]?.day??[],1,'day',i===2));
  return {...d,refs:daily,
    series:d.series.map((s,i)=>indexPoints(barPoints(s,1,'min',i===2),barPoints(d.older?.[i]?.min10??[],10,'min'),
      barPoints(d.older?.[i]?.min60??[],60,'min'),daily[i])),
    errors:d.errors.map((e,i)=>[e,d.older?.[i]?.error&&'이전 구간 '+d.older[i].error].filter(Boolean).join(' · '))};
}
export function ChartContext(props:PaneProps) {
  const mode=useStore(s=>s.status.conn==='connected'?s.status.mode:undefined);
  const {code,kind,n}=props;
  const period=kind==='min'||kind==='tick'?'min':kind;
  const key=[mode,code,period,n].join(':');
  const [state,set]=useState<{key:string; data:ContextData}>();
  useEffect(()=>{
    if(!mode||!code) return;
    let alive=true;
    let timer:ReturnType<typeof setTimeout>;
    async function run(){
      const data=await window.api.chartContext(code,period).catch(()=>null);
      if(!alive)return;
      set({key,data:data?{...data,intradayAt:Date.now()}:{ok:false,error:'조회 실패',series:[],flows:[],errors:[]}});
      timer=setTimeout(run,60000);
    }
    timer=setTimeout(run,300);
    return ()=>{alive=false;clearTimeout(timer);};
  },[key,mode,code,period]);
  const raw=state?.key===key?state.data:undefined;
  const data=useMemo(()=>raw?.ok&&period==='min'?withOlder(raw):raw,[raw,period]);
  if(!data?.ok)return <text x={props.left} y={props.top+16} fill="currentColor">{!mode?'서버 연결 필요':data?.error||'조회 중…'}</text>;
  // MarketPanes is the same file as in AutoBotHtsH: its rise / fall colours have other names here
  return <g style={{'--up':'var(--gain)','--down':'var(--loss)'} as CSSProperties}><MarketPanes {...props} data={data}/></g>;
}
