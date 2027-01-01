// Update log
// - [2027-01-01] type=fix (user) tick / minute bars: index minutes of the chart's size plus 10- / 60-minute bars and the daily closes in
//   front of them, so the index rows are drawn over every bar on screen
// - [2026-12-18] type=feat owner=copilot (user 2026-12-18) tick / minute bars also ask the stock's daily rows (일합계 net buying of
//   each day on screen) and investorIntraday (the newest day's running net buying by time), every 60 s
import {useMemo} from 'react';
import {useCall} from '../hooks';
import {NQ_FUTURES,type ChartRes,type InvestorDay,type InvestorRow} from '../../../shared/market';
import {barPoints,indexPoints,type IntraFlow,type PaneProps} from '../../../shared/chartContext';
import {MarketPanes} from './MarketPanes';

function useIndex(code:string, {kind,n}:PaneProps) {
  const unit = kind==='tick'?'min':kind;
  const intra = unit==='min', size = kind==='min'?Math.max(1,n):1;
  // the futures index has one answer of 1-minute bars only (every size is made from it): coarser bars reach no further back
  const futures = code===NQ_FUTURES.code;
  const main=useCall<ChartRes>('chart',[{code,index:true,kind:unit,n:size,refresh:true}],intra?30000:60000);
  const ten=useCall<ChartRes>('chart',[{code,index:true,kind:'min',n:10,refresh:true}],300000,intra&&!futures&&size<10);
  const hour=useCall<ChartRes>('chart',[{code,index:true,kind:'min',n:60,refresh:true}],600000,intra&&!futures&&size<60);
  const day=useCall<ChartRes>('chart',[{code,index:true,kind:'day',n:1,refresh:true}],futures?3600000:1800000,intra);
  const points=useMemo(()=>{
    if(!intra) return {series:main.data?.bars??[],ref:undefined};
    const daily=barPoints(day.data?.bars??[],1,'day',futures);
    return {series:indexPoints(barPoints(main.data?.bars??[],size,'min',futures),barPoints((size<10&&ten.data?.bars)||[],10,'min'),
      barPoints((size<60&&hour.data?.bars)||[],60,'min'),daily),ref:daily};
  },[intra,futures,size,main.data,ten.data,hour.data,day.data]);
  // a failed / cached answer of the bars in front: the older part may be missing or old
  const extra=intra?([[ten,'10분봉',!futures&&size<10],[hour,'60분봉',!futures&&size<60],[day,'일봉',true]] as const).filter(([r,,on])=>on&&(r.error||r.data?.cached||r.data?.note))
    .map(([r,name])=>name+(r.error?' 조회 오류: '+r.error:r.data?.note?': '+r.data.note:' 캐시')).join(', '):'';
  return {...main,...points,extra:extra&&'이전 구간 '+extra};
}
export function ChartContext(props:PaneProps) {
  const p=useIndex('0001',props), q=useIndex('1001',props), f=useIndex(NQ_FUTURES.code,props);
  const intra=props.kind==='min'||props.kind==='tick';
  const recent=useCall<InvestorRow[]>('investor',[props.code],60000);
  const daily=useCall<InvestorDay[]>('investorDaily',[props.code],300000);
  const live=useCall<IntraFlow[]>('investorIntraday',[props.code],60000,intra);
  const indices=[p,q,f];
  const flows=[...(recent.data??[]),...(daily.data??[])].filter(r=>r.gross?.some(v=>v.buy!=null||v.sell!=null));
  const intraday=intra?live.data??[]:[];
  const loading=!flows.length&&!intraday.length&&(recent.loading||(intra&&live.loading));
  return <MarketPanes {...props} data={{ok:true,series:indices.map(r=>r.series),refs:indices.map(r=>r.ref??[]),flows,intraday,intradayAt:live.at||undefined,
    errors:[...indices.map(r=>[r.error||r.data?.note||(r.data?.cached?'캐시':!r.data&&r.loading?'조회 중…':''),r.extra].filter(Boolean).join(' · ')),
      (intra&&live.error&&!intraday.length?'장중: '+live.error+'  ':'')+(daily.error||recent.error||(loading?'조회 중…':''))]}}/>;
}
