// Update log
// - [2026-12-18] type=feat owner=copilot (user 2026-12-18) tick / minute bars also ask the stock's daily rows (일합계 net buying of
//   each day on screen) and investorIntraday (the newest day's running net buying by time), every 60 s
import {useCall} from '../hooks';
import {NQ_FUTURES,type ChartRes,type InvestorDay,type InvestorRow} from '../../../shared/market';
import type {IntraFlow, PaneProps} from '../../../shared/chartContext';
import {MarketPanes} from './MarketPanes';

function useIndex(code:string, {kind,n}:PaneProps) {
  const unit = kind==='tick'?'min':kind;
  return useCall<ChartRes>('chart',[{code,index:true,kind:unit,n:kind==='min'?n:1,refresh:true}],unit==='min'?30000:60000);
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
  return <MarketPanes {...props} data={{ok:true,series:indices.map(r=>r.data?.bars??[]),flows,intraday,
    errors:[...indices.map(r=>r.error||r.data?.note||(r.data?.cached?'캐시':!r.data&&r.loading?'조회 중…':'')),
      (intra&&live.error&&!intraday.length?'장중: '+live.error+'  ':'')+(daily.error||recent.error||(loading?'조회 중…':''))]}}/>;
}
