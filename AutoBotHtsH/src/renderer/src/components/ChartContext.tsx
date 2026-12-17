import {useCall} from '../hooks';
import {NQ_FUTURES,type ChartRes,type InvestorDay,type InvestorRow} from '../../../shared/market';
import type {PaneProps} from '../../../shared/chartContext';
import {MarketPanes} from './MarketPanes';

function useIndex(code:string, {kind,n}:PaneProps) {
  const unit = kind==='tick'?'min':kind;
  return useCall<ChartRes>('chart',[{code,index:true,kind:unit,n:kind==='min'?n:1,refresh:true}],unit==='min'?30000:60000);
}
export function ChartContext(props:PaneProps) {
  const p=useIndex('0001',props), q=useIndex('1001',props), f=useIndex(NQ_FUTURES.code,props);
  const recent=useCall<InvestorRow[]>('investor',[props.code],60000);
  const daily=useCall<InvestorDay[]>('investorDaily',[props.code],300000,props.kind!=='min'&&props.kind!=='tick');
  const indices=[p,q,f];
  const flows=[...(recent.data??[]),...(daily.data??[])].filter(r=>r.gross?.some(v=>v.buy!=null||v.sell!=null));
  return <MarketPanes {...props} data={{ok:true,series:indices.map(r=>r.data?.bars??[]),flows,
    errors:[...indices.map(r=>r.error||r.data?.note||(r.data?.cached?'캐시':!r.data&&r.loading?'조회 중…':'')),
      daily.error||recent.error||(!flows.length&&recent.loading?'조회 중…':'')]}}/>;
}
