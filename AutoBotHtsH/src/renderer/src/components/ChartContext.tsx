import { useCall } from '../hooks';
import { NQ_FUTURES, type ChartRes, type InvestorRow } from '../../../shared/market';
import { MarketStrip } from './MarketStrip';

function useIndexMinute(code: string) {
  return useCall<ChartRes>('chart', [{ code, index:true, kind:'min', n:1, refresh:true }], 30000);
}
export function ChartContext({code}: {code:string}) {
  const kp = useIndexMinute('0001');
  const kq = useIndexMinute('1001');
  const nq = useIndexMinute(NQ_FUTURES.code);
  const investor = useCall<InvestorRow[]>('investor',[code],60000);
  const indices = [kp,kq,nq];
  return <MarketStrip code={code} series={indices.map(r => r.data?.bars ?? [])} flows={investor.data ?? []}
    errors={[...indices.map(r => r.error || r.data?.note || (r.data?.cached ? '캐시' : !r.data && r.loading ? '조회 중…' : '')),
      investor.error || (!investor.data && investor.loading ? '조회 중…' : '')]}/>;
}
