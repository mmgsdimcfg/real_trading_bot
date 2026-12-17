import { useState, useEffect } from 'react';
import { useStore } from '../store';
import type { ContextData } from '../../../shared/chartContext';
import { MarketStrip } from './MarketStrip';

export function ChartContext({code}: {code:string}) {
  const mode = useStore(s => s.status.conn === 'connected' ? s.status.mode : undefined);
  const [state,set] = useState<{code:string; mode:string; data:ContextData}>();
  useEffect(() => {
    if (!mode || !code) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    async function run() {
      const data = await window.api.chartContext(code).catch(() => null);
      if (!alive) return;
      set({code,mode:mode!,data:data ?? {ok:false,error:'시세 조회 실패',series:[],flows:[],errors:[]}});
      timer = setTimeout(run,60000);
    }
    timer = setTimeout(run,300);
    return () => {alive=false; clearTimeout(timer);};
  },[mode,code]);
  const d = state?.code === code && state.mode === mode ? state.data : undefined;
  if (!d?.ok) return <div className="muted" style={{padding:10}}>{!mode ? '서버 연결 필요' : d?.error || '지수와 투자자 수량 조회 중…'}</div>;
  return <MarketStrip code={code} series={d.series} flows={d.flows} errors={d.errors}/>;
}
