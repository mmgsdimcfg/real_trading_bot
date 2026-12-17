import { useState,useEffect } from 'react';
import { useStore } from '../store';
import type { PaneProps,ContextData } from '../../../shared/chartContext';
import { MarketPanes } from './MarketPanes';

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
      set({key,data:data??{ok:false,error:'조회 실패',series:[],flows:[],errors:[]}});
      timer=setTimeout(run,60000);
    }
    timer=setTimeout(run,300);
    return ()=>{alive=false;clearTimeout(timer);};
  },[key,mode,code,period]);
  const data=state?.key===key?state.data:undefined;
  if(!data?.ok)return <text x={props.left} y={props.top+16} fill="currentColor">{!mode?'서버 연결 필요':data?.error||'조회 중…'}</text>;
  return <MarketPanes {...props} data={data}/>;
}
