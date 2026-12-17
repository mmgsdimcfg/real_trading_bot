import {it,expect} from 'vitest';
import {flowMap,periodKey,grossVolumes} from '../src/shared/chartContext';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {MarketPanes} from '../src/renderer/src/components/MarketPanes';
const t=Date.UTC(2026,11,17,0);
const flows=['20261216','20261217'].map(date=>({date,gross:grossVolumes({prsn_shnu_vol:'12345',prsn_seln_vol:'7000',orgn_seln_vol:0})}));
it('joins KST dates and aggregates unique trading days by period',()=>{
  for(const kind of ['week','month','year'] as const){
    expect(flowMap([...flows,flows[1]],kind).get(periodKey(t,kind))).toEqual([24690,14000,null,null,null,0]);
  }
  expect(periodKey(t,'min',5)).toBe(periodKey(t+240000,'min',5));
  expect(periodKey(t,'min',5)).not.toBe(periodKey(t+300000,'min',5));
  expect(periodKey(t,'week')).not.toBe(periodKey(t+4*86400000,'week'));
});
it('shares stock slots, shows selected values and does not synthesize minute flows',()=>{
  const pts=[{t,c:101},{t:t+86400000,c:102}];
  const props={code:'005930',n:1,slots:[{x:50,b:{t}},{x:90,b:{t:t+86400000}}],left:0,width:800,top:200,height:260,cursor:t,data:{ok:true,series:[pts,pts,pts],flows,errors:[]}};
  const html=renderToStaticMarkup(createElement(MarketPanes,{...props,kind:'day'}));
  for(const text of ['코스피','코스닥','나스닥100 선물','101.00','개인','외국인','기관','12,345','7,000','M50,','L90,']) expect(html).toContain(text);
  expect(renderToStaticMarkup(createElement(MarketPanes,{...props,kind:'min'}))).toContain('분별 미제공');
});
