import {it,expect} from 'vitest';
import {flowMap,periodKey,grossVolumes,estimateRows,foreignMemberRows,mergeIntra,intraAt,dayNets} from '../src/shared/chartContext';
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
  const min=renderToStaticMarkup(createElement(MarketPanes,{...props,kind:'min'}));
  expect(min).toContain('1분봉 연동');
  expect(min).toContain('일합계');
  expect(min).toContain('+5,345');
});
it('parses intraday estimate / foreign-member rows and reads them as of a bar end',()=>{
  const est=estimateRows([{bsop_hour_gb:'1',frgn_fake_ntby_qty:'1,200',orgn_fake_ntby_qty:'0'},{bsop_hour_gb:'2',frgn_fake_ntby_qty:'1200',orgn_fake_ntby_qty:'-300'},{bsop_hour_gb:'3',frgn_fake_ntby_qty:'0',orgn_fake_ntby_qty:'0'}]);
  expect(est).toEqual([{hms:'093000',foreign:1200,institution:0},{hms:'100000',foreign:1200,institution:-300}]);
  const mem=foreignMemberRows([{bsop_hour:'093500',glob_ntby_qty:'-50'},{bsop_hour:'090100',glob_ntby_qty:'10'},{bsop_hour:'x',glob_ntby_qty:'1'}]);
  const rows=mergeIntra(mem,est);
  expect(rows.map(r=>r.hms)).toEqual(['090100','093000','093500','100000']);
  expect(intraAt(rows,'092959','foreign')).toBeUndefined();
  expect(intraAt(rows,'093000','foreign')).toBe(1200);
  expect(intraAt(rows,'095959','global')).toBe(-50);
  expect(intraAt(rows,'153000','institution')).toBe(-300);
  expect([...dayNets(flows).values()][0]).toEqual([5345,null,null]);
});
it('draws the newest day running totals on minute bars',()=>{
  const day=Date.UTC(2026,11,17,0,30); // 09:30 KST
  const slots=[0,1,2].map(k=>({x:10+k*20,b:{t:day+k*30*60000}}));
  const html=renderToStaticMarkup(createElement(MarketPanes,{code:'005930',kind:'min',n:30,slots,left:0,width:800,top:0,height:260,cursor:slots[2].b.t,
    data:{ok:true,series:[[],[],[]],flows:[],errors:[],intraday:[{hms:'093000',foreign:100,institution:-20},{hms:'100000',global:55}]}}));
  expect(html).toContain('10:30 장중');
  expect(html).toContain('+55');
  expect(html).toContain('-20');
});
