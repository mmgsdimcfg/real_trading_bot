import {it,expect} from 'vitest';
import {flowMap,periodKey,grossVolumes,estimateRows,foreignMemberRows,mergeIntra,intraAt,dayNets} from '../src/shared/chartContext';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {MarketPanes,investorCum,compactQty} from '../src/renderer/src/components/MarketPanes';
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
  for(const text of ['코스피','코스닥','나스닥100 선물','101.00','누적 순매수','일봉별','개인','외국인','기관','+5,345','M50,','L90,']) expect(html).toContain(text);
  const min=renderToStaticMarkup(createElement(MarketPanes,{...props,kind:'min'}));
  expect(min).toContain('1분봉 · 지난 날은 일합계');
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
  expect(html).toContain('12-17 10:30');
  expect(html).toContain('외국계 +55');
  expect(html).toContain('+100');
  expect(html).toContain('-20');
});
it('adds each bar net from the first bar on screen (investorCum)',()=>{
  const g=(b:number,s:number)=>({buy:b,sell:s});
  const fl=[{date:'20261215',gross:[g(10,4),g(5,9),g(1,1)]},{date:'20261216',gross:[g(3,1),g(0,2),g(7,0)]}];
  const day0=Date.UTC(2026,11,15,0);
  const slots=[0,1,2].map(k=>({x:k*10,b:{t:day0+k*86400000}}));
  const d=investorCum(slots,'day',1,{ok:true,series:[],flows:fl,errors:[]});
  expect(d.lines).toEqual([[6,8,8],[-4,-6,-6],[0,7,7]]);
  expect(d.own[1]).toEqual([2,-2,7]);
  // minute bars: a past day adds its 일합계 at its last bar, the newest day follows the running estimates
  const m0=Date.UTC(2026,11,16,6,0); // 12-16 15:00 KST
  const ms=[{x:0,b:{t:m0}},{x:5,b:{t:m0+60000}},{x:10,b:{t:Date.UTC(2026,11,17,0,40)}}]; // 12-17 09:40
  const m=investorCum(ms,'min',1,{ok:true,series:[],flows:fl,errors:[],intraday:[{hms:'093000',foreign:50,institution:null}]});
  expect(m.lines[0]).toEqual([0,2,2]);
  expect(m.lines[1]).toEqual([0,-2,48]);
  expect(m.lines[2]).toEqual([0,7,7]);
  expect([compactQty(12345),compactQty(-123456),compactQty(250000000),compactQty(999)]).toEqual(['+1.2만','-12만','+2.5억','+999']);
});
