import {it,expect} from 'vitest';
import {flowMap,periodKey,grossVolumes,estimateRows,foreignMemberRows,mergeIntra,intraAt,dayNets} from '../src/shared/chartContext';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {MarketPanes,investorCum,liveDay,compactQty} from '../src/renderer/src/components/MarketPanes';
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
  expect(min).toContain('날짜별) · 지난 날은 하루 합계 · 1분봉');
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
    data:{ok:true,series:[[{t:day,c:1}],[],[]],flows:[],errors:[],intraday:[{hms:'093000',foreign:100,institution:-20},{hms:'100000',global:55}]}}));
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
  // [2027-01-01] minute bars: a past day is its own 일합계, the newest trading day follows the running estimates
  const m0=Date.UTC(2026,11,16,6,0); // 12-16 15:00 KST
  const ms=[{x:0,b:{t:m0-86400000}},{x:2,b:{t:m0}},{x:5,b:{t:m0+60000}},{x:10,b:{t:Date.UTC(2026,11,17,0,40)}}]; // .. 12-17 09:40
  const data={ok:true,series:[[{t:Date.UTC(2026,11,17,0,40),c:1}]],flows:fl,errors:[],intraday:[{hms:'093000',foreign:50,institution:null}]};
  const now=Date.UTC(2026,11,17,1,0);
  const m=investorCum(ms,'min',1,data,now);
  expect(m.days).toEqual([{from:0,to:0,net:[6,-4,0]},{from:1,to:2,net:[2,-2,7]}]);
  expect(m.lines[1]).toEqual([undefined,undefined,undefined,50]);
  expect(m.own[3]).toEqual([undefined,50,undefined]);
  expect(m.live[3]).toBe(true);
  // the chart moved to the past: the running rows are not drawn on the last day on screen
  const past=investorCum(ms.slice(0,3),'min',1,data,now);
  expect(past.lines[1].every(v=>v==null)).toBe(true);
  expect(past.days.length).toBe(2);
  // rows fetched before today's session stay out of today, and today's unfinished total is not a 일합계
  const noon=Date.UTC(2026,11,17,6,0), late=[...fl,{date:'20261217',gross:[g(9,1),g(1,9),g(0,0)]}];
  const old=investorCum(ms,'min',1,{...data,flows:late,intradayAt:Date.UTC(2026,11,17,0,5)},noon);
  expect(old.live[3]).toBeUndefined();
  expect(old.own[3]).toBeUndefined();
  expect(old.days.length).toBe(2);
  expect(investorCum(ms,'min',1,{...data,flows:late,intraday:[]},Date.UTC(2026,11,17,7,0)).days[2].net).toEqual([8,-8,0]);
  // rows later than now are still the session before; no day known = nothing drawn
  expect(liveDay(data,Date.UTC(2026,11,17,0,10))).toBeUndefined();
  expect(liveDay({...data,series:[],flows:[]},now)).toBeUndefined();
  expect(liveDay(data,Date.UTC(2026,11,19,3,0))).toBe(Math.floor(Date.UTC(2026,11,17)/86400000));
  expect([compactQty(12345),compactQty(-123456),compactQty(250000000),compactQty(999)]).toEqual(['+1.2만','-12만','+2.5억','+999']);
});

// [2027-01-01] index rows of minute bars
import {barPoints,indexPoints,pointAt,slotEnd,isHeld} from '../src/shared/chartContext';
import {indexAt} from '../src/renderer/src/components/MarketPanes';
const kst=(day:number,h:number,m:number)=>Date.UTC(2026,11,day,h-9,m);
it('draws the index over after-hours minute bars (held at the 15:30 close)',()=>{
  const fine=barPoints([0,1,2].map(k=>({t:kst(30,15,28+k),c:100+k})),1,'min');
  const daily=barPoints([{t:kst(29,0,0),c:90},{t:kst(30,0,0),c:102}],1,'day');
  const slots=[{x:10,b:{t:kst(30,18,0)}},{x:20,b:{t:kst(30,18,1)}}];
  const at=indexAt(slots,'min',1,indexPoints(fine,daily),daily);
  expect(at.map(p=>p?.v)).toEqual([102,102]);
  expect(at[0]).toMatchObject({held:true,ref:90,when:'12-30 15:30 기준'});
  const html=renderToStaticMarkup(createElement(MarketPanes,{code:'005930',kind:'min',n:1,slots,left:0,width:800,top:0,height:400,cursor:slots[0].b.t,
    data:{ok:true,series:[indexPoints(fine,daily),[],[]],refs:[daily],flows:[],errors:[]}}));
  expect(html).toContain('12-30 15:30 기준');
  expect(html).toContain('+12.00 (+13.33%)');
  expect(html).toContain('stroke-dasharray="4 2"');
  expect(html).toContain('mp-box');
});
it('never shows an index value before it is known',()=>{
  const ten=barPoints([{t:kst(30,10,0),c:1},{t:kst(30,10,10),c:2}],10,'min');
  const one=barPoints([{t:kst(30,10,20),c:3}],1,'min');
  const pts=indexPoints(one,ten);
  expect(pts.map(p=>p.c)).toEqual([1,2,3]);
  const v=(h:number,m:number)=>pointAt(pts,slotEnd({t:kst(30,h,m)},'min',1))?.c;
  expect(v(10,8)).toBeUndefined();
  expect(v(10,9)).toBe(1);
  expect(v(10,18)).toBe(1);
  expect(v(10,19)).toBe(2);
  expect(v(10,20)).toBe(3);
  // a coarse bar overlapping the fine ones is dropped
  expect(indexPoints(barPoints([{t:kst(30,10,15),c:9}],1,'min'),ten).map(p=>p.c)).toEqual([1,9]);
  // today's day row is known after the close, an hour bar over the close at 15:31
  expect(barPoints([{t:kst(30,0,0),c:5}],1,'day')[0].to).toBe(kst(30,15,31));
  expect(barPoints([{t:kst(30,15,0),c:5}],60,'min')[0].to).toBe(kst(30,15,31));
  expect(barPoints([{t:kst(30,0,0),c:5}],1,'day',true)[0].to).toBe(kst(31,7,0));
  expect(isHeld(one[0],kst(30,10,21))).toBe(false);
  expect(isHeld(one[0],kst(30,10,22))).toBe(true);
  // the hour bar cut at the close is held right after it
  expect(isHeld(barPoints([{t:kst(30,15,0),c:5}],60,'min')[0],kst(30,15,40))).toBe(true);
  // tick bars end with their last trade: a minute that closes later is not read
  expect(slotEnd({t:kst(30,10,0),t2:kst(30,10,3)+5000},'tick',30)).toBe(kst(30,10,3)+5000);
  const mins=barPoints([{t:kst(30,10,2),c:7},{t:kst(30,10,3),c:8}],1,'min');
  const tick=(t2:number)=>indexAt([{x:0,b:{t:kst(30,10,0),t2}}],'tick',30,mins)[0]?.v;
  expect(tick(kst(30,10,3)+5000)).toBe(7);
  expect(tick(kst(30,10,4))).toBe(8);
});
it('measures a futures day row against the row before it and says coarse bars',()=>{
  const fd=barPoints([{t:kst(28,0,0),c:10},{t:kst(29,0,0),c:20},{t:kst(30,0,0),c:30}],1,'day',true);
  const at=indexAt([{x:0,b:{t:kst(31,8,0)}}],'min',1,fd,fd)[0];
  expect(at).toMatchObject({v:30,ref:20,held:true,when:'12-30 일봉 종가'});
  const ten=barPoints([{t:kst(30,10,0),c:1}],10,'min');
  expect(indexAt([{x:0,b:{t:kst(30,10,12)}}],'min',1,ten)[0]).toMatchObject({held:false,when:'10분봉 값'});
});
it('puts the box on the cursor bar when tick bars share a start second',()=>{
  const t0=kst(30,10,0), slots=[{x:10,b:{t:t0,t2:t0}},{x:90,b:{t:t0,t2:t0+120000}}];
  const html=renderToStaticMarkup(createElement(MarketPanes,{code:'005930',kind:'tick',n:30,slots,left:0,width:800,top:0,height:400,cursor:t0,cursorI:1,
    data:{ok:true,series:[barPoints([{t:t0-60000,c:5},{t:t0,c:6}],1,'min'),[],[]],refs:[],flows:[],errors:[]}}));
  expect(html).toContain('cx="90"');
  expect(html).not.toContain('cx="10"');
});
// [2027-01-01] r018 chart_context `older` (AutoBotH only)
import {withOlder} from '../src/renderer/src/components/ChartContext';
it('puts the older bars of the server in front of the 1-minute index bars',()=>{
  const d={ok:true,flows:[],errors:['','',''],series:[[{t:kst(30,15,30),c:3}],[],[{t:kst(30,15,30),c:9}]],
    older:[{min10:[{t:kst(30,10,0),c:2},{t:kst(30,15,30),c:99}],min60:[],day:[{t:kst(29,0,0),c:1}],error:''},{error:'KIS: rate_busy'},{day:[{t:kst(28,0,0),c:8}]}]};
  const r=withOlder(d);
  expect(r.series.map(s=>s.map(p=>p.c))).toEqual([[1,2,3],[],[8,9]]);
  expect(r.refs?.[0].map(p=>p.c)).toEqual([1]);
  expect(r.errors[1]).toBe('이전 구간 KIS: rate_busy');
  // an older server sends no `older`
  expect(withOlder({...d,older:undefined}).series[0].map(p=>p.c)).toEqual([3]);
});
