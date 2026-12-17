import { it,expect } from 'vitest';
import { pointsOf, kst, grossVolumes } from '../src/shared/chartContext';
it('keeps buy and sell distinct from net volume, preserving missing fields',()=>{
  const g = grossVolumes({prsn_shnu_vol:'1,200',prsn_seln_vol:'800',prsn_ntby_qty:400,frgn_seln_vol:0,orgn_shnu_vol:''});
  expect(g).toEqual([{buy:1200,sell:800},{buy:null,sell:0},{buy:null,sell:null}]);
});
it('orders and deduplicates the most recent valid minutes in Korean time',()=>{
  expect(pointsOf([{t:2,c:2},{t:1,c:1},{t:2,c:3},{t:3,c:0}])).toEqual([{t:1,c:1},{t:2,c:3}]);
  expect(kst(Date.UTC(2026,11,16,16,10))).toBe('12/17 01:10');
});

import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MarketStrip } from '../src/renderer/src/components/MarketStrip';

it('renders three series, KST, delay and gross shares on the latest date',()=>{
  const pts = [{t:Date.UTC(2026,11,17,0),c:1000},{t:Date.UTC(2026,11,17,0,1),c:1001}];
  const html = renderToStaticMarkup(createElement(MarketStrip,{code:'005930',series:[pts,pts,pts],errors:[],
    flows:[{date:'20261216',gross:grossVolumes({prsn_shnu_vol:'99'})},
      {date:'20261217',gross:grossVolumes({prsn_shnu_vol:'12345',prsn_seln_vol:'7000',orgn_seln_vol:'0'})}]}));
  expect(html.match(/<polyline/g)).toHaveLength(3);
  for(const text of ['코스피','코스닥','나스닥100 선물','10분 지연','12/17 09:01','개인','외국인','기관','12,345','7,000']) expect(html).toContain(text);
});
it('shows partial errors and missing volumes without fabricating trades',()=>{
  const html = renderToStaticMarkup(createElement(MarketStrip,{code:'005930',series:[],flows:[{date:'20261217'}],errors:['조회 실패']}));
  expect(html).toContain('조회 실패');
  expect(html).toContain('수량 미제공');
  expect(html).not.toContain('ms-pair');
});
