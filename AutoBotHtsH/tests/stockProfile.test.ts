/*
 * Update log
 * - [2026-12-29] type=test owner=claude - stock info window: page parsers, customer sentences, the rule summary, StockProfiles (one
 *   failing source keeps the others, reuse, theme list kept on disk, a refusing site stops the theme read)
 */
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { StockProfiles, summarizeProfile } from '../src/main/stockProfile';
import { investorPct } from '../src/shared/investor';
import { assessStock, customerLines, eokText, parseCompany, parseDartList, parseDartTree, parseFinance, parseIntegration, toNum, yoy, yoyText, type AssessInput, type StockProfile } from '../src/shared/stockProfile';

const fin = (cols: [string, boolean?][], rows: Record<string, (string | undefined)[]>) => ({
  financeInfo: {
    trTitleList: cols.map(([key, est]) => ({ key, title: `${key.slice(0, 4)}.${key.slice(4)}.`, isConsensus: est ? 'Y' : 'N' })),
    rowList: Object.entries(rows).map(([title, v]) => ({ title, columns: Object.fromEntries(cols.map(([k], i) => [k, { value: v[i] ?? '-' }])) })),
  },
});
const Q = fin([['202509'], ['202606'], ['202609'], ['202612', true]], { 매출액: ['1,000', '1,100', '1,300', '-'], 영업이익: ['100', '90', '150', '-'], 부채비율: ['80', '85', '90', '-'] });
const QF = fin([['202509'], ['202609'], ['202612', true]], { 매출액: ['1,000', '1,300', '900'], 영업이익: ['100', '150', '-9'], ROE: ['9', '12.5', '-1'], 영업이익률: ['8', '9.1', '-1'], 부채비율: ['80', '90', '-'] });
const A = fin([['202412'], ['202512']], { 영업이익: ['300', '400'], ROE: ['9', '12.5'], 영업이익률: ['8', '9.1'] });
const DETAIL = `<table id="cTB201"><thead><tr><th>항목</th></tr></thead><tr><th>본사주소</th><td colspan="3"> 서울 </td></tr><tr><th>대표이사</th><td>가나</td><th>계열</th><td></td></tr></table>
<table id="cTB203"><thead><tr><th>제품명</th><th>구성비</th></tr></thead><tbody><tr><th title="x"><span>A&amp;B</span></th><td>60.5</td></tr><tr><th>기타</th><td>39.5</td></tr></tbody></table><p>주요제품 매출구성(2026 / 09)</p>
<table id="cTB210"><tbody><tr><td>2026/03/09</td><td><div>전환사채 전환 국내</div></td><td>1,000</td><td>2</td></tr></tbody></table>
<table id="cTB211"><tbody><tr><td>자회사</td><td>100.00</td><td></td><td></td></tr></tbody></table>`;
const MAIN = `<dt class="line-left">KOSPI : 코스피 전기·전자</dt><dt>WICS : 전기장비</dt><dt>PER <b class="num">10.0</b></dt><dt>업종PER <b class="num">30.0</b></dt><dt>PBR <b class="num">0.9</b></dt><li class="dot_cmp" data-cd="1">전선을 만듦.</li>`;
const NODE = (text: string, id: number) => `node1['text'] = "${text}"; node1['id'] = "x"; node1['rcpNo'] = "20261109000022"; node1['dcmNo'] = "11"; node1['eleId'] = "${id}"; node1['offset'] = "5"; node1['length'] = "9"; node1['dtd'] = "dart4.xsd";`;

describe('stock profile parsers', () => {
  it('numbers', () => {
    expect([toNum('1,234원'), toNum('6.18배'), toNum('11조 5,739억'), toNum('-'), toNum('N/A'), toNum('-128.07배')]).toEqual([1234, 6.18, 115739, undefined, undefined, -128.07]);
    expect([eokText(123456), eokText(-250), eokText(1500000)]).toEqual(['+1,235억', '-2.5억', '+1.5조']);
  });
  it('results: an estimate column without values is dropped; the same quarter a year before is compared', () => {
    const t = parseFinance(Q)!;
    expect(t.cols.map((c) => c.key)).toEqual(['202509', '202606', '202609']);
    expect(yoy(t, '매출액')).toEqual({ now: 1300, before: 1000, at: '2026.09' });
    expect(parseFinance({})).toBeNull();
    expect([yoyText({ now: 130, before: 100 }), yoyText({ now: 5, before: -5 }), yoyText({ now: -5, before: 5 }), yoyText({ now: -9, before: -5 })]).toEqual(['+30.0%', '흑자 전환', '적자 전환', '적자 확대']);
  });
  it('company page, also an empty one (ETF)', () => {
    const c = parseCompany(MAIN, DETAIL);
    expect(c).toMatchObject({ krxSector: '코스피 전기·전자', wics: '전기장비', per: 10, pbr: 0.9, indPer: 30, summary: ['전선을 만듦.'], productsAt: '2026.09' });
    expect(c.products).toEqual([{ name: 'A&B', pct: 60.5 }, { name: '기타', pct: 39.5 }]);
    expect(c.facts).toEqual([{ label: '본사주소', value: '서울' }, { label: '대표이사', value: '가나' }]);
    expect(c.capital).toEqual([{ date: '20260309', kind: '전환사채 전환 국내', shares: 1000 }]);
    expect(c.affiliates).toEqual([{ name: '자회사', pct: 100 }]);
    expect(parseCompany('', '')).toMatchObject({ summary: [], products: [], facts: [] });
    expect(parseIntegration(null)).toMatchObject({ reports: [], peers: [], target: undefined });
  });
  it('DART search answer, tree and customer sentences', () => {
    expect(parseDartList(`<a href="/dsaf001/main.do?rcpNo=20261109000022" title="x">\n분기보고서 \r\n (2026.09)</a>`)).toEqual({ rcpNo: '20261109000022', title: '분기보고서 (2026.09)' });
    expect(parseDartList('조회 결과가 없습니다')).toBeNull();
    expect(parseDartTree(NODE('II. 사업의 내용', 3))).toEqual([{ text: 'II. 사업의 내용', query: 'rcpNo=20261109000022&dcmNo=11&eleId=3&offset=5&length=9&dtd=dart4.xsd' }]);
    expect(customerLines('매출은 108.8% 늘었습니다. 앞 문장의 설명입니다 그리고 주요 매출처로는 가전자, 나전자 등이 있습니다.')).toEqual(['앞 문장의 설명입니다 그리고 주요 매출처로는 가전자, 나전자 등이 있습니다.']);
    expect(customerLines('④ 주요 거래처 확보\n현재 고객은 다모터스입니다.\n다음\n그다음')).toEqual(['④ 주요 거래처 확보 현재 고객은 다모터스입니다. 다음 그다음']);
    expect(customerLines('(4) 주요 매출처 현황 (단위: 백만원)\n매출 유형')).toEqual([]);
    expect(customerLines(`${'가'.repeat(200)} 라전자를 주요 고객사로 확보하고 있습니다.`)[0]).toMatch(/^….*라전자를 주요 고객사로 확보하고 있습니다\.$/);
    expect(customerLines('시장은 연평균 10% 이상 성장합니다.')).toEqual([]);
  });
});

const profile = (over: Partial<StockProfile> = {}): StockProfile => ({ ...parseCompany(MAIN, DETAIL), ...parseIntegration({ consensusInfo: { priceTargetMean: '13,000' } }), indPer: 30, code: '1', at: 0, finA: parseFinance(A), finQ: parseFinance(QF), dart: null, errors: [], ...over });
const sum = (f: number, i: number, days = 60) => ({ from: '', to: '', days, person: 0, foreign: 1, institution: 1, personAmt: 0, foreignAmt: f, institutionAmt: i });
const input = (over: Partial<AssessInput> = {}): AssessInput => ({ profile: profile(), price: 10000, per: 10, pbr: 0.9, m1: sum(500, 500), m3: sum(900, 100), pct3: 5, today: '20261229', ...over });

describe('rule summary', () => {
  it('grades with the numbers they are made of', () => {
    const a = assessStock(input());
    expect(a.cats.map((c) => c.grade)).toEqual(['good', 'good', 'good', 'good', 'good']);
    expect(a.positives.some((x) => x.includes('목표주가 13,000원') && x.includes('+30.0%'))).toBe(true);
    expect(a.negatives).toEqual(['최근 1년 주식 수 증가 1건 이상 (전환사채 전환), 1,000주 이상']);
  });
  it('loss, high PER, outflow', () => {
    const a = assessStock(input({ per: 60, m1: sum(-1, -1), m3: sum(-5, 1), loanRate: 6.2, warn: '단기과열 ', pct3: 80, profile: profile({ capital: [], finQ: parseFinance(fin([['202509'], ['202609']], { 매출액: ['100', '120'], 영업이익: ['-20', '-10'], ROE: ['1', '-3'], 부채비율: ['80', '90'] })) }) }));
    expect(a.cats.map((c) => c.grade)).toEqual(['mid', 'bad', 'good', 'bad', 'bad']);
    expect(a.negatives.length).toBe(6);
  });
  it('no data is no judgement; a financial company is not graded by debt', () => {
    const a = assessStock({ profile: null, m1: null, m3: null, today: '20261229' });
    expect(a.cats.every((c) => c.grade === 'na')).toBe(true);
    expect([a.positives, a.negatives]).toEqual([[], []]);
    expect(assessStock(input({ profile: profile({ wics: '손해보험' }) })).cats[2].grade).toBe('na');
  });
  it('one period only: a loss quarter shows its own numbers, an estimate is never compared', () => {
    const loss = profile({ finQ: parseFinance(fin([['202609']], { 영업이익: ['-61'], ROE: ['3'] })) });
    expect(assessStock(input({ profile: loss })).cats[1]).toMatchObject({ grade: 'bad', text: '영업적자: ROE 3.0%, 영업이익 -61억 (2026.09)' });
    expect(yoy(parseFinance(fin([['202509', true], ['202609']], { 영업이익: ['1', '2'] })), '영업이익')).toBeNull();
    const apart = fin([['202506'], ['202509'], ['202606'], ['202609']], { 매출액: ['100', '100', '300', '-'], 영업이익: ['1', '10', '1', '12'] });
    expect(assessStock(input({ profile: profile({ finQ: parseFinance(apart) }) })).cats[0].text).not.toContain('매출');
  });
  it('short history, unknown sector, negative equity, future or unknown share changes', () => {
    const short = assessStock(input({ m1: sum(5, 5, 1), m3: sum(5, 5, 1), pct3: 90 }));
    expect(short.cats[4].grade).toBe('na');
    expect(short.negatives.some((x) => x.includes('단기 상승'))).toBe(false);
    expect(assessStock(input({ profile: profile({ wics: undefined, krxSector: undefined }) })).cats[2].grade).toBe('na');
    expect(assessStock(input({ profile: profile({ wics: undefined, krxSector: undefined }), sector: '보험' })).cats[2].text).toContain('금융업');
    expect(assessStock(input({ profile: profile({ finQ: parseFinance(fin([['202609']], { 영업이익: ['1'], 부채비율: ['-300'] })) }) })).cats[2]).toMatchObject({ grade: 'bad' });
    const cap = [{ date: '20270104', kind: '전환사채 전환', shares: 5 }, { date: '20261201', kind: '유상증자' }];
    expect(assessStock(input({ profile: profile({ capital: cap }) })).negatives).toEqual([]);
  });
  it('period price change', () => {
    const r = (date: string, close: number, change: number) => ({ date, close, change, person: 0, foreign: 0, institution: 0 });
    expect(investorPct([r('20261229', 121, 11), r('20261228', 110, 10)], 1)).toBeCloseTo(21);
    expect(investorPct([], 1)).toBeNull();
  });
});

describe('StockProfiles', () => {
  const setup = (over: (url: string) => string | null = () => null) => {
    const dir = mkdtempSync(join(tmpdir(), 'pf-'));
    const asked: string[] = [];
    let now = Date.UTC(2026, 11, 29);
    const fetchFn = (async (u: string) => {
      asked.push(u);
      const own = over(u);
      if (own === 'FAIL') return new Response('', { status: 500 });
      const body =
        own ??
        (u.includes('/stocks/theme?') ? JSON.stringify({ totalCount: 2, groups: [{ no: 1, name: '전선', changeRate: '1.5' }, { no: 2, name: '철도', changeRate: '-1' }] })
        : u.includes('/stocks/theme/1?') ? JSON.stringify({ totalCount: 1, themeDescription: '설명', stocks: [{ itemCode: '006340' }], themeItemInfoMap: { '006340': '전선 제조' } })
        : u.includes('/stocks/theme/2?') ? JSON.stringify({ totalCount: 0, stocks: [] })
        : u.includes('/integration') ? JSON.stringify({ stockName: '가나전선', totalInfos: [] })
        : u.includes('/annual') ? JSON.stringify(A)
        : u.includes('/quarter') ? JSON.stringify(Q)
        : u.includes('c1010001') ? MAIN
        : u.includes('c1020001') ? DETAIL
        : u.includes('detailSearch') ? '<a href="?rcpNo=20261109000022">분기보고서 (2026.09)</a>'
        : u.includes('main.do') ? NODE('II. 사업의 내용', 3) + NODE('1. 사업의 개요', 4)
        : '<p>1. 사업의 개요</p><p>전선을 만드는 회사이며 여러 제품이 있습니다. 주요 고객은 가나전력과 다라건설이며 장기 계약을 맺고 있습니다.</p>');
      return new Response(body, { status: 200 });
    }) as unknown as typeof fetch;
    const mk = () => new StockProfiles({ themePath: () => join(dir, 'c', 'themes.json'), log: () => undefined, fetchFn, now: () => now });
    return { dir, asked, mk, add: (ms: number) => (now += ms) };
  };
  it('puts the sources together and reuses the answer', async () => {
    const t = setup();
    const s = t.mk();
    const [p, same] = await Promise.all([s.get('006340'), s.get('006340')]);
    expect(same).toBe(p);
    expect(p.errors).toEqual([]);
    expect(p.dart?.customers).toEqual(['주요 고객은 가나전력과 다라건설이며 장기 계약을 맺고 있습니다.']);
    expect(p.dart?.overview.startsWith('전선을 만드는')).toBe(true);
    const n = t.asked.length;
    await s.get('006340');
    expect(t.asked.length).toBe(n);
    await s.get('006340', true);
    expect(t.asked.length).toBe(n * 2);
    rmSync(t.dir, { recursive: true });
  });
  it('a failing source is named, the others are shown, and it is asked again after a minute', async () => {
    const t = setup((u) => (u.includes('dart.fss') ? 'FAIL' : null));
    const s = t.mk();
    const p = await s.get('006340');
    expect([p.errors, p.dart, p.products.length]).toEqual([['DART 공시'], null, 2]);
    const n = t.asked.length;
    t.add(61_000);
    await s.get('006340');
    expect(t.asked.length).toBeGreaterThan(n);
    rmSync(t.dir, { recursive: true });
  });
  it('themes with their reason, kept on disk for a week', async () => {
    const t = setup();
    expect(await t.mk().themesOf('006340')).toEqual([{ no: 1, name: '전선', desc: '설명', reason: '전선 제조', rate: 1.5 }]);
    expect(JSON.parse(readFileSync(join(t.dir, 'c', 'themes.json'), 'utf8')).themes.length).toBe(2);
    t.asked.length = 0;
    expect((await t.mk().themesOf('006340')).length).toBe(1);
    expect(t.asked.filter((u) => u.includes('/stocks/theme/')).length).toBe(0);
    rmSync(t.dir, { recursive: true });
  });
  it('a refused theme read is an error, not an empty list', async () => {
    const t = setup((u) => (u.includes('/stocks/theme/') ? 'FAIL' : null));
    await expect(t.mk().themesOf('006340')).rejects.toThrow('테마 목록');
    rmSync(t.dir, { recursive: true });
  });
  it('a changed answer is a failed source, not an empty one', async () => {
    const t = setup((u) => (u.includes('/annual') ? '{"x":1}' : u.includes('c1010001') ? 'x'.repeat(2000) : null));
    const p = await t.mk().get('006340');
    expect(p.errors.sort()).toEqual(['기업정보', '네이버 실적']);
    expect([p.finA, p.finQ === null, p.products.length]).toEqual([null, false, 2]);
    rmSync(t.dir, { recursive: true });
  });
  it('only a preferred stock takes the report of the common stock', async () => {
    const none = (name: string) => setup((u) => (u.includes('detailSearch') ? '조회 결과가 없습니다.' : u.includes('/integration') ? JSON.stringify({ stockName: name, totalInfos: [] }) : null));
    for (const [name, code, n] of [['가나전선우', '006345', 2], ['가나ETF', '006345', 1], ['가나전선', '006340', 1]] as const) {
      const t = none(name);
      expect((await t.mk().get(code)).dart).toBeNull();
      expect(t.asked.filter((u) => u.includes('detailSearch')).length).toBe(n);
      rmSync(t.dir, { recursive: true });
    }
  });
  it('a list with one theme missing is shown and read again after an hour', async () => {
    const many = JSON.stringify({ totalCount: 41, groups: Array.from({ length: 40 }, (_, i) => ({ no: i + 1, name: `t${i + 1}` })) });
    const t = setup((u) => (u.includes('/stocks/theme?') ? many : /\/stocks\/theme\/(?!1\?)/.test(u) ? '{"totalCount":0,"stocks":[]}' : null));
    const s = t.mk();
    const reads = () => t.asked.filter((u) => u.includes('/stocks/theme/')).length;
    expect((await s.themesOf('006340')).length).toBe(1);
    t.add(50 * 60_000);
    await s.themesOf('006340');
    expect(reads()).toBe(40);
    t.add(20 * 60_000);
    await s.themesOf('006340');
    await new Promise((r) => setTimeout(r, 30));
    expect(reads()).toBe(80);
    rmSync(t.dir, { recursive: true });
  });
  it('the newest quarter without a profit is not judged by an older one', () => {
    const f = fin([['202606'], ['202609']], { 매출액: ['1', '2'], 영업이익: ['5', '-'], ROE: ['12', '-'], 부채비율: ['50', '-20'] });
    const c = assessStock(input({ profile: profile({ finQ: parseFinance(f) }) })).cats;
    expect([c[1].grade, c[2].grade]).toEqual(['na', 'bad']);
  });
  it('a failed theme read is not repeated for five minutes', async () => {
    let bad = '/stocks/theme/';
    const t = setup((u) => (u.includes(bad) ? '{}' : null));
    const s = t.mk();
    await expect(s.themesOf('006340')).rejects.toThrow();
    const n = t.asked.filter((u) => u.includes('/stocks/theme/')).length;
    await expect(s.themesOf('006340')).rejects.toThrow('5분');
    expect(t.asked.filter((u) => u.includes('/stocks/theme/')).length).toBe(n);
    bad = 'nothing';
    t.add(6 * 60_000);
    expect((await s.themesOf('006340')).length).toBe(1);
    rmSync(t.dir, { recursive: true });
  });
  it('Gemini answer is checked', async () => {
    const ans = (text: string) => (async () => new Response(JSON.stringify({ candidates: [{ content: { parts: [{ text }] } }] }))) as unknown as typeof fetch;
    expect(await summarizeProfile('k', 'm', 'f', ans('{"overview":"요약","focus":["a",3],"positives":"x"}'))).toEqual({ overview: '요약', focus: ['a'], positives: [], negatives: [], checks: [] });
    await expect(summarizeProfile('k', 'm', 'f', ans('no json'))).rejects.toThrow('읽을 수 없습니다');
    await expect(summarizeProfile('k', 'm', 'f', ans('null'))).rejects.toThrow('요약이 없습니다');
  });
});
