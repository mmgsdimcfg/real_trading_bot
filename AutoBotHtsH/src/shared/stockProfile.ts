// Update log
// - [2026-12-29] type=feat owner=claude (user 2026-12-29: the stock info window as one overall view) - types, the pure parsers of the
//   public pages (Naver mobile JSON, the company page of wisereport, DART report text) and assessStock(): a rule-based summary with the
//   numbers it is made of. Display only: nothing here is read by the bot or by the order window

import type { InvestorSum } from './investor';
import { normalizeNewsTitle, type NewsItem } from './news';

export interface FinTable {
  cols: { key: string; title: string; est: boolean }[];
  rows: { title: string; values: (number | null)[] }[];
}
export interface ReportRow {
  id: string;
  title: string;
  broker: string;
  /** YYYYMMDD */
  date: string;
  brief?: string;
  url?: string;
}
export interface PeerRow {
  code: string;
  name: string;
  price?: number;
  pct?: number;
  capEok?: number;
}
export interface DartInfo {
  title: string;
  url: string;
  overview: string;
  customers: string[];
}
export interface CompanyPage {
  krxSector?: string;
  wics?: string;
  per?: number;
  pbr?: number;
  indPer?: number;
  summary: string[];
  products: { name: string; pct: number }[];
  productsAt?: string;
  facts: { label: string; value: string }[];
  history: { date: string; text: string }[];
  capital: { date: string; kind: string; shares?: number }[];
  affiliates: { name: string; pct?: number }[];
}
export interface StockProfile extends CompanyPage {
  code: string;
  at: number;
  eps?: number;
  bps?: number;
  divYield?: number;
  dps?: number;
  cnsPer?: number;
  target?: number;
  recomm?: number;
  consensusAt?: string;
  finA: FinTable | null;
  finQ: FinTable | null;
  reports: ReportRow[];
  peers: PeerRow[];
  dart: DartInfo | null;
  /** sources that did not answer */
  errors: string[];
}
export interface ThemeRef {
  no: number;
  name: string;
  desc: string;
  /** why this stock belongs to the theme (Naver) */
  reason: string;
  /** today's average change of the theme, % */
  rate?: number;
}
export interface ProfileAi {
  overview: string;
  focus: string[];
  positives: string[];
  negatives: string[];
  checks: string[];
}

/** '1,234원' / '6.18배' / '11조 5,739억' (조/억 -> 억) / '-' / 'N/A' */
export function toNum(v: unknown): number | undefined {
  const s = String(v ?? '').replace(/,/g, '').trim();
  const jo = /^(-?\d+(?:\.\d+)?)조(?:\s*(\d+(?:\.\d+)?)억)?/.exec(s);
  if (jo) return Number(jo[1]) * 10000 + Number(jo[2] || 0);
  const m = /^[+-]?\d+(?:\.\d+)?/.exec(s);
  return m ? Number(m[0]) : undefined;
}

type Obj = Record<string, unknown>;
const obj = (v: unknown): Obj => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : {});
const arr = (v: unknown): Obj[] => (Array.isArray(v) ? v.map(obj) : []);
const str = (v: unknown) => (typeof v === 'string' || typeof v === 'number' ? String(v).trim() : '');

export function parseFinance(j: unknown): FinTable | null {
  const f = obj(obj(j).financeInfo);
  const cols = arr(f.trTitleList).map((c) => ({ key: str(c.key), title: str(c.title).replace(/\.$/, ''), est: c.isConsensus === 'Y' }));
  if (!cols.length) return null;
  const rows = arr(f.rowList)
    .map((r) => ({ title: str(r.title), values: cols.map((c) => toNum(obj(obj(r.columns)[c.key]).value) ?? null) }))
    .filter((r) => r.values.some((v) => v !== null));
  if (!rows.length) return null;
  // a consensus column without any estimate says nothing
  const keep = cols.map((c, i) => !c.est || rows.some((r) => r.values[i] !== null));
  return { cols: cols.filter((_, i) => keep[i]), rows: rows.map((r) => ({ title: r.title, values: r.values.filter((_, i) => keep[i]) })) };
}

export function parseIntegration(j: unknown): Pick<StockProfile, 'eps' | 'bps' | 'per' | 'pbr' | 'divYield' | 'dps' | 'cnsPer' | 'target' | 'recomm' | 'consensusAt' | 'reports' | 'peers'> {
  const o = obj(j);
  const info = new Map(arr(o.totalInfos).map((t) => [str(t.code), t.value]));
  const c = obj(o.consensusInfo);
  return {
    per: toNum(info.get('per')),
    pbr: toNum(info.get('pbr')),
    eps: toNum(info.get('eps')),
    bps: toNum(info.get('bps')),
    divYield: toNum(info.get('dividendYieldRatio')),
    dps: toNum(info.get('dividend')),
    cnsPer: toNum(info.get('cnsPer')),
    target: toNum(c.priceTargetMean) || undefined,
    recomm: toNum(c.recommMean) || undefined,
    consensusAt: str(c.createDate) || undefined,
    reports: arr(o.researches).map((r) => ({ id: str(r.id), title: str(r.tit), broker: str(r.bnm), date: str(r.wdt) })).filter((r) => r.id && r.title),
    peers: arr(o.industryCompareInfo)
      .map((p) => ({ code: str(p.itemCode), name: str(p.stockName), price: toNum(p.closePrice), pct: toNum(p.fluctuationsRatio), capEok: (toNum(p.marketValue) ?? NaN) / 100 }))
      .filter((p) => p.code && p.name),
  };
}

/** one page of Naver's theme stocks: description and the reason of each stock */
export function parseTheme(j: unknown): { desc: string; items: Record<string, string>; total: number } {
  const o = obj(j);
  const why = obj(o.themeItemInfoMap);
  const items: Record<string, string> = {};
  for (const s of arr(o.stocks)) if (str(s.itemCode)) items[str(s.itemCode)] = str(why[str(s.itemCode)]);
  return { desc: str(o.themeDescription), items, total: toNum(o.totalCount) ?? 0 };
}
export function parseThemeList(j: unknown): { total: number; groups: { no: number; name: string; rate?: number }[] } {
  const o = obj(j);
  return {
    total: toNum(o.totalCount) ?? 0,
    groups: arr(o.groups).map((g) => ({ no: Number(g.no), name: str(g.name), rate: toNum(g.changeRate) })).filter((g) => Number.isInteger(g.no) && g.name),
  };
}

const ENT: Record<string, string> = { nbsp: ' ', amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };
/** html -> text; block ends become line breaks */
export function htmlText(html: string): string {
  return html
    .replace(/<(script|style)\b[\s\S]*?<\/\1>/gi, ' ')
    .replace(/<br\s*\/?>|<\/(p|tr|div|h\d|li|dt|dd)>/gi, '\n')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&(?:#x([0-9a-f]+)|#(\d+)|([a-z]+));/gi, (m, h, d, n) => {
      if (n) return ENT[String(n).toLowerCase()] ?? m;
      const c = h ? parseInt(h, 16) : Number(d);
      return c > 0 && c <= 0x10ffff ? String.fromCodePoint(c) : '';
    })
    .replace(/[^\S\n]+/g, ' ')
    .replace(/ ?\n ?/g, '\n')
    .replace(/\n{2,}/g, '\n')
    .trim();
}
const cell = (h: string) => htmlText(h).replace(/\s+/g, ' ').trim();

/** cells of the table with this id, row by row ([] when the page has none) */
function tableRows(html: string, id: string): string[][] {
  const t = new RegExp(`<table[^>]*id="${id}"[\\s\\S]*?</table>`).exec(html)?.[0] || '';
  const body = t.replace(/<thead[\s\S]*?<\/thead>/, '');
  return [...body.matchAll(/<tr[\s\S]*?<\/tr>/g)].map((r) => [...r[0].matchAll(/<t[hd]\b[^>]*>([\s\S]*?)<\/t[hd]>/g)].map((c) => cell(c[1])));
}
const day8 = (s: string) => s.replace(/\D/g, '');

/** wisereport c1010001 (기업현황) + c1020001 (기업개요) */
export function parseCompany(main: string, detail: string): CompanyPage {
  const any = main || detail;
  const b = (label: string) => toNum(new RegExp(`${label}\\s*<b class="num">([^<]*)</b>`).exec(any)?.[1]);
  const dt = (re: RegExp) => cell(re.exec(any)?.[1] || '') || undefined;
  const facts: CompanyPage['facts'] = [];
  for (const r of tableRows(detail, 'cTB201')) for (let i = 0; i + 1 < r.length; i += 2) if (r[i] && r[i + 1]) facts.push({ label: r[i], value: r[i + 1] });
  const affiliates: CompanyPage['affiliates'] = [];
  for (const r of tableRows(detail, 'cTB211')) for (let i = 0; i + 1 < r.length; i += 2) if (r[i]) affiliates.push({ name: r[i], pct: toNum(r[i + 1]) });
  const histTable = /<table[^>]*id="([^"]+)"[^>]*>\s*(?:<!--[\s\S]*?-->\s*)?<caption[^>]*>\s*최근연혁/.exec(detail)?.[1];
  return {
    krxSector: dt(/<dt[^>]*>((?:KOSPI|KOSDAQ|KONEX)\s*:[^<]*)<\/dt>/)?.replace(/^.*?:\s*/, ''),
    wics: dt(/<dt[^>]*>WICS\s*:([^<]*)<\/dt>/),
    per: b('(?<!업종)PER'),
    pbr: b('PBR'),
    indPer: b('업종PER'),
    summary: [...main.matchAll(/<li class="dot_cmp"[^>]*>([\s\S]*?)<\/li>/g)].map((m) => cell(m[1])).filter(Boolean),
    products: tableRows(detail, 'cTB203')
      .map((r) => ({ name: r[0] || '', pct: toNum(r[1]) }))
      .filter((r): r is { name: string; pct: number } => !!r.name && r.pct !== undefined),
    productsAt: /주요제품 매출구성\s*\((\d{4})\s*\/\s*(\d{2})\)/.exec(htmlText(detail))?.slice(1, 3).join('.'),
    facts,
    history: (histTable ? tableRows(detail, histTable) : [])
      .map((r) => ({ date: r[0] || '', text: r[1] || '' }))
      .filter((r) => /^\d{4}\/\d{2}/.test(r.date) && r.text),
    capital: tableRows(detail, 'cTB210')
      .map((r) => ({ date: day8(r[0] || ''), kind: r[1] || '', shares: toNum(r[2]) }))
      .filter((r) => r.date.length === 8 && r.kind),
    affiliates,
  };
}

/** DART: newest periodic report of a search answer */
export function parseDartList(html: string): { rcpNo: string; title: string } | null {
  const m = /rcpNo=(\d{14})[^>]*>([\s\S]*?보고서[\s\S]*?)<\/a>/.exec(html);
  return m ? { rcpNo: m[1], title: cell(m[2]) } : null;
}
export interface DartNode {
  text: string;
  query: string;
}
/** DART: the document tree of a report page */
export function parseDartTree(html: string): DartNode[] {
  const out: DartNode[] = [];
  for (const part of html.split(/\['text'\]\s*=\s*/).slice(1)) {
    const text = /^"([^"]*)"/.exec(part)?.[1];
    const f = (k: string) => new RegExp(`\\['${k}'\\]\\s*=\\s*"([^"]*)"`).exec(part)?.[1] || '';
    const q = ['rcpNo', 'dcmNo', 'eleId', 'offset', 'length', 'dtd'].map((k) => [k, f(k)] as const);
    if (text && q.slice(0, 5).every(([, v]) => /^\d+$/.test(v)) && /^[\w.]+$/.test(q[5][1])) out.push({ text, query: q.map(([k, v]) => `${k}=${v}`).join('&') });
  }
  return out;
}

const CUST = /주요\s?(고객|매출처|거래처|납품처|수요처|판매처)|(고객|매출처|거래처)[^.\n]{0,60}10\s?%\s?(이상|를 초과)/;
/** the sentences of a report that name the main customers (as written, at most `max`) */
export function customerLines(text: string, max = 3): string[] {
  const lines = text.split('\n').map((l) => l.replace(/\s+/g, ' ').trim()).filter(Boolean);
  const out: string[] = [];
  for (let i = 0; i < lines.length && out.length < max; i++) {
    const m = CUST.exec(lines[i]);
    if (!m) continue;
    let s: string;
    if (lines[i].length < 45) s = [lines[i], ...lines.slice(i + 1, i + 4)].join(' '); // a heading: its text follows
    else {
      const from = lines[i].lastIndexOf('. ', m.index) + 1; // start of the sentence (a decimal point is not an end)
      s = m.index - from > 160 ? `…${lines[i].slice(m.index - 160)}` : lines[i].slice(from);
    }
    s = s.trim();
    if (/단위\s*:/.test(s.slice(0, 60))) continue; // the heading of a table
    if (s.length > 280) s = `${s.slice(0, 280)}…`;
    const key = s.replace(/\W/g, '').slice(-60) || s.slice(-60);
    if (!out.some((x) => x.includes(s.slice(0, 40)) || (x.replace(/\W/g, '').slice(-60) || x.slice(-60)) === key)) out.push(s);
  }
  return out;
}

// ---- rule-based summary ----
export type Grade = 'good' | 'mid' | 'bad' | 'na';
export interface Assessment {
  cats: { key: string; label: string; grade: Grade; text: string }[];
  positives: string[];
  negatives: string[];
}
export interface AssessInput {
  profile: StockProfile | null;
  price?: number;
  per?: number;
  pbr?: number;
  w52High?: number;
  w52Low?: number;
  warn?: string;
  /** KRX sector of the quote - used when the company page did not answer */
  sector?: string;
  /** credit balance rate, % */
  loanRate?: number;
  m1: InvestorSum | null;
  m3: InvestorSum | null;
  /** price change of the last 3 months, % */
  pct3?: number | null;
  /** YYYYMMDD */
  today: string;
}

const p1 = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(1)}%`;
/** million KRW -> 억 / 조 text */
export const eokText = (mil: number) => {
  const e = mil / 100;
  const a = Math.abs(e);
  const s = e < 0 ? '-' : '+';
  return a >= 10000 ? `${s}${(a / 10000).toFixed(1)}조` : `${s}${a >= 10 ? Math.round(a).toLocaleString('ko-KR') : a.toFixed(1)}억`;
};
const rowOf = (t: FinTable | null, title: string) => t?.rows.find((r) => r.title === title)?.values;
/** newest reported (not estimated) value */
export function lastActual(t: FinTable | null, title: string): { v: number; at: string; i: number } | null {
  const vals = rowOf(t, title);
  if (!t || !vals) return null;
  for (let i = t.cols.length - 1; i >= 0; i--) if (!t.cols[i].est && vals[i] !== null) return { v: vals[i]!, at: t.cols[i].title, i };
  return null;
}
/** newest reported quarter against the same quarter a year before */
export function yoy(t: FinTable | null, title: string): { now: number; before: number; at: string } | null {
  const n = lastActual(t, title);
  if (!t || !n) return null;
  const key = t.cols[n.i].key;
  const j = t.cols.findIndex((c) => !c.est && c.key === `${Number(key.slice(0, 4)) - 1}${key.slice(4)}`);
  const before = j < 0 ? null : rowOf(t, title)![j];
  return before === null || before === undefined ? null : { now: n.v, before, at: n.at };
}
/** ROE / margin / operating profit / debt ratio of ONE period: the newest reported quarter (its ROE covers four quarters), else year */
export function newestPeriod(p: StockProfile | null): { at: string; roe: number | null; margin: number | null; op: number | null; debt: number | null } | null {
  for (const t of [p?.finQ, p?.finA]) {
    if (!t) continue;
    for (let i = t.cols.length - 1; i >= 0; i--) {
      if (t.cols[i].est) continue;
      const v = (title: string) => rowOf(t, title)?.[i] ?? null;
      const r = { at: t.cols[i].title, roe: v('ROE'), margin: v('영업이익률'), op: v('영업이익'), debt: v('부채비율') };
      if (r.roe !== null || r.op !== null || r.debt !== null || v('매출액') !== null) return r; // missing values of it stay unjudged
    }
  }
  return null;
}
export function yoyText(y: { now: number; before: number }): string {
  if (y.before <= 0) return y.now > 0 ? '흑자 전환' : y.now > y.before ? '적자 축소' : y.now === y.before ? '적자 지속' : '적자 확대';
  return y.now < 0 ? '적자 전환' : p1((y.now / y.before - 1) * 100);
}
/** fewest trading days of a full 1 / 3 months (holidays included): a shorter history is not judged as that period */
export const FULL_DAYS = { m1: 15, m3: 50 } as const;

export function assessStock(a: AssessInput): Assessment {
  const p = a.profile;
  const pos: string[] = [];
  const neg: string[] = [];
  const cats: Assessment['cats'] = [];
  const add = (key: string, label: string, grade: Grade, text: string) => cats.push({ key, label, grade, text });

  // growth: the newest quarter against a year before
  const op = yoy(p?.finQ ?? null, '영업이익');
  const s0 = yoy(p?.finQ ?? null, '매출액');
  const sales = op && s0 && s0.at !== op.at ? null : s0; // one quarter for both
  if (op || sales) {
    const st = sales ? yoyText(sales) : '';
    const ot = op ? yoyText(op) : '';
    const rate = (y: typeof op) => (y && y.before > 0 ? (y.now / y.before - 1) * 100 : null);
    const or = rate(op);
    const sr = rate(sales);
    const opUp = op ? (or !== null ? or >= 10 : op.now > 0) : false;
    const opDown = op ? (or !== null ? or <= -10 : op.now < op.before) : false;
    const text = [sales && `매출 ${st}`, op && `영업이익 ${ot}`].filter(Boolean).join(', ') + ` (${(op || sales)!.at}, 전년 같은 분기 대비)`;
    const g: Grade = opDown || (sr !== null && sr <= -10) ? 'bad' : opUp && (sr === null || sr >= 0) ? 'good' : 'mid';
    add('grow', '성장성', g, text);
    if (g === 'good') pos.push(`실적 성장: ${text}`);
    if (g === 'bad') neg.push(`실적 둔화: ${text}`);
  } else add('grow', '성장성', 'na', '비교할 분기 실적이 없습니다');

  const np = newestPeriod(p);
  if (np && (np.roe !== null || np.op !== null)) {
    const loss = (np.op ?? 0) < 0 || (np.roe ?? 0) < 0;
    const lossName = (np.op ?? 0) < 0 ? '영업적자' : '순손실';
    const text = [np.roe !== null && `ROE ${np.roe.toFixed(1)}%`, np.op !== null && `영업이익 ${np.op.toLocaleString('ko-KR')}억`, np.margin !== null && `영업이익률 ${np.margin.toFixed(1)}%`].filter(Boolean).join(', ') + ` (${np.at})`;
    const g: Grade = loss ? 'bad' : np.roe !== null && np.roe >= 10 ? 'good' : 'mid';
    add('profit', '수익성', g, loss ? `${lossName}: ${text}` : text);
    if (g === 'good') pos.push(`수익성 양호: ${text}`);
    if (g === 'bad') neg.push(`${lossName}: ${text}`);
  } else add('profit', '수익성', 'na', '실적 자료가 없습니다');

  const sector = `${p?.krxSector || a.sector || ''} ${p?.wics || ''}`.trim();
  if (/은행|보험|증권|금융|카드|캐피탈/.test(sector)) add('safe', '안정성', 'na', '금융업은 부채비율로 판단하지 않습니다');
  else if (np && np.debt !== null) {
    const text = `부채비율 ${np.debt.toFixed(0)}% (${np.at})`;
    const g: Grade = !sector ? 'na' : np.debt < 0 || np.debt > 200 ? 'bad' : np.debt <= 100 ? 'good' : 'mid';
    add('safe', '안정성', g, np.debt < 0 ? `자본 잠식 가능성: ${text}` : g === 'na' ? `${text}, 업종을 몰라 판단하지 않습니다` : text);
    if (g === 'good') pos.push(`재무 안정: ${text}`);
    if (g === 'bad') neg.push(np.debt < 0 ? `자본 잠식 가능성: ${text}` : `부채 부담: ${text}`);
  } else add('safe', '안정성', 'na', '부채비율 자료가 없습니다');

  const { per, pbr } = a;
  const ind = p?.indPer;
  if (per && per > 0 && ind && ind > 0) {
    const text = `PER ${per.toFixed(1)}배, 업종 평균 ${ind.toFixed(1)}배${pbr ? `, PBR ${pbr.toFixed(2)}배` : ''}`;
    const g: Grade = per <= ind * 0.7 ? 'good' : per >= ind * 1.5 ? 'bad' : 'mid';
    add('value', '가격 수준', g, text);
    if (g === 'good') pos.push(`업종보다 낮은 PER: ${text}`);
    if (g === 'bad') neg.push(`업종보다 높은 PER: ${text}`);
  } else add('value', '가격 수준', 'na', per !== undefined && per < 0 ? `적자로 PER 비교 불가${pbr ? `, PBR ${pbr.toFixed(2)}배` : ''}` : `PER 비교 자료 없음${pbr ? `, PBR ${pbr.toFixed(2)}배` : ''}`);

  const net = (s: InvestorSum | null) => {
    if (!s) return null;
    const amt = s.foreignAmt + s.institutionAmt;
    return Number.isFinite(amt) ? { v: amt, t: eokText(amt) } : { v: s.foreign + s.institution, t: `${(s.foreign + s.institution).toLocaleString('ko-KR')}주` };
  };
  const n1 = net(a.m1);
  const n3 = net(a.m3);
  if (n1 && n3 && a.m1!.days >= FULL_DAYS.m1 && a.m3!.days >= FULL_DAYS.m3) {
    const text = `외국인+기관 1개월 ${n1.t}, 3개월 ${n3.t}`;
    const g: Grade = n1.v > 0 && n3.v > 0 ? 'good' : n1.v < 0 && n3.v < 0 ? 'bad' : 'mid';
    add('flow', '수급', g, text);
    if (g === 'good') pos.push(`외국인·기관 순매수: ${text}`);
    if (g === 'bad') neg.push(`외국인·기관 순매도: ${text}`);
  } else add('flow', '수급', 'na', n1 ? `투자자 자료가 ${a.m3?.days ?? 0}거래일뿐이라 3개월을 판단하지 않습니다` : '투자자 자료를 기다리는 중이거나 없습니다');

  if (p?.target && a.price) {
    const up = (p.target / a.price - 1) * 100;
    const t = `증권사 평균 목표주가 ${p.target.toLocaleString('ko-KR')}원, 현재가 대비 ${p1(up)}`;
    if (up >= 20) pos.push(t);
    else if (up < 0) neg.push(t);
  }
  if (pbr && pbr > 0 && pbr < 1 && (np?.roe ?? 0) > 0) pos.push(`순자산보다 낮은 주가: PBR ${pbr.toFixed(2)}배`);
  if (p?.divYield && p.divYield >= 3) pos.push(`배당수익률 ${p.divYield.toFixed(2)}%`);
  const yearAgo = `${Number(a.today.slice(0, 4)) - 1}${a.today.slice(4)}`;
  const cb = (p?.capital || []).filter((c) => c.date >= yearAgo && c.date <= a.today && (c.shares || 0) > 0 && /전환|신주인수권|유상증자/.test(c.kind));
  const more = cb.length === p?.capital.filter((c) => c.date <= a.today).length ? ' 이상' : ''; // the page lists only the newest few
  if (cb.length) neg.push(`최근 1년 주식 수 증가 ${cb.length}건${more} (${[...new Set(cb.map((c) => c.kind.replace(/\s*(국내|해외)$/, '')))].join(', ')}), ${cb.reduce((s, c) => s + (c.shares || 0), 0).toLocaleString('ko-KR')}주${more}`);
  if (a.pct3 !== null && a.pct3 !== undefined && a.pct3 >= 50 && (a.m3?.days ?? 0) >= FULL_DAYS.m3) neg.push(`3개월 동안 ${p1(a.pct3)} 올라 단기 상승 부담`);
  if (a.price && a.w52High && a.w52Low && a.w52High > a.w52Low) {
    const at = ((a.price - a.w52Low) / (a.w52High - a.w52Low)) * 100;
    if (at <= 10) neg.push(`52주 최저가 부근 (범위의 ${at.toFixed(0)}% 위치)`);
  }
  if (a.loanRate !== undefined && a.loanRate >= 5) neg.push(`신용잔고율 ${a.loanRate.toFixed(2)}% (높은 편, 하락 때 반대매매 부담)`);
  if (a.warn?.trim()) neg.push(`시장 지정: ${a.warn.trim()}`);
  return { cats, positives: pos, negatives: neg };
}

/** newest distinct news of one tone */
export function newsOf(items: NewsItem[], tone: 'positive' | 'negative', max = 3): NewsItem[] {
  const seen = new Set<string>();
  return items
    .filter((n) => n.analysis?.sentiment === tone)
    .filter((n) => {
      const k = normalizeNewsTitle(n.title);
      return seen.has(k) ? false : (seen.add(k), true);
    })
    .slice(0, max);
}

/** the public facts of the window as text - what the optional AI summary is given */
export function profileFacts(name: string, code: string, p: StockProfile | null, a: Assessment, themes: ThemeRef[], news: NewsItem[]): string {
  const fin = (t: FinTable | null) =>
    t ? [`기간: ${t.cols.map((c) => c.title + (c.est ? '(예상)' : '')).join(' | ')}`, ...t.rows.filter((r) => /매출액|영업이익|당기순이익|ROE|부채비율/.test(r.title)).map((r) => `${r.title}: ${r.values.map((v) => v ?? '-').join(' | ')}`)].join('\n') : '';
  return [
    `종목: ${name}(${code}) / 업종: ${[p?.krxSector, p?.wics].filter(Boolean).join(' / ') || '-'}`,
    p?.summary.length ? `기업 개요: ${p.summary.join(' ')}` : '',
    p?.products.length ? `매출 구성: ${p.products.map((x) => `${x.name} ${x.pct}%`).join(', ')}` : '',
    p?.dart?.customers.length ? `주요 고객(공시): ${p.dart.customers.join(' / ')}` : '',
    themes.length ? `테마: ${themes.map((t) => `${t.name}${t.reason ? `(${t.reason})` : ''}`).join('; ')}` : '',
    fin(p?.finA ?? null) && `연간 실적(억원, %)\n${fin(p?.finA ?? null)}`,
    fin(p?.finQ ?? null) && `분기 실적(억원, %)\n${fin(p?.finQ ?? null)}`,
    `항목별 상태: ${a.cats.map((c) => `${c.label}=${c.text}`).join('; ')}`,
    p?.reports.length ? `증권사 리포트: ${p.reports.map((r) => `${r.date} ${r.broker} ${r.title}${r.brief ? ` - ${r.brief.slice(0, 200)}` : ''}`).join('\n')}` : '',
    news.length ? `최근 뉴스: ${news.slice(0, 15).map((n) => `${n.date} ${n.title}`).join('\n')}` : '',
  ]
    .filter(Boolean)
    .join('\n')
    .slice(0, 9000);
}
