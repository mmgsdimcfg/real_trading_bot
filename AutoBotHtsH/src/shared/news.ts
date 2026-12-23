/*
 * Update log
 * - [2026-12-24] type=feat owner=antigravity - Stock news & disclosure domain: multi-source item merging (KIS + Naver + KIND),
 *   related stock code extraction, Korean market rule-based sentiment/category/summary analyzer (with negation & overhang rules),
 *   investor flow summary builder, alert config defaults/merge and KakaoTalk formatter
 */

import type { IntraFlow } from './chartContext';
import type { InvestorDay, InvestorRow } from './market';

export type NewsSourceKind = 'kis' | 'naver_news' | 'naver_notice' | 'kind' | 'daum_news';
export type NewsSentiment = 'positive' | 'negative' | 'neutral';
export type NewsCategory =
  | '공시'
  | '수주/계약'
  | '실적'
  | '증자/채권'
  | '지배구조/임원'
  | '배당/자사주'
  | '기술/신약'
  | '시황/특징주'
  | '일반';

export interface NewsFlowSummary {
  price?: number;
  changePct?: number;
  intradayForeign?: number;
  intradayInst?: number;
  intradayGlobal?: number;
  intradayHms?: string;
  recentDays?: number;
  recentForeign?: number;
  recentInst?: number;
  recentPerson?: number;
  recentForeignAmt?: number;
  recentInstAmt?: number;
  summary: string;
}

export interface NewsAnalysis {
  sentiment: NewsSentiment;
  /** -100 (strong negative) .. +100 (strong positive) */
  score: number;
  confidence: 'high' | 'medium' | 'low';
  engine: 'rule' | 'gemini';
  summary: string;
  reasons: string[];
  category: NewsCategory;
}

export interface NewsItem {
  id: string;
  code: string;
  /** YYYYMMDD */
  date: string;
  /** HHMMSS (or HHMM00) */
  time: string;
  title: string;
  source: string;
  sourceKind: NewsSourceKind;
  isDisclosure: boolean;
  url?: string;
  /** [2026-12-24] API endpoint URL to fetch article/disclosure contents when different from external web `url` */
  bodyUrl?: string;
  officeId?: string;
  articleId?: string;
  summary?: string;
  body?: string;
  codes: string[];
  analysis?: NewsAnalysis;
}

export interface NewsFeedResult {
  items: NewsItem[];
  sources: { kis: number; naverNews: number; naverNotice: number; daumNews?: number };
  errors?: string[];
}

export interface NewsDetailResult {
  item: NewsItem;
  analysis: NewsAnalysis;
  flow?: NewsFlowSummary;
}

export interface NewsAlertConfig {
  enabled: boolean;
  tab: string;
  includeHoldings: boolean;
  pollSec: number;
  onlyDirectional: boolean;
  popup: boolean;
  autoCloseSec: number;
  sound: boolean;
  kakao: boolean;
  useGemini: boolean;
  geminiModel: string;
}

export interface NewsAlertItem {
  id: string;
  at: number;
  code: string;
  name: string;
  item: NewsItem;
  analysis: NewsAnalysis;
  flow?: NewsFlowSummary;
  read: boolean;
  kakao?: 'sent' | 'failed';
  kakaoError?: string;
}

export interface NewsWatcherStatus {
  enabled: boolean;
  state: 'off' | 'run' | 'idle';
  tab: string;
  codes: number;
  lastPass?: number;
  alerts: number;
  unread: number;
  hasGeminiKey: boolean;
  geminiKeyHint?: string;
  note?: string;
}

export const NEWS_ALERT_DEFAULTS: NewsAlertConfig = {
  enabled: false,
  tab: 'TEST',
  includeHoldings: true,
  pollSec: 60,
  onlyDirectional: true,
  popup: true,
  autoCloseSec: 10,
  sound: true,
  kakao: false,
  useGemini: false,
  geminiModel: 'gemini-2.5-flash',
};

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n));
const isNum = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);

export function mergeNewsAlertConfig(saved: unknown, base: NewsAlertConfig = NEWS_ALERT_DEFAULTS): NewsAlertConfig {
  const s = isObj(saved) ? saved : {};
  const bool = (k: keyof NewsAlertConfig) => (typeof s[k] === 'boolean' ? (s[k] as boolean) : (base[k] as boolean));
  const num = (k: keyof NewsAlertConfig, min: number, max: number) => {
    const v = s[k];
    return isNum(v) ? clamp(Math.round(v), min, max) : (base[k] as number);
  };
  const str = (k: keyof NewsAlertConfig) => {
    const v = s[k];
    return typeof v === 'string' && v.trim() ? v.trim() : (base[k] as string);
  };
  const model = str('geminiModel');
  return {
    enabled: bool('enabled'),
    tab: str('tab').slice(0, 20),
    includeHoldings: bool('includeHoldings'),
    pollSec: num('pollSec', 30, 600),
    onlyDirectional: bool('onlyDirectional'),
    popup: bool('popup'),
    autoCloseSec: num('autoCloseSec', 0, 300),
    sound: bool('sound'),
    kakao: bool('kakao'),
    useGemini: bool('useGemini'),
    geminiModel: /^[a-zA-Z0-9._-]+$/.test(model) ? model : base.geminiModel,
  };
}

export function sentimentLabel(s: NewsSentiment): string {
  return s === 'positive' ? '호재' : s === 'negative' ? '악재' : '중립';
}

export function sourceKindLabel(k: NewsSourceKind): string {
  switch (k) {
    case 'kind':
      return 'KRX KIND';
    case 'naver_notice':
      return '공시';
    case 'naver_news':
      return '네이버';
    case 'daum_news':
      return '다음';
    default:
      return 'KIS';
  }
}

/** Normalize a headline for cross-source deduplication (KIS vs Naver vs Daum vs KIND).
 *  Strips Korean Araea `ㆍ` (U+318D) as well because KIS uses `·` (U+00B7) while Naver/KOSCOM disclosures use `ㆍ`. */
export function normalizeNewsTitle(title: string): string {
  return String(title || '')
    .replace(/^\s*\[[^\]]{1,20}\]\s*/g, '')
    .replace(/\(\s*주\s*\)|주식회사|㈜/g, '')
    .replace(/[\u318d\u00b7ㆍ·]/g, '')
    .replace(/[^\p{L}\p{N}]+/gu, '')
    .toLowerCase();
}

/** Extract 6-digit KRX stock codes from headline/body text.
 *  Parenthesized codes like `(212560)` are accepted directly; bare 6-digit tokens require `isKnown` verification. */
export function extractStockCodes(text: string, isKnown?: (code: string) => boolean): string[] {
  const s = String(text || '');
  const out = new Set<string>();
  for (const m of s.matchAll(/\(\s*([0-9][0-9A-Z]{5})\s*\)/g)) {
    const c = m[1];
    if (/^\d{6}$/.test(c) || isKnown?.(c)) {
      if (!isKnown || isKnown(c)) out.add(c);
    }
  }
  if (isKnown) {
    for (const m of s.matchAll(/(?<![0-9A-Z])(\d{6})(?![0-9A-Z])/g)) {
      const c = m[1];
      if (isKnown(c)) out.add(c);
    }
  }
  return [...out];
}

const SOURCE_RANK: Record<NewsSourceKind, number> = {
  kind: 5,
  naver_notice: 4,
  naver_news: 3,
  daum_news: 2,
  kis: 1,
};

const itemTimeKey = (it: NewsItem) => `${(it.date || '').replace(/\D/g, '').padEnd(8, '0')}${(it.time || '').replace(/\D/g, '').padEnd(6, '0')}`;

/** Merge news/disclosure lists across KIS, Naver News and Naver/KIND notices, keeping richest metadata & union of related codes */
export function mergeNewsItems(lists: NewsItem[][]): NewsItem[] {
  const map = new Map<string, NewsItem>();
  for (const list of lists) {
    for (const raw of list) {
      const date = (raw.date || '').replace(/\D/g, '').slice(0, 8);
      const norm = normalizeNewsTitle(raw.title);
      const key = `${date}|${norm || raw.id}`;
      const prev = map.get(key);
      if (!prev) {
        map.set(key, { ...raw, date, codes: [...new Set((raw.codes || []).filter((c) => /^[0-9A-Z]{6}$/.test(c)))] });
        continue;
      }
      const preferNew =
        (raw.url && !prev.url) ||
        (!!raw.url === !!prev.url && SOURCE_RANK[raw.sourceKind] > SOURCE_RANK[prev.sourceKind]) ||
        (SOURCE_RANK[raw.sourceKind] === SOURCE_RANK[prev.sourceKind] && (raw.body?.length || 0) > (prev.body?.length || 0));
      const base = preferNew ? raw : prev;
      const other = preferNew ? prev : raw;
      const codes = [...new Set([...(prev.codes || []), ...(raw.codes || [])].filter((c) => /^[0-9A-Z]{6}$/.test(c)))];
      map.set(key, {
        ...base,
        date: base.date || other.date,
        time: (base.time || '').length >= (other.time || '').length ? base.time || other.time : other.time,
        url: base.url || other.url,
        bodyUrl: base.bodyUrl || other.bodyUrl,
        officeId: base.officeId || other.officeId,
        articleId: base.articleId || other.articleId,
        summary: (base.summary?.length || 0) >= (other.summary?.length || 0) ? base.summary || other.summary : other.summary,
        body: (base.body?.length || 0) >= (other.body?.length || 0) ? base.body || other.body : other.body,
        isDisclosure: base.isDisclosure || other.isDisclosure,
        codes,
        source: base.source || other.source,
      });
    }
  }
  return [...map.values()].sort((a, b) => (itemTimeKey(a) < itemTimeKey(b) ? 1 : itemTimeKey(a) > itemTimeKey(b) ? -1 : 0));
}

interface RulePattern {
  re: RegExp;
  weight: number;
  label: string;
  cat?: NewsCategory;
  /** if matched near this phrase, flip positive -> negative */
  negatable?: boolean;
}

const NEGATION_RE = /(해지|철회|취소|무산|부인|사실무근|기각|실패|중단|지연|결렬)/;

const RULE_PATTERNS: RulePattern[] = [
  // Strong positive
  { re: /흑자\s*전환/, weight: 32, label: '흑자 전환', cat: '실적' },
  { re: /어닝\s*서프라이즈|사상\s*최대\s*(실적|매출|영업이익)|역대\s*최대\s*(실적|매출|영업이익)/, weight: 32, label: '호실적/최대 실적', cat: '실적' },
  { re: /자기주식\s*(소각|취득\s*결정)|자사주\s*(소각|매입|취득)/, weight: 30, label: '자사주 취득·소각', cat: '배당/자사주', negatable: true },
  { re: /무상\s*증자/, weight: 22, label: '무상증자', cat: '증자/채권', negatable: true },
  { re: /단일판매[·\s]*공급계약\s*체결|대규모\s*수주|공급계약\s*체결|수주\s*(성공|체결|확보)/, weight: 30, label: '수주/공급계약 체결', cat: '수주/계약', negatable: true },
  { re: /(fda|식약처|품목허가|임상\s*[123]상)\s*(승인|성공|허가|통과)|기술\s*수출|라이선스\s*아웃/, weight: 35, label: '임상/허가/기술수출 호재', cat: '기술/신약', negatable: true },
  { re: /현금[·\s]*현물배당|배당\s*(확대|증액|인상)|중간\s*배당\s*결정/, weight: 18, label: '배당 관련 주주환원', cat: '배당/자사주' },
  { re: /영업이익\s*(급증|증가|상승|\+\d+%|증대)|매출\s*(급증|증가|신장)/, weight: 18, label: '실적 성장', cat: '실적' },
  { re: /목표주가\s*상향|투자의견\s*(매수|상향)|신고가|상한가/, weight: 16, label: '목표가 상향/강세', cat: '시황/특징주' },
  { re: /신규\s*(특허|계약|파트너십|제휴)|mou\s*체결|업무협약/i, weight: 14, label: '제휴/특허/신규 계약', cat: '수주/계약', negatable: true },
  { re: /(?:임원|주요주주).{0,12}(장내매수|지분\s*확대|추가\s*취득)/, weight: 15, label: '내부자 장내매수/지분 확대', cat: '지배구조/임원' },
  { re: /주가\s*안정|밸류업|주주가치\s*제고/, weight: 12, label: '주주가치 제고', cat: '배당/자사주' },

  // Strong negative
  { re: /공급계약\s*(해지|철회|취소)|수주\s*(취소|해지|무산)/, weight: -40, label: '수주/공급계약 해지·취소', cat: '수주/계약' },
  { re: /유상\s*증자/, weight: -32, label: '유상증자(희석 우려)', cat: '증자/채권' },
  { re: /전환사채\s*(발행|전환청구)|신주인수권부사채\s*발행|교환사채\s*발행|cb\s*발행|bw\s*발행/i, weight: -26, label: 'CB/BW 발행·전환(희석/오버행)', cat: '증자/채권' },
  { re: /추가상장\s*\(\s*(주식매수선택권|국내사모전환사채|전환사채|cb|bw|신주인수권|유상)/i, weight: -18, label: '추가상장(오버행 물량)', cat: '증자/채권' },
  { re: /무상\s*감자|자본\s*감소|감자\s*결정/, weight: -38, label: '감자 결정', cat: '증자/채권' },
  { re: /횡령|배임|분식회계|압수수색|구속|기소/, weight: -45, label: '횡령·배임/사법 리스크', cat: '지배구조/임원' },
  { re: /상장폐지|관리종목\s*지정|거래정지|매매거래정지|감사의견\s*(거절|부적정|한정)|자본잠식/, weight: -50, label: '상장/감사 치명적 리스크', cat: '공시' },
  { re: /적자\s*전환|적자\s*확대|영업손실\s*(확대|발생|급증)|어닝\s*쇼크/, weight: -32, label: '적자 전환/실적 쇼크', cat: '실적' },
  { re: /임상\s*(실패|중단|미충족)|허가\s*(반려|거절|취소)|리콜/, weight: -40, label: '임상 실패/허가 반려', cat: '기술/신약' },
  { re: /불성실공시|투자경고|투자위험|단기과열/, weight: -20, label: '시장 경보/불성실공시', cat: '공시' },
  { re: /(?:임원|주요주주).{0,12}(장내매도|지분\s*매도|처분|블록딜)/, weight: -20, label: '내부자 매도/지분 처분', cat: '지배구조/임원' },
  { re: /목표주가\s*하향|투자의견\s*(하향|매도)|하한가|급락/, weight: -18, label: '목표가 하향/약세', cat: '시황/특징주' },
  { re: /영업이익\s*(감소|급감|하락|-\d+%)|매출\s*(감소|급감)/, weight: -18, label: '실적 감소', cat: '실적' },
  { re: /소송\s*제기|과징금|부과|파산|회생절차|부도/, weight: -32, label: '소송/과징금/재무 위기', cat: '공시' },
];

/** Neutral-informative patterns for category classification */
function detectCategory(text: string, isDisclosure: boolean): NewsCategory {
  if (/특징주|시황|오전장|오후장|상승률|하락률|\+\d+\.\d+%/.test(text)) return '시황/특징주';
  if (/수주|공급계약|납품|계약\s*체결|mou|업무협약/i.test(text)) return '수주/계약';
  if (/흑자|적자|영업이익|매출액|실적|어닝/.test(text)) return '실적';
  if (/유상증자|무상증자|전환사채|신주인수권|추가상장|감자|cb|bw/i.test(text)) return '증자/채권';
  if (/배당|자사주|자기주식|주주명부폐쇄|소각/.test(text)) return '배당/자사주';
  if (/임원|주요주주|소유주식|최대주주|대표이사|지분|경영권/.test(text)) return '지배구조/임원';
  if (/임상|식약처|fda|품목허가|특허|기술수출|신약/i.test(text)) return '기술/신약';
  return isDisclosure ? '공시' : '일반';
}

/** Pick 2–3 informative sentences from article body/summary */
export function extractiveSummary(title: string, text: string, maxLen = 220): string {
  const cleaned = text
    .replace(/\s+/g, ' ')
    .replace(/기자\s*=\s*/g, ' ')
    .replace(/\[[^\]]*(?:특징주|공시|속보|단독|포토|사진|그래픽)[^\]]*\]/g, '')
    .trim();
  if (!cleaned) return title.trim();
  const sents = cleaned
    .split(/(?<=[.?!다요])\s+/)
    .map((x) => x.trim())
    .filter((x) => x.length >= 14 && !/^(무단|저작권|ⓒ|Copyright|이 기사는|사진=|제공=)/i.test(x));
  if (!sents.length) return cleaned.slice(0, maxLen) + (cleaned.length > maxLen ? '…' : '');
  const picked: string[] = [];
  let len = 0;
  for (const s of sents) {
    if (picked.length >= 2 && len + s.length > maxLen) break;
    picked.push(s);
    len += s.length + 1;
    if (picked.length >= 3 || len >= maxLen) break;
  }
  const out = picked.join(' ');
  return out.length > maxLen ? out.slice(0, maxLen - 1).trimEnd() + '…' : out;
}

/** Rule-based instant Korean stock news/disclosure analyzer (no external API needed) */
export function analyzeNewsRule(item: Pick<NewsItem, 'title' | 'body' | 'summary' | 'source' | 'isDisclosure'>): NewsAnalysis {
  const title = item.title || '';
  const body = item.body || item.summary || '';
  const text = `${title}\n${body}`;
  let score = 0;
  const reasons: string[] = [];
  const used = new Set<string>();
  let cat: NewsCategory | undefined;

  for (const p of RULE_PATTERNS) {
    const titleHit = p.re.test(title);
    const bodyHit = !titleHit && body.length > 0 && p.re.test(body.slice(0, 1200));
    if (!titleHit && !bodyHit) continue;
    let w = titleHit ? p.weight : Math.round(p.weight * 0.5);
    let label = p.label;
    if (p.negatable && titleHit && NEGATION_RE.test(title)) {
      w = -Math.abs(Math.round(p.weight * 0.9));
      label = `${p.label} (해지/취소/부인 맥락)`;
    }
    if (used.has(label)) continue;
    used.add(label);
    score += w;
    reasons.push(`${label} (${w > 0 ? '+' : ''}${w})`);
    if (!cat && p.cat && titleHit) cat = p.cat;
  }

  // Specific handling for disclosure ownership changes when no buy/sell word matched
  if (reasons.length === 0 && /임원[·\s]*주요주주\s*특정증권등\s*소유주식수\s*변동/.test(title)) {
    reasons.push('내부자 지분 변동 공시 (본문에서 장내매수/매도 방향 확인 필요)');
    cat = '지배구조/임원';
  }
  if (reasons.length === 0 && /주주명부폐쇄|기준일\s*결정|기준일\s*설정/.test(title)) {
    if (/배당/.test(title)) {
      score += 8;
      reasons.push('배당 기준일 공시 (+8)');
    } else {
      reasons.push('단순 기준일/주주명부폐쇄 공시');
    }
    cat = '배당/자사주';
  }
  if (reasons.length === 0 && /추가상장\s*\(\s*무상증자/.test(title)) {
    reasons.push('무상증자 추가상장(권리락 반영, 중립)');
    cat = '증자/채권';
  }

  score = clamp(score, -100, 100);
  const sentiment: NewsSentiment = score >= 12 ? 'positive' : score <= -12 ? 'negative' : 'neutral';
  const abs = Math.abs(score);
  const confidence: NewsAnalysis['confidence'] = abs >= 30 ? 'high' : abs >= 15 ? 'medium' : 'low';
  const category = cat || detectCategory(text, item.isDisclosure);

  const rawSummary = body ? extractiveSummary(title, body, 210) : title.trim();
  const summary =
    sentiment === 'neutral' && !body && reasons.length
      ? `${rawSummary} — ${reasons[0]}`
      : rawSummary;

  return {
    sentiment,
    score,
    confidence,
    engine: 'rule',
    summary,
    reasons: reasons.length ? reasons : ['뚜렷한 호재·악재 키워드 없음'],
    category,
  };
}

const fmtSignedShares = (n: number | undefined | null) => {
  if (n === undefined || n === null || !Number.isFinite(n)) return '-';
  const sign = n > 0 ? '+' : '';
  return `${sign}${Math.round(n).toLocaleString('ko-KR')}주`;
};

const fmtSignedAmt = (n: number | undefined | null) => {
  if (n === undefined || n === null || !Number.isFinite(n)) return '';
  const sign = n > 0 ? '+' : '';
  const abs = Math.abs(n);
  if (abs >= 100) return `${sign}${(n / 100).toFixed(1)}억`;
  return `${sign}${Math.round(n).toLocaleString('ko-KR')}백만`;
};

/** Summarize current price, intraday foreign/inst/global flow, and last 5 trading days investor net buying */
export function summarizeFlow(
  quote: { price?: number; changePct?: number } | null,
  intra: IntraFlow[] | null,
  daily: (InvestorRow | InvestorDay)[] | null,
): NewsFlowSummary {
  let intradayForeign: number | undefined;
  let intradayInst: number | undefined;
  let intradayGlobal: number | undefined;
  let intradayHms: string | undefined;

  if (intra && intra.length) {
    for (let i = intra.length - 1; i >= 0; i--) {
      const r = intra[i];
      if (intradayForeign === undefined && isNum(r.foreign)) intradayForeign = r.foreign;
      if (intradayInst === undefined && isNum(r.institution)) intradayInst = r.institution;
      if (intradayGlobal === undefined && isNum(r.global)) intradayGlobal = r.global;
      if (!intradayHms && r.hms) intradayHms = r.hms;
      if (intradayForeign !== undefined && intradayInst !== undefined && intradayGlobal !== undefined) break;
    }
  }

  let recentDays: number | undefined;
  let recentForeign: number | undefined;
  let recentInst: number | undefined;
  let recentPerson: number | undefined;
  let recentForeignAmt: number | undefined;
  let recentInstAmt: number | undefined;

  if (daily && daily.length) {
    // sort newest first safely without mutating caller array
    const sorted = [...daily].sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0));
    const slice = sorted.slice(0, 5);
    recentDays = slice.length;
    recentForeign = slice.reduce((s, r) => s + (isNum(r.foreign) ? r.foreign : 0), 0);
    recentInst = slice.reduce((s, r) => s + (isNum(r.institution) ? r.institution : 0), 0);
    recentPerson = slice.reduce((s, r) => s + (isNum(r.person) ? r.person : 0), 0);
    if (slice.some((r) => isNum(r.foreignAmt))) {
      recentForeignAmt = slice.reduce((s, r) => s + (isNum(r.foreignAmt) ? r.foreignAmt : 0), 0);
    }
    if (slice.some((r) => isNum(r.institutionAmt))) {
      recentInstAmt = slice.reduce((s, r) => s + (isNum(r.institutionAmt) ? r.institutionAmt : 0), 0);
    }
  }

  const parts: string[] = [];
  if (intradayForeign !== undefined || intradayInst !== undefined) {
    const f = intradayForeign !== undefined ? `외인 ${fmtSignedShares(intradayForeign)}` : '';
    const ins = intradayInst !== undefined ? `기관 ${fmtSignedShares(intradayInst)}` : '';
    parts.push(`장중 추정 ${[f, ins].filter(Boolean).join(' · ')}`);
  } else if (intradayGlobal !== undefined) {
    parts.push(`장중 외국계 ${fmtSignedShares(intradayGlobal)}`);
  }

  if (recentDays && (recentForeign !== undefined || recentInst !== undefined)) {
    const f = recentForeign ?? 0;
    const ins = recentInst ?? 0;
    const tag =
      f > 0 && ins > 0
        ? '외인·기관 동반 순매수'
        : f < 0 && ins < 0
          ? '외인·기관 동반 순매도'
          : f > 0
            ? '외인 순매수 / 기관 순매도'
            : ins > 0
              ? '기관 순매수 / 외인 순매도'
              : '수급 혼조';
    const amt = recentForeignAmt !== undefined || recentInstAmt !== undefined
      ? ` (외 ${fmtSignedAmt(recentForeignAmt)} / 기 ${fmtSignedAmt(recentInstAmt)})`
      : '';
    parts.push(`최근 ${recentDays}일 ${tag}${amt}`);
  }

  return {
    price: quote?.price,
    changePct: quote?.changePct,
    intradayForeign,
    intradayInst,
    intradayGlobal,
    intradayHms,
    recentDays,
    recentForeign,
    recentInst,
    recentPerson,
    recentForeignAmt,
    recentInstAmt,
    summary: parts.length ? parts.join(' | ') : '수급 데이터 없음',
  };
}

/** Compact KakaoTalk alert text (at most `max` characters) */
export function formatNewsAlertText(ev: NewsAlertItem, max = 200): string {
  const tag = sentimentLabel(ev.analysis.sentiment);
  const kind = ev.item.isDisclosure ? '공시' : '뉴스';
  const head = `[${tag}/${kind}] ${ev.name}(${ev.code})`;
  const title = ev.item.title.trim();
  const sum = ev.analysis.summary && ev.analysis.summary !== title ? ev.analysis.summary : '';
  const flow = ev.flow?.summary && ev.flow.summary !== '수급 데이터 없음' ? `수급: ${ev.flow.summary}` : '';
  const lines = [head, title, sum, flow].filter(Boolean);
  let out = lines.join('\n');
  if (out.length <= max) return out;
  out = [head, title, flow].filter(Boolean).join('\n');
  if (out.length <= max) return out;
  return `${out.slice(0, Math.max(0, max - 1))}…`;
}
