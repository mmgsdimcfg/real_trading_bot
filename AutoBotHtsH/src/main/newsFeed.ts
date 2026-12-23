/*
 * Update log
 * - [2026-12-24] type=feat owner=antigravity - Multi-source stock news & disclosure fetcher (KIS + Naver mobile JSON / PC HTML
 *   fallback + Naver/KRX KIND disclosures), article body extractor with EUC-KR/UTF-8 decoding & TTL cache, optional Gemini API
 *   deep summary/sentiment analyzer (API key sent via x-goog-api-key header, strict JSON validation, graceful rule fallback)
 */

import type { NewsRow } from '../shared/market';
import {
  analyzeNewsRule,
  extractStockCodes,
  mergeNewsItems,
  normalizeNewsTitle,
  type NewsAnalysis,
  type NewsCategory,
  type NewsFeedResult,
  type NewsFlowSummary,
  type NewsItem,
  type NewsSentiment,
  type NewsSourceKind,
} from '../shared/news';

const UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
const BODY_CACHE_TTL_MS = 15 * 60_000;
const BODY_CACHE_MAX = 200;

const ALLOWED_FETCH_HOSTS = new Set([
  'm.stock.naver.com',
  'api.stock.naver.com',
  'finance.naver.com',
  'n.news.naver.com',
  'news.naver.com',
  'finance.daum.net',
  'v.daum.net',
  'kind.krx.co.kr',
  'dart.fss.or.kr',
]);

export function safeHttpsUrl(raw: unknown): string | undefined {
  if (typeof raw !== 'string' || !raw.trim()) return undefined;
  let u: URL;
  try {
    u = new URL(raw.trim());
  } catch {
    return undefined;
  }
  return u.protocol === 'https:' ? u.toString() : undefined;
}

function isAllowedFetchUrl(url: string): boolean {
  try {
    const u = new URL(url);
    return u.protocol === 'https:' && ALLOWED_FETCH_HOSTS.has(u.hostname.toLowerCase());
  } catch {
    return false;
  }
}

export function decodeHtml(s: string): string {
  return String(s || '')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'")
    .replace(/&#x([0-9a-f]+);/gi, (_, hex) => {
      const n = parseInt(hex, 16);
      return Number.isFinite(n) && n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : '';
    })
    .replace(/&#(\d+);/g, (_, dec) => {
      const n = parseInt(dec, 10);
      return Number.isFinite(n) && n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : '';
    });
}

function stripTags(html: string): string {
  return decodeHtml(html.replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ').trim();
}

function normalizeDateTime(raw: unknown): { date: string; time: string } {
  const digits = String(raw || '').replace(/\D/g, '');
  if (digits.length >= 14) return { date: digits.slice(0, 8), time: digits.slice(8, 14) };
  if (digits.length >= 12) return { date: digits.slice(0, 8), time: `${digits.slice(8, 12)}00` };
  if (digits.length >= 8) return { date: digits.slice(0, 8), time: '000000' };
  return { date: '', time: '000000' };
}

function makeItemId(sourceKind: NewsSourceKind, date: string, time: string, seed: string): string {
  let h = 5381;
  for (let i = 0; i < seed.length; i++) h = ((h << 5) + h + seed.charCodeAt(i)) >>> 0;
  return `${sourceKind}:${date}:${time}:${h.toString(36)}`;
}

async function fetchText(
  url: string,
  opts: { timeoutMs?: number; accept?: string; encoding?: 'utf-8' | 'euc-kr' | 'auto'; referer?: string } = {},
): Promise<string> {
  if (!isAllowedFetchUrl(url)) throw new Error('허용되지 않은 뉴스 도메인입니다.');
  const res = await fetch(url, {
    headers: {
      'user-agent': UA,
      accept: opts.accept || 'text/html,application/json;q=0.9,*/*;q=0.8',
      'accept-language': 'ko-KR,ko;q=0.9,en-US;q=0.5',
      referer: opts.referer || 'https://finance.naver.com/',
    },
    signal: AbortSignal.timeout(opts.timeoutMs ?? 8000),
    redirect: 'follow',
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const ct = (res.headers.get('content-type') || '').toLowerCase();
  let enc: 'utf-8' | 'euc-kr' = 'utf-8';
  if (opts.encoding === 'euc-kr') enc = 'euc-kr';
  else if (opts.encoding === 'utf-8') enc = 'utf-8';
  else {
    if (ct.includes('euc-kr') || ct.includes('ks_c_5601') || ct.includes('cp949')) enc = 'euc-kr';
    else {
      const head = buf.subarray(0, 1024).toString('latin1').toLowerCase();
      if (/charset\s*=\s*["']?(euc-kr|ks_c_5601|cp949)/.test(head)) enc = 'euc-kr';
    }
  }
  return new TextDecoder(enc, { fatal: false }).decode(buf);
}

/** Parse Naver mobile stock news JSON (supports both flat `{ items: [...] }` and clustered `[{ items: [...] }]` responses) */
export function parseNaverNewsJson(code: string, data: unknown, isKnown?: (c: string) => boolean): NewsItem[] {
  const rawList: Record<string, unknown>[] = [];
  const pushObj = (x: unknown) => {
    if (!x || typeof x !== 'object' || Array.isArray(x)) return;
    const o = x as Record<string, unknown>;
    if (Array.isArray(o.items)) {
      for (const sub of o.items) pushObj(sub);
      return;
    }
    rawList.push(o);
  };
  if (Array.isArray(data)) for (const x of data) pushObj(x);
  else pushObj(data);

  const out: NewsItem[] = [];
  for (const o of rawList) {
    const title = decodeHtml(String(o.title || o.titleFull || '')).replace(/<[^>]+>/g, '').trim();
    if (!title) continue;
    const officeId = String(o.officeId || '').trim();
    const articleId = String(o.articleId || '').trim();
    const { date, time } = normalizeDateTime(o.datetime || o.date || o.publishedAt);
    if (!date) continue;
    const source = decodeHtml(String(o.officeName || o.source || '네이버뉴스')).trim();
    const summaryRaw = String(o.body || o.summary || o.content || '');
    const summary = summaryRaw ? stripTags(summaryRaw).slice(0, 500) : undefined;
    const url =
      officeId && articleId
        ? `https://n.news.naver.com/mnews/article/${encodeURIComponent(officeId)}/${encodeURIComponent(articleId)}`
        : safeHttpsUrl(o.linkUrl || o.url);
    const codes = [...new Set([code, ...extractStockCodes(`${title} ${summary || ''}`, isKnown)])];
    out.push({
      id: makeItemId('naver_news', date, time, `${officeId}:${articleId}:${title}`),
      code,
      date,
      time,
      title,
      source,
      sourceKind: 'naver_news',
      isDisclosure: false,
      url,
      officeId: officeId || undefined,
      articleId: articleId || undefined,
      summary,
      codes,
    });
  }
  return out;
}

/** Parse Naver mobile stock disclosure/notice JSON (supports live 2026 `/api/stock/{code}/disclosure` and legacy `acptNo` fields) */
export function parseNaverNoticeJson(code: string, data: unknown, isKnown?: (c: string) => boolean): NewsItem[] {
  const arr = Array.isArray(data)
    ? data
    : data && typeof data === 'object' && Array.isArray((data as { items?: unknown }).items)
      ? ((data as { items: unknown[] }).items)
      : [];
  const out: NewsItem[] = [];
  for (const raw of arr) {
    if (!raw || typeof raw !== 'object') continue;
    const o = raw as Record<string, unknown>;
    const title = decodeHtml(String(o.title || o.subject || '')).replace(/<[^>]+>/g, '').trim();
    if (!title) continue;
    const { date, time } = normalizeDateTime(o.datetime || o.date || o.regDate);
    if (!date) continue;
    const source = decodeHtml(String(o.author || o.infoName || o.source || o.officeName || '공시')).trim();
    const disclosureId = String(o.disclosureId ?? '').replace(/\D/g, '');
    const acptNo = String(o.acptNo || o.acptno || '').replace(/\D/g, '');
    const idRaw = disclosureId || acptNo || String(o.id || o.articleId || title).trim();
    const itemCode = String(o.itemCode || code).trim() || code;
    const discUrl = disclosureId
      ? `https://m.stock.naver.com/domestic/stock/${encodeURIComponent(itemCode)}/disclosure/${disclosureId}`
      : undefined;
    const discBodyUrl = disclosureId
      ? `https://m.stock.naver.com/api/stock/${encodeURIComponent(itemCode)}/disclosure/${disclosureId}`
      : undefined;
    const kindUrl = acptNo ? `https://kind.krx.co.kr/common/disclsviewer.do?method=search&acptno=${acptNo}` : undefined;
    const directUrl = safeHttpsUrl(o.url || o.linkUrl);
    const url = kindUrl || discUrl || directUrl;
    const sourceKind: NewsSourceKind = kindUrl ? 'kind' : 'naver_notice';
    const summaryRaw = String(o.body || o.summary || o.content || '');
    const summary = summaryRaw ? stripTags(summaryRaw).slice(0, 500) : undefined;
    const codes = [...new Set([code, ...extractStockCodes(`${title} ${summary || ''}`, isKnown)])];
    out.push({
      id: makeItemId(sourceKind, date, time, `${idRaw}:${title}`),
      code,
      date,
      time,
      title,
      source,
      sourceKind,
      isDisclosure: true,
      url,
      bodyUrl: discBodyUrl,
      articleId: disclosureId || acptNo || (idRaw !== title ? idRaw : undefined),
      summary,
      codes,
    });
  }
  return out;
}

/** Parse Daum Finance stock news JSON (`finance.daum.net/content/news`) */
export function parseDaumNewsJson(code: string, data: unknown, isKnown?: (c: string) => boolean): NewsItem[] {
  const arr =
    data && typeof data === 'object' && Array.isArray((data as { data?: unknown }).data)
      ? (data as { data: unknown[] }).data
      : Array.isArray(data)
        ? data
        : [];
  const out: NewsItem[] = [];
  for (const raw of arr) {
    if (!raw || typeof raw !== 'object') continue;
    const o = raw as Record<string, unknown>;
    const title = decodeHtml(String(o.title || '')).replace(/<[^>]+>/g, '').trim();
    const newsId = String(o.newsId || '').trim();
    if (!title || !newsId) continue;
    const { date, time } = normalizeDateTime(o.createdAt || o.updatedAt || o.datetime);
    if (!date) continue;
    const source = decodeHtml(String(o.cpKorName || o.source || '다음뉴스')).trim();
    const summaryRaw = String(o.summary || '');
    const summary = summaryRaw ? stripTags(summaryRaw).slice(0, 500) : undefined;
    const codes = [...new Set([code, ...extractStockCodes(`${title} ${summary || ''}`, isKnown)])];
    out.push({
      id: makeItemId('daum_news', date, time, `${newsId}:${title}`),
      code,
      date,
      time,
      title,
      source,
      sourceKind: 'daum_news',
      isDisclosure: false,
      url: `https://v.daum.net/v/${encodeURIComponent(newsId)}`,
      bodyUrl: `https://finance.daum.net/content/news/${encodeURIComponent(newsId)}`,
      articleId: newsId,
      summary,
      codes,
    });
  }
  return out;
}

/** Parse PC Naver Finance news_news.naver / news_notice.naver HTML table (fallback) */
export function parseNaverNewsHtml(
  code: string,
  html: string,
  isDisclosure: boolean,
  isKnown?: (c: string) => boolean,
): NewsItem[] {
  const out: NewsItem[] = [];
  const rowRe = /<tr\b[^>]*>([\s\S]*?)<\/tr>/gi;
  let m: RegExpExecArray | null;
  while ((m = rowRe.exec(html))) {
    const row = m[1];
    const titMatch = /<a\b[^>]*href=["']([^"']+)["'][^>]*class=["'][^"']*\btit\b[^"']*["'][^>]*>([\s\S]*?)<\/a>|<a\b[^>]*class=["'][^"']*\btit\b[^"']*["'][^>]*href=["']([^"']+)["'][^>]*>([\s\S]*?)<\/a>/i.exec(row);
    if (!titMatch) continue;
    const hrefRaw = decodeHtml(titMatch[1] || titMatch[3] || '');
    const title = stripTags(titMatch[2] || titMatch[4] || '');
    if (!title) continue;
    const infoMatch = /<td\b[^>]*class=["'][^"']*\binfo\b[^"']*["'][^>]*>([\s\S]*?)<\/td>/i.exec(row);
    const dateMatch = /<td\b[^>]*class=["'][^"']*\bdate\b[^"']*["'][^>]*>([\s\S]*?)<\/td>/i.exec(row);
    const source = infoMatch ? stripTags(infoMatch[1]) : isDisclosure ? '공시' : '네이버뉴스';
    const { date, time } = normalizeDateTime(dateMatch ? stripTags(dateMatch[1]) : '');
    if (!date) continue;

    let url: string | undefined;
    let officeId: string | undefined;
    let articleId: string | undefined;
    let sourceKind: NewsSourceKind = isDisclosure ? 'naver_notice' : 'naver_news';

    const artMatch = /article_id=(\d+)/.exec(hrefRaw);
    const offMatch = /office_id=(\d+)/.exec(hrefRaw);
    const acptMatch = /acptno=(\d+)/i.exec(hrefRaw);
    if (acptMatch) {
      articleId = acptMatch[1];
      url = `https://kind.krx.co.kr/common/disclsviewer.do?method=search&acptno=${acptMatch[1]}`;
      sourceKind = 'kind';
    } else if (!isDisclosure && artMatch && offMatch) {
      articleId = artMatch[1];
      officeId = offMatch[1];
      url = `https://n.news.naver.com/mnews/article/${officeId}/${articleId}`;
    } else if (hrefRaw.startsWith('/')) {
      url = safeHttpsUrl(`https://finance.naver.com${hrefRaw}`);
    } else {
      url = safeHttpsUrl(hrefRaw);
    }

    const codes = [...new Set([code, ...extractStockCodes(title, isKnown)])];
    out.push({
      id: makeItemId(sourceKind, date, time, `${officeId || ''}:${articleId || ''}:${title}`),
      code,
      date,
      time,
      title,
      source,
      sourceKind,
      isDisclosure,
      url,
      officeId,
      articleId,
      codes,
    });
  }
  return out;
}

function htmlBlockById(html: string, id: string): string | null {
  const re = new RegExp(`<([a-z0-9]+)\\b[^>]*id=["']${id}["'][^>]*>`, 'i');
  const m = re.exec(html);
  if (!m) return null;
  const tag = m[1].toLowerCase();
  const start = m.index + m[0].length;
  const tokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
  tokenRe.lastIndex = start;
  let depth = 1;
  let t: RegExpExecArray | null;
  while ((t = tokenRe.exec(html))) {
    if (t[1] === '/') {
      depth--;
      if (depth === 0) return html.slice(start, t.index);
    } else if (!t[0].endsWith('/>')) {
      depth++;
    }
  }
  return html.slice(start, Math.min(html.length, start + 30000));
}

function htmlToReadableText(fragment: string): string {
  const cleaned = fragment
    .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, ' ')
    .replace(/<noscript\b[^>]*>[\s\S]*?<\/noscript>/gi, ' ')
    .replace(/<iframe\b[^>]*>[\s\S]*?<\/iframe>/gi, ' ')
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<\/(p|div|li|tr|h[1-6])>/gi, '\n')
    .replace(/<\/td>/gi, ' | ')
    .replace(/<[^>]+>/g, '');
  const lines = decodeHtml(cleaned)
    .split(/\r?\n/)
    .map((l) => l.replace(/[ \t\f\v]+/g, ' ').replace(/\s*\|\s*$/g, '').trim())
    .filter((l) => l.length > 0);
  return lines.join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

/** Extract clean body text from Naver news, Naver finance news_read, or KRX KIND disclosure HTML */
export function extractArticleBody(html: string): string {
  for (const id of ['dic_area', 'newsct_article', 'articeBody', 'articleBodyContents', 'news_read']) {
    const block = htmlBlockById(html, id);
    if (block) {
      const txt = htmlToReadableText(block);
      if (txt.length >= 20) return txt.slice(0, 12000);
    }
  }
  const scrMatch = /<div\b[^>]*class=["'][^"']*\b(scr01|cont_view|news_read|viewer_contents)\b[^"']*["'][^>]*>([\s\S]*?)<\/div>/i.exec(html);
  if (scrMatch) {
    const txt = htmlToReadableText(scrMatch[2]);
    if (txt.length >= 20) return txt.slice(0, 12000);
  }
  // Disclosure table fallback (excluding navigation chrome)
  const bodyMatch = /<body\b[^>]*>([\s\S]*?)<\/body>/i.exec(html);
  const raw = bodyMatch ? bodyMatch[1] : html;
  const txt = htmlToReadableText(raw);
  return txt.length >= 20 ? txt.slice(0, 8000) : '';
}

function mapKisRows(code: string, rows: NewsRow[], isKnown?: (c: string) => boolean): NewsItem[] {
  return rows
    .filter((r) => r && r.title && r.date)
    .map((r) => {
      const date = String(r.date || '').replace(/\D/g, '').slice(0, 8);
      const time = String(r.time || '').replace(/\D/g, '').padEnd(6, '0').slice(0, 6);
      const isDisclosure = /공시/.test(r.source || '');
      const codes = [...new Set([code, ...(r.codes || []), ...extractStockCodes(r.title, isKnown)].filter((c) => /^[0-9A-Z]{6}$/.test(c)))];
      return {
        id: makeItemId('kis', date, time, `${r.source}:${r.title}`),
        code,
        date,
        time,
        title: r.title.trim(),
        source: r.source || 'KIS',
        sourceKind: 'kis',
        isDisclosure,
        codes,
      };
    });
}

async function fetchNaverNews(code: string, isKnown?: (c: string) => boolean): Promise<NewsItem[]> {
  const urls = [
    `https://m.stock.naver.com/api/news/stock/${encodeURIComponent(code)}?pageSize=25&page=1`,
    `https://api.stock.naver.com/news/stock/${encodeURIComponent(code)}?pageSize=25&page=1`,
  ];
  let lastErr: unknown;
  for (const u of urls) {
    try {
      const txt = await fetchText(u, { accept: 'application/json', encoding: 'utf-8' });
      const parsed = parseNaverNewsJson(code, JSON.parse(txt), isKnown);
      if (parsed.length) return parsed;
    } catch (e) {
      lastErr = e;
    }
  }
  if (lastErr) throw lastErr;
  return [];
}

async function fetchNaverNotices(code: string, isKnown?: (c: string) => boolean): Promise<NewsItem[]> {
  const txt = await fetchText(`https://m.stock.naver.com/api/stock/${encodeURIComponent(code)}/disclosure?pageSize=20&page=1`, {
    accept: 'application/json',
    encoding: 'utf-8',
  });
  return parseNaverNoticeJson(code, JSON.parse(txt), isKnown);
}

async function fetchDaumNews(code: string, isKnown?: (c: string) => boolean): Promise<NewsItem[]> {
  const url = `https://finance.daum.net/content/news?page=1&perPage=20&category=economy&searchType=all&keyword=A${encodeURIComponent(code)}&pagination=true`;
  const txt = await fetchText(url, {
    accept: 'application/json',
    encoding: 'utf-8',
    referer: 'https://finance.daum.net/',
  });
  return parseDaumNewsJson(code, JSON.parse(txt), isKnown);
}

export async function fetchStockNewsFeed(
  code: string,
  kisFetch: () => Promise<NewsRow[]>,
  isKnown?: (c: string) => boolean,
): Promise<NewsFeedResult> {
  const [kisRes, naverRes, noticeRes, daumRes] = await Promise.allSettled([
    kisFetch().then((rows) => mapKisRows(code, rows, isKnown)),
    fetchNaverNews(code, isKnown),
    fetchNaverNotices(code, isKnown),
    fetchDaumNews(code, isKnown),
  ]);
  const errors: string[] = [];
  const kis = kisRes.status === 'fulfilled' ? kisRes.value : (errors.push(`KIS: ${(kisRes.reason as Error)?.message || kisRes.reason}`), []);
  const naverNews = naverRes.status === 'fulfilled' ? naverRes.value : (errors.push(`네이버 뉴스: ${(naverRes.reason as Error)?.message || naverRes.reason}`), []);
  const naverNotice = noticeRes.status === 'fulfilled' ? noticeRes.value : (errors.push(`공시: ${(noticeRes.reason as Error)?.message || noticeRes.reason}`), []);
  const daumNews = daumRes.status === 'fulfilled' ? daumRes.value : (errors.push(`다음 뉴스: ${(daumRes.reason as Error)?.message || daumRes.reason}`), []);

  const merged = mergeNewsItems([kis, naverNews, naverNotice, daumNews]).map((it) => ({
    ...it,
    analysis: analyzeNewsRule(it),
  }));
  return {
    items: merged,
    sources: { kis: kis.length, naverNews: naverNews.length, naverNotice: naverNotice.length, daumNews: daumNews.length },
    ...(errors.length ? { errors } : {}),
  };
}

const bodyCache = new Map<string, { at: number; body: string; url?: string; codes: string[] }>();

export function naverNewsSearchUrl(title: string): string {
  return `https://search.naver.com/search.naver?where=news&query=${encodeURIComponent(title.slice(0, 80))}`;
}

export async function fetchNewsBody(
  item: NewsItem,
  peerItems: NewsItem[] = [],
  isKnown?: (c: string) => boolean,
): Promise<{ body: string; url?: string; codes: string[] }> {
  const now = Date.now();
  const cached = bodyCache.get(item.id);
  if (cached && cached.body && now - cached.at < BODY_CACHE_TTL_MS) return cached;

  let targetUrl = safeHttpsUrl(item.url);
  let targetBodyUrl = safeHttpsUrl(item.bodyUrl);
  if ((!targetUrl || !targetBodyUrl) && peerItems.length) {
    const norm = normalizeNewsTitle(item.title);
    const match = peerItems.find(
      (x) => (x.bodyUrl || x.url) && x.date === item.date && (normalizeNewsTitle(x.title) === norm || x.id === item.id),
    );
    if (match) {
      targetUrl = targetUrl || safeHttpsUrl(match.url);
      targetBodyUrl = targetBodyUrl || safeHttpsUrl(match.bodyUrl);
    }
  }
  const fetchUrl = targetBodyUrl || targetUrl;
  if (!fetchUrl) {
    return {
      body: item.summary || '',
      url: naverNewsSearchUrl(item.title),
      codes: item.codes || [],
    };
  }

  let body = item.summary || '';
  let fetched = false;
  try {
    const isDiscApi = /m\.stock\.naver\.com\/api\/stock\/[^/]+\/disclosure\/\d+/i.test(fetchUrl);
    const isDaumApi = /finance\.daum\.net\/content\/news\/[^/]+/i.test(fetchUrl);
    if (isDiscApi) {
      const jsonText = await fetchText(fetchUrl, { accept: 'application/json', encoding: 'utf-8', timeoutMs: 8000 });
      const parsed = JSON.parse(jsonText) as { disclosure?: { contents?: string } };
      const extracted = extractArticleBody(String(parsed.disclosure?.contents || ''));
      if (extracted) (body = extracted), (fetched = true);
    } else if (isDaumApi) {
      const jsonText = await fetchText(fetchUrl, {
        accept: 'application/json',
        encoding: 'utf-8',
        referer: 'https://finance.daum.net/',
        timeoutMs: 8000,
      });
      const parsed = JSON.parse(jsonText) as { content?: string; summary?: string };
      const extracted = extractArticleBody(String(parsed.content || parsed.summary || ''));
      if (extracted) (body = extracted), (fetched = true);
    } else {
      const html = await fetchText(fetchUrl, { encoding: 'auto', timeoutMs: 8000 });
      let extracted = extractArticleBody(html);
      // KRX KIND viewer pages embed the real disclosure document in an iframe or option list
      if ((!extracted || extracted.length < 40) && /kind\.krx\.co\.kr/i.test(fetchUrl)) {
        const docMatch = /(https?:\/\/kind\.krx\.co\.kr\/external\/[^\s"'<>]+\.htm)/i.exec(html);
        const docRelMatch = !docMatch ? /(\/external\/[^\s"'<>]+\.htm)/i.exec(html) : null;
        const docUrl = docMatch
          ? docMatch[1].replace(/^http:/i, 'https:')
          : docRelMatch
            ? `https://kind.krx.co.kr${docRelMatch[1]}`
            : '';
        if (docUrl && isAllowedFetchUrl(docUrl)) {
          const docHtml = await fetchText(docUrl, { encoding: 'auto', timeoutMs: 8000 });
          extracted = extractArticleBody(docHtml);
        }
      }
      if (extracted) (body = extracted), (fetched = true);
    }
  } catch {
    /* keep summary fallback when origin rejects or times out */
  }

  const codes = [...new Set([...(item.codes || []), ...extractStockCodes(`${item.title}\n${body}`, isKnown)])];
  const result = { at: now, body, url: targetUrl || naverNewsSearchUrl(item.title), codes };
  if (fetched && result.body) {
    if (bodyCache.size >= BODY_CACHE_MAX) {
      const firstKey = bodyCache.keys().next().value;
      if (firstKey) bodyCache.delete(firstKey);
    }
    bodyCache.set(item.id, result);
  }
  return { body: result.body, url: result.url, codes: result.codes };
}

const VALID_SENTIMENTS = new Set<NewsSentiment>(['positive', 'negative', 'neutral']);
const VALID_CATEGORIES = new Set<NewsCategory>(['공시', '수주/계약', '실적', '증자/채권', '지배구조/임원', '배당/자사주', '기술/신약', '시황/특징주', '일반']);

/** Optional Gemini API deep summary & sentiment analysis. Returns null on any error so caller falls back cleanly to rule engine. */
export async function analyzeNewsWithGemini(
  apiKey: string,
  model: string,
  stockName: string,
  item: NewsItem,
  flow?: NewsFlowSummary,
): Promise<NewsAnalysis | null> {
  if (!apiKey || !apiKey.trim()) return null;
  const safeModel = /^[a-zA-Z0-9._-]+$/.test(model) ? model : 'gemini-2.5-flash';
  const bodySnippet = (item.body || item.summary || '').slice(0, 3500);
  const flowLine = flow?.summary || '수급 데이터 없음';
  const prompt = [
    '당신은 한국 주식시장(KRX) 전문 애널리스트입니다.',
    '아래 종목 뉴스/공시와 현재 수급 동향을 분석해 JSON 객체만 출력하세요.',
    '필드: sentiment("positive"|"negative"|"neutral"), score(-100~100 정수), confidence("high"|"medium"|"low"), category("공시"|"수주/계약"|"실적"|"증자/채권"|"지배구조/임원"|"배당/자사주"|"기술/신약"|"시황/특징주"|"일반"), summary(2~3문장 핵심 한국어 요약), reasons(최대 4개 짧은 근거 문자열 배열).',
    `종목: ${stockName}(${item.code})`,
    `유형: ${item.isDisclosure ? '공시' : '뉴스'} / 출처: ${item.source} / 일시: ${item.date} ${item.time}`,
    `제목: ${item.title}`,
    `본문: ${bodySnippet || '(본문 없음 - 제목 기준 분석)'}`,
    `수급: ${flowLine}`,
  ].join('\n');

  try {
    const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(safeModel)}:generateContent`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-goog-api-key': apiKey.trim(),
      },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: {
          temperature: 0.2,
          responseMimeType: 'application/json',
        },
      }),
      signal: AbortSignal.timeout(12_000),
    });
    if (!res.ok) return null;
    const json = (await res.json()) as {
      candidates?: { content?: { parts?: { text?: string }[] } }[];
    };
    const text = json.candidates?.[0]?.content?.parts?.[0]?.text;
    if (!text) return null;
    const parsed = JSON.parse(text) as Record<string, unknown>;
    const sentiment = VALID_SENTIMENTS.has(parsed.sentiment as NewsSentiment)
      ? (parsed.sentiment as NewsSentiment)
      : 'neutral';
    const rawScore = Number(parsed.score);
    const score = Number.isFinite(rawScore) ? Math.max(-100, Math.min(100, Math.round(rawScore))) : 0;
    const confidence =
      parsed.confidence === 'high' || parsed.confidence === 'medium' || parsed.confidence === 'low'
        ? parsed.confidence
        : 'medium';
    const category = VALID_CATEGORIES.has(parsed.category as NewsCategory)
      ? (parsed.category as NewsCategory)
      : item.isDisclosure
        ? '공시'
        : '일반';
    const summary = typeof parsed.summary === 'string' && parsed.summary.trim() ? parsed.summary.trim().slice(0, 500) : '';
    const reasons = Array.isArray(parsed.reasons)
      ? parsed.reasons.filter((x): x is string => typeof x === 'string' && !!x.trim()).map((x) => x.trim().slice(0, 120)).slice(0, 5)
      : [];
    if (!summary) return null;
    return {
      sentiment,
      score,
      confidence,
      engine: 'gemini',
      summary,
      reasons: reasons.length ? reasons : ['Gemini 문맥 분석 결과'],
      category,
    };
  } catch {
    return null;
  }
}
