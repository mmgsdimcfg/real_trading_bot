/*
 * Update log
 * - [2026-12-29] type=feat owner=claude - Stock info window (user 2026-12-29): the company profile from public pages - Naver mobile JSON
 *   (consensus, reports, peers, yearly / quarterly results, themes with the reason of each stock), the wisereport company page (business
 *   summary, sales by product, capital changes; FnGuide does not allow a database of it, so it stays in memory only) and the newest DART
 *   periodic report (business overview, main customers). Only the stock code is sent. The theme list (about 260 small requests, 3 at a
 *   time) is kept on disk for a week. No KIS call. summarizeProfile(): optional Gemini summary, only when the user asks for it
 */

import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import {
  customerLines,
  htmlText,
  parseCompany,
  parseDartList,
  parseDartTree,
  parseFinance,
  parseIntegration,
  parseTheme,
  parseThemeList,
  type DartInfo,
  type ProfileAi,
  type StockProfile,
  type ThemeRef,
} from '../shared/stockProfile';

const UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
const NAVER = 'https://m.stock.naver.com/api';
const WISE = 'https://navercomp.wisereport.co.kr/v2/company';
const DART = 'https://dart.fss.or.kr';
const REUSE_MS = 30 * 60_000;
/** a profile with a missing source is asked again sooner */
const RETRY_MS = 60_000;
const MEM_MAX = 60;
const THEME_REUSE_MS = 7 * 86400_000;
const RATE_REUSE_MS = 3 * 60_000;
const THEME_WORKERS = 3;
/** no new theme read this soon after a failed one; an incomplete list is read again after an hour */
const THEME_RETRY_MS = 5 * 60_000;
const THEME_PART_MS = 3600_000;
const has = (j: unknown, k: string) => !!j && typeof j === 'object' && k in (j as object);
const must = <T>(ok: boolean, v: T): T => {
  if (!ok) throw new Error('응답 형식이 다릅니다');
  return v;
};
/** an ETF gets a very short page without tables */
const wisePage = (h: string) => must(h.length < 1000 || /cTB201|cmp_comment|cmp-table/.test(h), h);

interface ThemeFile {
  v: 1;
  at: number;
  themes: { no: number; name: string; desc: string; items: Record<string, string> }[];
}
export interface ProfileDeps {
  themePath: () => string;
  log: (s: string) => void;
  fetchFn?: typeof fetch;
  now?: () => number;
}
const day = (ms: number) => new Date(ms + 9 * 3600_000).toISOString().slice(0, 10).replace(/-/g, '');

export class StockProfiles {
  private mem = new Map<string, StockProfile>();
  private busy = new Map<string, Promise<StockProfile>>();
  private themes: ThemeFile | null = null;
  private themeBusy: Promise<ThemeFile> | null = null;
  private themeFailedAt = 0;
  /** the last theme list held every theme it announced */
  private listFull = true;
  private rates: { at: number; map: Promise<Map<number, number | undefined>> } | null = null;
  constructor(private d: ProfileDeps) {}
  private now = () => (this.d.now ?? Date.now)();

  private async text(url: string, form?: [string, string][]): Promise<string> {
    const r = await (this.d.fetchFn ?? fetch)(url, {
      method: form ? 'POST' : 'GET',
      headers: { 'user-agent': UA, 'accept-language': 'ko-KR,ko;q=0.9', referer: new URL(url).origin + '/' },
      body: form ? new URLSearchParams(form) : undefined,
      signal: AbortSignal.timeout(12_000),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.text(); // every page used here is UTF-8
  }
  private json = async (url: string): Promise<unknown> => JSON.parse(await this.text(url));

  get(code: string, force = false): Promise<StockProfile> {
    const hit = this.mem.get(code);
    if (hit && !force && this.now() - hit.at < (hit.errors.length ? RETRY_MS : REUSE_MS)) return Promise.resolve(hit);
    let p = this.busy.get(code);
    if (!p) {
      p = this.load(code).finally(() => this.busy.delete(code));
      this.busy.set(code, p);
    }
    return p;
  }

  private async load(code: string): Promise<StockProfile> {
    const errors: string[] = [];
    const ask = async <T>(name: string, f: () => Promise<T>, none: T): Promise<T> => {
      try {
        return await f();
      } catch (e) {
        if (!errors.includes(name)) errors.push(name);
        this.d.log(`[profile] ${code} ${name}: ${(e as Error).message}`);
        return none;
      }
    };
    const fin = (kind: string) => this.json(`${NAVER}/stock/${code}/finance/${kind}`).then((j) => {
        const f = (j as { financeInfo?: unknown } | null)?.financeInfo; // null = no results (ETF)
        return parseFinance(must(has(j, 'financeInfo') && (f === null || (Array.isArray((f as { rowList?: unknown }).rowList) && Array.isArray((f as { trTitleList?: unknown }).trTitleList))), j));
      });
    const page = (n: string) => this.text(`${WISE}/${n}.aspx?cmp_cd=${code}`).then(wisePage);
    const integ = ask('네이버 증권', () => this.json(`${NAVER}/stock/${code}/integration`).then((j) => ({ name: String((j as { stockName?: unknown })?.stockName || ''), ...parseIntegration(must(Array.isArray((j as { totalInfos?: unknown } | null)?.totalInfos), j)) })), { name: '', ...parseIntegration(null) });
    const [{ name, ...n }, finA, finQ, c, dart] = await Promise.all([
      integ,
      ask('네이버 실적', () => fin('annual'), null),
      ask('네이버 실적', () => fin('quarter'), null),
      Promise.all([ask('기업정보', () => page('c1010001'), ''), ask('기업정보', () => page('c1020001'), '')]).then(([a, b]) => ask('기업정보', async () => parseCompany(a, b), parseCompany('', ''))),
      ask('DART 공시', async () => this.dart(code, async () => (await integ).name), null),
    ]);
    await Promise.all(
      n.reports.slice(0, 3).map(async (r) => {
        try {
          const o = ((await this.json(`${NAVER}/research/stock/${code}/${encodeURIComponent(r.id)}`)) as { researchContent?: { content?: string; attachUrl?: string } }).researchContent;
          const t = htmlText(String(o?.content || '')).replace(/\s+/g, ' ');
          if (t) r.brief = t.length > 420 ? `${t.slice(0, 420)}…` : t;
          if (/^https:\/\/[a-z.]*pstatic\.net\//.test(o?.attachUrl || '')) r.url = o!.attachUrl;
        } catch {
          /* the title alone is shown */
        }
      }),
    );
    const out: StockProfile = {
      ...c,
      ...n,
      per: n.per ?? c.per,
      pbr: n.pbr ?? c.pbr,
      code,
      at: this.now(),
      finA,
      finQ,
      dart,
      errors,
    };
    this.mem.delete(code);
    this.mem.set(code, out);
    if (this.mem.size > MEM_MAX) this.mem.delete(this.mem.keys().next().value!);
    return out;
  }

  /** newest 사업 / 반기 / 분기 보고서: overview and main customers. null = no report (ETF ...) */
  private async dart(code: string, nameOf: () => Promise<string>): Promise<DartInfo | null> {
    const now = this.now();
    const search = (c: string) =>
      this.text(`${DART}/dsab007/detailSearch.ax`, [
        ['currentPage', '1'], ['maxResults', '15'], ['maxLinks', '10'], ['sort', 'date'], ['series', 'desc'], ['textCrpNm', c],
        ['startDate', day(now - 400 * 86400_000)], ['endDate', day(now)],
        ['publicType', 'A001'], ['publicType', 'A002'], ['publicType', 'A003'], ['finalReport', 'recent'],
      ]).then((h) => must(/rcpNo=|조회 ?결과가 ?없/.test(h), parseDartList(h)));
    let rep = await search(code);
    // a preferred stock (code end + name both say so) has the report of the company's common stock code
    if (!rep && /[579KLM]$/.test(code) && /우([A-Z]|\(전환\))?$/.test(await nameOf())) rep = await search(`${code.slice(0, 5)}0`);
    if (!rep) return null;
    const url = `${DART}/dsaf001/main.do?rcpNo=${rep.rcpNo}`;
    const tree = parseDartTree(await this.text(url));
    must(tree.length > 0, 0);
    const find = (re: RegExp) => tree.find((t) => re.test(t.text.replace(/\s+/g, ' ')));
    const read = async (re: RegExp) => {
      const t = find(re);
      return t ? htmlText(await this.text(`${DART}/report/viewer.do?${t.query}`)) : '';
    };
    const [over, whole] = await Promise.all([read(/사업의 개요/), read(/사업의 내용/)]);
    const o = (over || whole).replace(/\s+/g, ' ').replace(/^\d+\.\s*사업의 개요\s*/, '').trim();
    return { title: rep.title, url, overview: o.length > 900 ? `${o.slice(0, 900)}…` : o, customers: customerLines(whole || over) };
  }

  /** themes of a stock; the first call of a week reads the whole theme list */
  async themesOf(code: string): Promise<ThemeRef[]> {
    const f = await this.themeIndex();
    const rates = await this.themeRates().catch(() => new Map<number, number | undefined>());
    return f.themes.filter((t) => code in t.items).map((t) => ({ no: t.no, name: t.name, desc: t.desc, reason: t.items[code], rate: rates.get(t.no) }));
  }

  private async themeList(): Promise<{ no: number; name: string; rate?: number }[]> {
    const out = new Map<number, { no: number; name: string; rate?: number }>();
    for (let page = 1; page <= 10; page++) {
      const j = await this.json(`${NAVER}/stocks/theme?page=${page}&pageSize=100`);
      const r = parseThemeList(must(has(j, 'groups') && has(j, 'totalCount'), j));
      for (const g of r.groups) out.set(g.no, g);
      if (!r.groups.length || page * 100 >= r.total) {
        this.listFull = out.size >= r.total;
        break;
      }
    }
    return [...out.values()];
  }
  private async themeRates(): Promise<Map<number, number | undefined>> {
    // one read for everybody who asks; a failed one is kept as long as a good one (no rate is shown meanwhile)
    if (!this.rates || this.now() - this.rates.at > RATE_REUSE_MS) this.rates = { at: this.now(), map: this.themeList().then((l) => new Map(l.map((g) => [g.no, g.rate]))) };
    return this.rates.map;
  }

  private themeIndex(): Promise<ThemeFile> {
    if (!this.themes) {
      try {
        const f = JSON.parse(readFileSync(this.d.themePath(), 'utf8')) as ThemeFile;
        if (f.v === 1 && Array.isArray(f.themes) && f.themes.length) this.themes = f;
      } catch {
        /* not read yet */
      }
    }
    if (this.themes && this.now() - this.themes.at < THEME_REUSE_MS) return Promise.resolve(this.themes);
    if (!this.themeBusy) {
      if (this.now() - this.themeFailedAt < THEME_RETRY_MS) return this.themes ? Promise.resolve(this.themes) : Promise.reject(new Error('테마 목록을 받지 못했습니다. 5분 뒤 다시 시도합니다'));
      this.themeBusy = this.loadThemes()
        .catch((e) => {
          this.themeFailedAt = this.now();
          throw e;
        })
        .finally(() => (this.themeBusy = null));
    }
    if (this.themes) {
      this.themeBusy.catch(() => undefined); // an old list is shown while the new one is read
      return Promise.resolve(this.themes);
    }
    return this.themeBusy;
  }

  private async loadThemes(): Promise<ThemeFile> {
    const list = await this.themeList();
    const full = this.listFull;
    const themes: ThemeFile['themes'] = [];
    let next = 0;
    let failed = 0;
    const one = async (g: { no: number; name: string }) => {
      const read = async (page: number) => {
        const j = await this.json(`${NAVER}/stocks/theme/${g.no}?page=${page}&pageSize=100`);
        return parseTheme(must(has(j, 'stocks') && has(j, 'totalCount'), j));
      };
      const first = await read(1);
      for (let page = 2; (page - 1) * 100 < first.total && page <= 30; page++) Object.assign(first.items, (await read(page)).items);
      must(Object.keys(first.items).length >= first.total, 0);
      themes.push({ no: g.no, name: g.name, desc: first.desc, items: first.items });
    };
    await Promise.all(
      Array.from({ length: THEME_WORKERS }, async () => {
        while (next < list.length) {
          const g = list[next++];
          try {
            await one(g);
          } catch {
            const old = this.themes?.themes.find((t) => t.no === g.no);
            if (old) themes.push(old);
            if (++failed > list.length * 0.05) return; // the site refuses: stop asking
          }
        }
      }),
    );
    if (!list.length || failed > list.length * 0.05) throw new Error('테마 목록을 받지 못했습니다');
    const f: ThemeFile = { v: 1, at: failed || !full ? this.now() - THEME_REUSE_MS + THEME_PART_MS : this.now(), themes };
    this.themes = f;
    try {
      const path = this.d.themePath();
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(`${path}.tmp`, JSON.stringify(f), 'utf8');
      renameSync(`${path}.tmp`, path);
    } catch (e) {
      this.d.log(`[profile] 테마 저장 실패: ${(e as Error).message}`);
    }
    this.d.log(`[profile] 테마 ${themes.length}개 (실패 ${failed})`);
    return f;
  }
}

/** optional Gemini summary of the facts shown in the window */
export async function summarizeProfile(apiKey: string, model: string, facts: string, fetchFn: typeof fetch = fetch): Promise<ProfileAi> {
  const m = /^[a-zA-Z0-9._-]+$/.test(model) ? model : 'gemini-2.5-flash';
  const prompt = [
    '당신은 한국 주식 애널리스트입니다. 아래 자료에 있는 사실만 써서 종목을 평가하고 JSON 객체만 출력하세요. 자료에 없는 수치나 고객사 이름은 만들지 마세요.',
    '필드: overview(3~4문장), focus(시장이 관심 있게 보는 점 배열), positives(긍정 요인 배열), negatives(부정 요인 배열), checks(앞으로 확인할 점 배열). 각 배열은 2~4개, 항목은 한 문장.',
    facts,
  ].join('\n\n');
  const r = await fetchFn(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(m)}:generateContent`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-goog-api-key': apiKey.trim() },
    body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }], generationConfig: { temperature: 0.2, responseMimeType: 'application/json' } }),
    signal: AbortSignal.timeout(40_000),
  });
  if (!r.ok) throw new Error(`Gemini 응답 오류 (HTTP ${r.status})`);
  const j = (await r.json()) as { candidates?: { content?: { parts?: { text?: string }[] } }[] };
  let o: Record<string, unknown>;
  try {
    o = JSON.parse(j.candidates?.[0]?.content?.parts?.[0]?.text || '') as Record<string, unknown>;
  } catch {
    throw new Error('Gemini 답을 읽을 수 없습니다');
  }
  const list = (v: unknown) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string' && !!x.trim()).map((x) => x.trim().slice(0, 300)).slice(0, 5) : []);
  const overview = typeof o?.overview === 'string' ? o.overview.trim().slice(0, 1000) : '';
  if (!overview) throw new Error('Gemini 답에 요약이 없습니다');
  return { overview, focus: list(o.focus), positives: list(o.positives), negatives: list(o.negatives), checks: list(o.checks) };
}
