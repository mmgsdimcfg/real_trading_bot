/*
 * Update log
 * - [2026-12-24] type=test owner=antigravity - Unit tests for shared/news.ts and main/newsFeed.ts parsers:
 *   cross-source merge/dedup, stock code extraction, Korean rule-based sentiment/negation/summary analyzer,
 *   investor flow summary, Naver JSON/HTML & KIND notice parsers, body extractor, config merge, KakaoTalk formatter
 */

import { describe, expect, it } from 'vitest';
import {
  analyzeNewsRule,
  extractStockCodes,
  formatNewsAlertText,
  mergeNewsAlertConfig,
  mergeNewsItems,
  NEWS_ALERT_DEFAULTS,
  normalizeNewsTitle,
  summarizeFlow,
  type NewsAlertItem,
  type NewsItem,
} from '../src/shared/news';
import { extractArticleBody, parseDaumNewsJson, parseNaverNewsHtml, parseNaverNewsJson, parseNaverNoticeJson, safeHttpsUrl } from '../src/main/newsFeed';
import { resolveActiveNews } from '../src/renderer/src/windows/NewsWindow';

describe('shared/news helpers', () => {
  it('normalizes titles across KIS / Naver / KIND including Korean Araea dot', () => {
    expect(normalizeNewsTitle('[특징주] (주)에이치티로보틱스, 대규모 공급계약 체결!')).toBe(
      normalizeNewsTitle('주식회사 에이치티로보틱스 대규모 공급계약 체결'),
    );
    expect(normalizeNewsTitle('(주)에이치티로보틱스 현금 · 현물배당을 위한 주주명부폐쇄(기준일) 결정')).toBe(
      normalizeNewsTitle('(주)에이치티로보틱스 현금ㆍ현물배당을 위한 주주명부폐쇄(기준일) 결정'),
    );
  });

  it('extracts stock codes safely from parentheses and known code lookup', () => {
    const known = new Set(['212560', '396300', '005930']);
    const txt = '네오오토(212560) +9.14%, HT로보틱스 396300 강세, 날짜 202612';
    expect(extractStockCodes(txt, (c) => known.has(c))).toEqual(['212560', '396300']);
  });

  it('merges duplicates across KIS and Naver keeping richer URL and union of codes', () => {
    const kis: NewsItem = {
      id: 'kis:1',
      code: '396300',
      date: '20261222',
      time: '162800',
      title: '(주)에이치티로보틱스 공급계약 체결',
      source: '코스닥 공시',
      sourceKind: 'kis',
      isDisclosure: true,
      codes: ['396300', '005930'],
    };
    const kind: NewsItem = {
      id: 'kind:1',
      code: '396300',
      date: '20261222',
      time: '162810',
      title: '에이치티로보틱스 공급계약 체결',
      source: 'KRX',
      sourceKind: 'kind',
      isDisclosure: true,
      url: 'https://kind.krx.co.kr/common/disclsviewer.do?method=search&acptno=20261222000123',
      codes: ['396300', '000660'],
    };
    const merged = mergeNewsItems([[kis], [kind]]);
    expect(merged).toHaveLength(1);
    expect(merged[0].sourceKind).toBe('kind');
    expect(merged[0].url).toContain('kind.krx.co.kr');
    expect(merged[0].codes.sort()).toEqual(['000660', '005930', '396300']);
  });

  it('clamps NewsAlertConfig values properly', () => {
    const c = mergeNewsAlertConfig({ enabled: true, pollSec: 5, autoCloseSec: 999, geminiModel: 'bad model!!' });
    expect(c.enabled).toBe(true);
    expect(c.pollSec).toBe(30);
    expect(c.autoCloseSec).toBe(300);
    expect(c.geminiModel).toBe(NEWS_ALERT_DEFAULTS.geminiModel);
  });
});

describe('analyzeNewsRule', () => {
  it('classifies strong positive news & disclosures', () => {
    const r = analyzeNewsRule({
      title: '삼성전자, 대규모 공급계약 체결 및 자사주 소각 결정',
      body: '회사는 올해 역대 최대 실적을 기록했다. 주주가치 제고를 위해 자사주를 전량 소각한다. 향후 추가 수주도 기대된다.',
      source: '코스피 공시',
      isDisclosure: true,
    });
    expect(r.sentiment).toBe('positive');
    expect(r.score).toBeGreaterThanOrEqual(40);
    expect(r.confidence).toBe('high');
    expect(r.summary).toContain('역대 최대 실적');
  });

  it('classifies dilution/overhang negative disclosures', () => {
    const r1 = analyzeNewsRule({
      title: '(주)에이치티로보틱스 추가상장(주식매수선택권행사)',
      source: '코스닥 공시',
      isDisclosure: true,
    });
    expect(r1.sentiment).toBe('negative');
    expect(r1.category).toBe('증자/채권');

    const r2 = analyzeNewsRule({
      title: 'ABC바이오, 300억원 규모 유상증자 및 전환사채 발행 결정',
      source: '뉴스',
      isDisclosure: true,
    });
    expect(r2.sentiment).toBe('negative');
    expect(r2.score).toBeLessThanOrEqual(-50);
  });

  it('flips positive keywords to negative on cancellation/termination context', () => {
    const r = analyzeNewsRule({
      title: 'OO전자, 대규모 공급계약 해지 결정',
      source: '공시',
      isDisclosure: true,
    });
    expect(r.sentiment).toBe('negative');
    expect(r.score).toBeLessThan(0);
  });

  it('keeps routine ownership disclosure neutral with guidance note', () => {
    const r = analyzeNewsRule({
      title: 'HT로보틱스, 임원 · 주요주주 특정증권등 소유주식수 변동',
      source: '인포스탁',
      isDisclosure: false,
    });
    expect(r.sentiment).toBe('neutral');
    expect(r.category).toBe('지배구조/임원');
    expect(r.reasons[0]).toContain('방향 확인 필요');
  });
});

describe('summarizeFlow & formatNewsAlertText', () => {
  it('summarizes intraday estimate and 5-day cumulative net buying', () => {
    const f = summarizeFlow(
      { price: 54000, changePct: 2.85 },
      [{ hms: '103000', foreign: 12000, institution: 5400 }],
      [
        { date: '20261223', close: 54000, change: 1500, person: -10000, foreign: 7000, institution: 3000, foreignAmt: 380, institutionAmt: 160 },
        { date: '20261222', close: 52500, change: 500, person: -5000, foreign: 3000, institution: 2000, foreignAmt: 150, institutionAmt: 100 },
      ],
    );
    expect(f.intradayForeign).toBe(12000);
    expect(f.recentForeign).toBe(10000);
    expect(f.recentInst).toBe(5000);
    expect(f.summary).toContain('외인·기관 동반 순매수');
    expect(f.summary).toContain('장중 추정');
  });

  it('formats KakaoTalk alert within 200 characters', () => {
    const item: NewsItem = {
      id: '1',
      code: '005930',
      date: '20261224',
      time: '093000',
      title: '삼성전자 대규모 공급계약 체결 '.repeat(5),
      source: '공시',
      sourceKind: 'kind',
      isDisclosure: true,
      codes: ['005930'],
    };
    const ev: NewsAlertItem = {
      id: 'a1',
      at: Date.now(),
      code: '005930',
      name: '삼성전자',
      item,
      analysis: analyzeNewsRule(item),
      flow: { summary: '장중 추정 외인 +10,000주' },
      read: false,
    };
    const msg = formatNewsAlertText(ev, 200);
    expect(msg.length).toBeLessThanOrEqual(200);
    expect(msg).toContain('[호재/공시]');
  });
});

describe('main/newsFeed parsers', () => {
  it('parses clustered Naver mobile news JSON', () => {
    const items = parseNaverNewsJson('005930', [
      {
        items: [
          {
            officeId: '014',
            articleId: '0005123456',
            title: '<b>삼성전자</b> AI 반도체(000660) 공급 확대',
            body: '삼성전자가 신규 공급 계약을 체결했다.',
            officeName: '파이낸셜뉴스',
            datetime: '202612240915',
          },
        ],
      },
    ]);
    expect(items).toHaveLength(1);
    expect(items[0].url).toBe('https://n.news.naver.com/mnews/article/014/0005123456');
    expect(items[0].codes).toEqual(['005930', '000660']);
    expect(items[0].title).toBe('삼성전자 AI 반도체(000660) 공급 확대');
  });

  it('parses Naver notice JSON and builds KRX KIND URL when acptNo present', () => {
    const items = parseNaverNoticeJson('396300', {
      items: [{ title: '(주)에이치티로보틱스 단일판매·공급계약체결', infoName: '코스닥시장본부', datetime: '20261223153000', acptNo: '20261223000999' }],
    });
    expect(items).toHaveLength(1);
    expect(items[0].sourceKind).toBe('kind');
    expect(items[0].url).toContain('acptno=20261223000999');
  });

  it('parses live 2026 Naver disclosure JSON format with bodyUrl and merges with KIS row', () => {
    const disc = parseNaverNoticeJson('396300', [
      { itemCode: '396300', disclosureId: 242910562, title: '(주)에이치티로보틱스 현금ㆍ현물배당 결정', datetime: '2026-12-15T13:22:24', author: 'KOSCOM' },
    ]);
    expect(disc).toHaveLength(1);
    expect(disc[0].sourceKind).toBe('naver_notice');
    expect(disc[0].url).toBe('https://m.stock.naver.com/domestic/stock/396300/disclosure/242910562');
    expect(disc[0].bodyUrl).toBe('https://m.stock.naver.com/api/stock/396300/disclosure/242910562');

    const kis: NewsItem = {
      id: 'kis:d1',
      code: '396300',
      date: '20261215',
      time: '132200',
      title: '(주)에이치티로보틱스 현금 · 현물배당 결정',
      source: '코스닥 공시',
      sourceKind: 'kis',
      isDisclosure: true,
      codes: ['396300', '005930'],
    };
    const merged = mergeNewsItems([[kis], disc]);
    expect(merged).toHaveLength(1);
    expect(merged[0].bodyUrl).toBe('https://m.stock.naver.com/api/stock/396300/disclosure/242910562');
    expect(merged[0].codes.sort()).toEqual(['005930', '396300']);
  });

  it('parses Daum Finance news JSON with article bodyUrl', () => {
    const items = parseDaumNewsJson('396300', {
      data: [
        {
          newsId: '20261112061300004',
          title: 'HT로보틱스(396300) 신규 수주 모멘텀',
          summary: '피앤에스로보틱스(460940)와 함께 강세',
          cpKorName: 'MTN 머니투데이방송',
          createdAt: '2026-11-12 06:13:00',
        },
      ],
    });
    expect(items).toHaveLength(1);
    expect(items[0].sourceKind).toBe('daum_news');
    expect(items[0].url).toBe('https://v.daum.net/v/20261112061300004');
    expect(items[0].bodyUrl).toBe('https://finance.daum.net/content/news/20261112061300004');
    expect(items[0].codes).toEqual(['396300', '460940']);
  });

  it('parses PC Naver Finance HTML table fallback', () => {
    const html = `<table><tbody><tr>
      <td class="title"><a href="/item/news_read.naver?article_id=000123&office_id=018&code=396300" class="tit">HT로보틱스 수주 소식</a></td>
      <td class="info">이데일리</td>
      <td class="date">2026.12.23 14:22</td>
    </tr></tbody></table>`;
    const items = parseNaverNewsHtml('396300', html, false);
    expect(items).toHaveLength(1);
    expect(items[0].url).toBe('https://n.news.naver.com/mnews/article/018/000123');
    expect(items[0].date).toBe('20261223');
    expect(items[0].time).toBe('142200');
  });

  it('extracts article body cleanly and rejects non-https URLs', () => {
    const html = `<html><body><nav>메뉴</nav><article id="dic_area"><script>alert(1)</script><p>첫 번째 문단입니다.</p><p>두 번째 문단 <b>중요 내용</b>입니다.</p></article></body></html>`;
    const body = extractArticleBody(html);
    expect(body).toContain('첫 번째 문단입니다.');
    expect(body).toContain('두 번째 문단 중요 내용입니다.');
    expect(body).not.toContain('alert(1)');
    expect(safeHttpsUrl('javascript:alert(1)')).toBeUndefined();
    expect(safeHttpsUrl('http://example.com')).toBeUndefined();
    expect(safeHttpsUrl('https://n.news.naver.com/mnews/article/018/000123')).toBe('https://n.news.naver.com/mnews/article/018/000123');
  });

  it('resolveActiveNews never throws on null initial state and prefers matching detail', () => {
    expect(resolveActiveNews(null, null)).toEqual({ item: null, analysis: undefined });
    const baseItem: NewsItem = {
      id: 'n1',
      code: '396300',
      date: '20261224',
      time: '090000',
      title: '테스트',
      source: '네이버',
      sourceKind: 'naver_news',
      isDisclosure: false,
      codes: ['396300'],
      analysis: { sentiment: 'neutral', score: 0, confidence: 'low', engine: 'rule', summary: '초기', reasons: [], category: '일반' },
    };
    expect(resolveActiveNews(null, baseItem)).toEqual({ item: baseItem, analysis: baseItem.analysis });
    const fullItem: NewsItem = { ...baseItem, body: '전체 본문' };
    const fullAnalysis = { ...baseItem.analysis!, engine: 'gemini' as const, summary: '심층' };
    expect(resolveActiveNews({ item: fullItem, analysis: fullAnalysis }, baseItem)).toEqual({ item: fullItem, analysis: fullAnalysis });
    const otherItem: NewsItem = { ...baseItem, id: 'n2' };
    expect(resolveActiveNews({ item: fullItem, analysis: fullAnalysis }, otherItem)).toEqual({ item: otherItem, analysis: otherItem.analysis });
  });
});
