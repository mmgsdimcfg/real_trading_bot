// Update log
// - [2026-12-25] type=feat (user 2026-12-25: 상단 메뉴바를 기능별 드롭다운으로, AutoBotH 왼쪽 메뉴 구성 참고) toolbar = 종목 검색 + a
//   menubar (MenuBar): 시세 / 주문 / 관심목록 / 정보 | 운영 / 매매 방식 / 분석 / 시스템 (the AutoBotH sidebar; 매매 방식 = 전체 현황 /
//   규칙 / Edge AI / VWAP / VRM with their mode badges, opening the method board on that method) | 창 배치 (the old 창 정렬 ▾). One menu
//   open at a time, keyboard moves (↑ ↓ ← → Home End Esc), each entry shows its Alt shortcut. Replaces the "+ 차트 ..." buttons, the
//   관심목록 ▾ / 정보 ▾ / 봇 ▾ menus and the 반등감시 button (now 시스템 > 반등감시); the groups are in toolbarMenus.ts
// - [2026-12-25] type=fix (Antigravity review agy1) the pointer moving the open menu to another group moves the keyboard focus there
//   too (P2: ↓ went back to the old group, a focused entry fell to the page); Tab (focus) leaving the open group closes its menu (P3);
//   the key handling / entry routing are toolbarMenus.ts menuKey / runEntry (tested)
// - [2026-12-16] type=feat (toolbar: + 잔고 beside + 주문 (user 2026-12-16))
// - [2026-12-05] type=feat (Toolbar (user 2026-12-05): 종목정보 / 순위 / 지수 / 뉴스 in one menu '정보 ▾', 관심(목록) / (타일) / (요약) in one
//   menu '관심목록 ▾' (리스트 / 타일 / 요약); 차트 / 현재가 / 주문 stay buttons)
// - [2026-11-24] type=feat (Toolbar: + 관심종목(요약) (watchsum) after 관심종목(타일))
// - [2026-11-06] type=feat (Title bar (TermH style, frame:false): icon + HtsH, connection badges (실전 / 모의 / 데모, 조회 전용, realtime
//   state), KOSPI / KOSDAQ ticker, ☰ (shared app-menu.js: 설정 = 로그인 정보, 종목 마스터 새로고침, 레이아웃 초기화, 업데이트 확인, HtsH 정보)
//   and window buttons. Toolbar: symbol search for the active window, buttons that open windows, the arrange menu)
// - [2026-11-06] type=feat (Theme button left of ☰ (system -> light -> dark, saved) and ☰ > 테마 전환)
// - [2026-11-20] type=feat (AutoBotHtsH: brand / About text of the combined app, ☰ > 봇 설정·연결, toolbar menu '봇 ▾' (the AutoBotH tabs
//   in its 운영 / 분석 / 시스템 groups) that opens or focuses each bot window)
// - [2026-11-20] type=fix (봇 ▾ / 창 정렬 ▾ close on a click outside them or Esc)
// - [2026-11-21] type=feat (Title bar chip "반등 감시 <탭> · N종목": state of the rebound watcher (main/reboundPoller.ts), a click
//   switches it on / off; ☰ > 반등 감시 설정·기록 폴더, 반등 알람 테스트)
// - [2026-11-21] type=feat (The chip only shows the state now (no click); ☰ > 반등 감시 설정 opens the settings dialog
//   (components/ReboundSettings.tsx: on / off, tab, symbols, thresholds; folder and test popup are buttons there))
// - [2026-11-22] type=feat (Title bar "미확인 알람 N": alerts whose popup closed by itself and were not looked at yet; a click
//   opens the history tab of the rebound settings dialog)
// - [2026-11-24] type=feat (Title bar: the bot status (이 PC · 연결됨 / 봇 / 날짜 LIVE / 절전 방지) right-aligned before the window
//   buttons; OpenWinList - the open windows as buttons in the strip under the toolbar (click = bring to front / restore, again on
//   the front one = minimize))

import { RT_YIELD_MSG } from '../../../shared/collectorLock';
import { Fragment, useEffect, useRef, useState } from 'react';
import { BOT_TITLE, botWinOf, SYMBOL_WINS, useStore, WIN_TITLE, type Win, type WinType, type ArrangeMode, type Theme } from '../store';
import { useStore as useBot, type MethodTab } from '../../../bot/renderer/src/store';
import { botRunningOf, strategyModes } from '../../../bot/shared/strategy';
import { vrmBadge } from '../../../bot/shared/vrm';
import { useVrmBoard } from '../../../bot/renderer/src/components/VrmBoardCard';
import { MENU_GROUPS, menuKey, modeBadge, runEntry, shortcutOf, type BadgeTone, type MenuItem } from '../toolbarMenus';
import { builtInPresets } from '../../../shared/layoutPresets';
import { SHORTCUT_LIST } from '../../../shared/shortcuts';
import { SymbolSearch } from './SymbolSearch';
import { BotStatusTitle } from '../windows/BotWindow';
import { useCall, useOutsideClose, useSymbol } from '../hooks';
import type { IndexQuote } from '../../../shared/market';
import { fmtNum, fmtPct, signOf, upDown } from '../lib';
import type { KisTelemetry, ReboundStatus } from '../../../preload/index';

const THEME_NEXT: Record<Theme, Theme> = { system: 'light', light: 'dark', dark: 'system' };
const THEME_LABEL: Record<Theme, [string, string]> = { system: ['◐', '시스템 설정'], light: ['☀', '라이트'], dark: ['☾', '다크'] };
export const cycleTheme = () => {
  const s = useStore.getState();
  s.setTheme(THEME_NEXT[s.theme]);
};

function WindowButtons() {
  const theme = useStore((s) => s.theme);
  const [max, setMax] = useState(false);
  useEffect(() => {
    void window.winCtl.isMaximized().then(setMax);
    return window.winCtl.onMaximized(setMax);
  }, []);
  return (
    <div className="win-controls">
      <button type="button" className="win-btn theme-btn" title={`테마: ${THEME_LABEL[theme][1]} (클릭 → ${THEME_LABEL[THEME_NEXT[theme]][1]})`} onClick={cycleTheme}>
        {THEME_LABEL[theme][0]}
      </button>
      <button type="button" id="appMenuBtn" className="win-btn win-menu" title="메뉴">
        ☰
      </button>
      <button type="button" className="win-btn" title="최소화" onClick={() => window.winCtl.minimize()}>
        ─
      </button>
      <button type="button" className="win-btn" title={max ? '이전 크기로' : '최대화'} onClick={() => window.winCtl.toggleMaximize()}>
        {max ? '❐' : '□'}
      </button>
      <button type="button" className="win-btn win-close" title="닫기" onClick={() => window.winCtl.close()}>
        ✕
      </button>
    </div>
  );
}

function IndexTicker() {
  const k = useCall<IndexQuote>('index', ['0001'], 15000);
  const q = useCall<IndexQuote>('index', ['1001'], 15000);
  return (
    <span className="ticker">
      {[k.data, q.data].map((x, i) =>
        x ? (
          <span key={i} className={upDown(signOf(x.sign, x.change))}>
            {x.name} <b>{fmtNum(x.value)}</b> {fmtPct(x.changePct)}
          </span>
        ) : null,
      )}
    </span>
  );
}

const REBOUND_STATE: Record<ReboundStatus['state'], string> = { off: '꺼짐', rest: '장외 대기', login: '로그인 대기', notab: '탭 없음', run: '감시 중' };

/** [2026-11-21] rebound watcher state (shown only - it is set in ☰ > 반등 감시 설정) */
function ReboundChip() {
  const [st, setSt] = useState<ReboundStatus | null>(null);
  useEffect(() => {
    void window.hts.reboundStatus().then(setSt);
    const off = window.hts.onReboundStatus(setSt);
    return () => void off();
  }, []);
  if (!st) return null;
  const dot = !st.enabled ? 'off' : st.state === 'notab' ? 'error' : st.state === 'run' ? (st.failed ? 'connecting' : 'on') : 'off';
  const label = st.enabled && st.state === 'run' ? `${st.codes}종목` : REBOUND_STATE[st.enabled ? st.state : 'off'];
  const tip = [
    `관심종목 "${st.tab}" 탭의 1분봉 바닥 반등 초입 감시 (감지·알림 전용, 주문 없음)`,
    st.note || '',
    st.lastPass ? `마지막 순회 ${new Date(st.lastPass).toLocaleTimeString('ko-KR', { hour12: false })} - 새 봉 판정 ${st.judged ?? 0}종목` : '',
    `알림 ${st.alerts}회`,
    '설정: ☰ > 반등 감시 설정',
  ]
    .filter(Boolean)
    .join('\n');
  return (
    <span className={`rt rt-${dot}`} title={tip}>
      <i /> 반등 감시 {st.tab} · {label}
      {st.alerts ? ` · 알림 ${st.alerts}` : ''}
    </span>
  );
}

function KisHealthChip() {
  const mode = useStore((s) => s.auth?.mode);
  const [tel, setTel] = useState<KisTelemetry | null>(null);
  useEffect(() => {
    if (mode !== 'kis' || !window.hts?.kisTelemetry) return setTel(null);
    let alive = true;
    const poll = () => void window.hts.kisTelemetry().then((r) => alive && setTel(r)).catch(() => undefined);
    poll();
    const id = window.setInterval(poll, 15_000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [mode]);
  if (mode !== 'kis' || !tel?.rest) return null;
  const r = tel.rest;
  const remMin = r.tokenExpiresAt ? Math.max(0, Math.round((r.tokenExpiresAt - Date.now()) / 60_000)) : null;
  const warn = r.rateLimitHits > 0 || (remMin !== null && remMin < 120);
  const topApis = Object.entries(r.callsByApi)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([k, v]) => `${k}:${v}`)
    .join(', ');
  const tip = [
    `KIS REST (${r.env}): 총 ${r.calls}건${topApis ? ` (${topApis})` : ''}`,
    `초당 제한(EGW00201): ${r.rateLimitHits}회 · 오류: ${r.errors}회${r.lastError ? ` · 최근: ${r.lastError}` : ''}`,
    `토큰 만료: ${r.tokenExpiresAt ? `${new Date(r.tokenExpiresAt).toLocaleTimeString('ko-KR', { hour12: false })} (${remMin}분 남음)` : '미확인'} · 재발급: ${r.authReissues}회`,
    tel.ws ? `WS 구독: ${tel.ws.subs}/${tel.ws.maxSubs} · 끊김: ${tel.ws.drops} · 재연결: ${tel.ws.reconnects}` : '',
    '클릭하면 봇 제어/진단 창을 엽니다',
  ]
    .filter(Boolean)
    .join('\n');
  return (
    <button
      type="button"
      className={`rt rt-${warn ? 'connecting' : 'on'}`}
      style={{ background: 'none', border: 'none', padding: 0, cursor: 'pointer', font: 'inherit', color: 'inherit' }}
      title={tip}
      onClick={() => void useStore.getState().openBot('control')}
    >
      <i /> API {r.calls}
      {r.rateLimitHits > 0 ? ` · EGW201:${r.rateLimitHits}` : ''}
      {remMin !== null && remMin < 120 ? ` · 토큰 ${remMin}m` : ''}
    </button>
  );
}

/** [2026-11-22] number of rebound alerts not looked at yet (their popup closed by itself); a click opens the history */
function ReboundUnread() {
  const [n, setN] = useState(0);
  useEffect(() => {
    void window.hts.reboundUnread().then(setN);
    const off = window.hts.onReboundUnread(setN);
    return () => void off();
  }, []);
  if (!n) return null;
  return (
    <button type="button" className="rebound-unread" title="확인하지 않은 반등 알람 - 클릭하면 히스토리를 엽니다" onClick={() => window.dispatchEvent(new CustomEvent('rebound-settings', { detail: 'history' }))}>
      미확인 알람 {n}
    </button>
  );
}

export function TitleBar({ onSettings }: { onSettings: () => void }) {
  const auth = useStore((s) => s.auth);
  const resetLayout = useStore((s) => s.resetLayout);
  const menuInit = useRef(false);
  useEffect(() => {
    if (menuInit.current || !window.AppMenu) return;
    menuInit.current = true;
    window.AppMenu.init({
      button: '#appMenuBtn',
      productName: 'AutoBotHtsH',
      icon: './icon.png',
      tagline: { en: 'Personal HTS (KIS quotes) + r003 trading bot viewer and control', ko: '개인 HTS(KIS 조회) + r003 자동매매 봇 뷰어·제어' },
      description: {
        en: 'HtsH windows (charts, current price, stock information, watchlist, rankings, indices, news - KIS OpenAPI market data; the order window sends manual orders the user confirms) together with the AutoBotH windows (bot control, data jobs, tick collector, condition pipeline, symbol board, timeline, bot chart, holdings, trade results, paper trading, bot connection settings). Bot actions go through the server control script; the app itself never places orders.',
        ko: 'HtsH 창(차트, 현재가, 종목정보, 관심종목, 순위, 지수, 뉴스 - KIS OpenAPI 시세 조회, 주문 창은 사용자가 직접 넣는 수동 주문만)과 AutoBotH 창(봇 제어, 데이터 작업, 수집기, 조건 파이프라인, 종목 보드, 타임라인, 봇 차트, 보유 현황, 매매 결과, 가상 매매, 봇 설정·연결)을 한 화면에서 씁니다. 봇 조작은 서버 제어 스크립트를 거치며 앱이 직접 주문하지 않습니다.',
      },
      onSettings,
      items: [
        { id: 'master', label: { en: 'Refresh stock master', ko: '종목 마스터 새로고침' }, icon: '↻', onClick: () => void window.hts.refreshMaster().then(() => window.hts.authState().then((a) => useStore.getState().setAuth(a))) },
        { id: 'bot', label: { en: 'Bot connection settings', ko: '봇 설정·연결' }, icon: '⚙', onClick: () => void useStore.getState().openBot('settings') },
        { id: 'rebound', label: { en: 'Rebound watcher settings', ko: '반등 감시 설정' }, icon: '◉', onClick: () => window.dispatchEvent(new Event('rebound-settings')) },
        { id: 'theme', label: { en: 'Switch theme (system / light / dark)', ko: '테마 전환 (시스템 / 라이트 / 다크)' }, icon: '◐', onClick: cycleTheme },
        { id: 'layout', label: { en: 'Reset window layout', ko: '창 배치 초기화' }, icon: '▦', onClick: () => window.confirm('열린 창을 모두 닫고 배치를 초기화할까요?') && resetLayout() },
      ],
      lang: () => 'ko',
    });
  }, [onSettings, resetLayout]);

  const mode = auth?.mode;
  const rt = auth?.rt;
  return (
    <header className="titlebar" onDoubleClick={(e) => e.target === e.currentTarget && window.winCtl.toggleMaximize()}>
      <span className="tb-brand">
        <img src="./icon.png" alt="" draggable={false} />
        AutoBotHtsH
      </span>
      <div className="tb-status" onDoubleClick={(e) => e.target === e.currentTarget && window.winCtl.toggleMaximize()}>
        {auth?.status === 'in' && (
          <>
            <b className={`badge ${mode === 'demo' ? 'demo' : auth.env}`}>{mode === 'demo' ? '데모' : auth.env === 'real' ? '실전 서버' : '모의 서버'}</b>
            {mode === 'guest' && (
              <b className="badge guest" title={`게스트 모드 - ${auth.guest?.url || ''} 의 AutoBotHtsH를 통해 시세를 받습니다 (실시간 연결 없음, 주기적으로 갱신)`}>
                게스트
              </b>
            )}
            {/* [2026-11-26] the order window exists now: "조회 전용" only where nothing can be ordered (guest) */}
            {mode === 'guest' && (
              <b className="badge ro" title="게스트 모드는 시세 조회만 합니다. 주문은 KIS 로그인한 PC 의 주문 창에서만 됩니다.">
                조회 전용
              </b>
            )}
            <span className={`rt rt-${rt?.status || 'off'}`} title={rt?.msg || ''}>
              <i /> 실시간 {rt?.status === 'off' && rt?.msg === RT_YIELD_MSG ? '꺼짐 (봇 우선)' : rt?.status === 'on' ? '연결' : rt?.status === 'connecting' ? '연결 중' : rt?.status === 'error' ? '오류' : '대기'}
            </span>
            <ReboundChip />
            <ReboundUnread />
            <KisHealthChip />
            {mode === 'kis' && auth.keyHint && <span className="muted">앱키 {auth.keyHint}</span>}
            <span className="muted" title={auth.master.error || ''}>
              종목 {auth.master.size.toLocaleString()}
              {auth.master.error ? ' (마스터 갱신 실패)' : ''}
            </span>
            <IndexTicker />
          </>
        )}
      </div>
      {auth?.status === 'in' && <BotStatusTitle />}
      <WindowButtons />
    </header>
  );
}

function OpenWinItem({ win, front }: { win: Win; front: boolean }) {
  const sym = useSymbol(SYMBOL_WINS.includes(win.type) ? win.code : '');
  // [2026-11-29] the tab says the window kind only (user): the symbol shown is in the search box on the left; the tooltip keeps it
  const label = WIN_TITLE[win.type];
  return (
    <button
      type="button"
      className={`ow-item ${front ? 'on' : ''} ${win.min ? 'min' : ''}`}
      title={`${label}${sym?.name ? ` ${sym.name}` : ''}${win.min ? ' (최소화됨)' : ''} - 누르면 앞으로, 앞에 있는 창을 누르면 최소화`}
      onClick={() => (front ? useStore.getState().toggleMin(win.id) : useStore.getState().focus(win.id))}
    >
      {label}
    </button>
  );
}

/** [2026-11-24] open windows in opening order; the active one is marked, minimized ones are dimmed */
export function OpenWinList() {
  const wins = useStore((s) => s.wins);
  const active = useStore((s) => s.active);
  return (
    <div className="open-wins">
      {wins.length ? wins.map((w) => <OpenWinItem key={w.id} win={w} front={w.id === active && !w.min} />) : <span className="muted">열린 창 없음</span>}
    </div>
  );
}

const ARR: [ArrangeMode | 'min' | 'restore' | 'close', string][] = [
  ['cascade', '계단식'],
  ['tile', '바둑판식'],
  ['rows', '가로로 나란히'],
  ['cols', '세로로 나란히'],
  ['min', '모두 최소화'],
  ['restore', '모두 복원'],
  ['close', '모두 닫기'],
];
/** the menubar's last group: window arrangement + layout presets (the old 창 정렬 ▾ menu) */
const ARRANGE = 'arrange';

/** [2026-12-25] (user 2026-12-25) a 매매 방식 entry's mode badge - the AutoBotH sidebar's reading: rule / Edge AI / VWAP from
 *  strategyModes (the running bot's values while it runs, else the stored ones), VRM from the VRM banner state (as the timeline's
 *  VRM tab and the control window's VRM card) */
function MethodBadge({ method }: { method: MethodTab }) {
  const control = useBot((s) => s.control);
  const vrm = useVrmBoard(control.vrm, botRunningOf(control));
  if (method === 'all') return null;
  let text: string;
  let tone: BadgeTone;
  let tip = '';
  if (method === 'vrm') [text, tone, tip] = vrmBadge(vrm);
  else [text, tone] = modeBadge(strategyModes(control)[method]);
  return (
    <i className={`dd-mode ${tone}`} title={tip || undefined}>
      {text}
    </i>
  );
}

const itemKey = (it: MenuItem): string => (it.kind === 'win' ? it.win : it.kind === 'bot' ? it.tab : it.kind === 'method' ? `method-${it.method}` : 'rebound');

/** [2026-12-25] (user 2026-12-25: 상단 메뉴바를 기능별 드롭다운으로) the toolbar menubar: MENU_GROUPS (toolbarMenus.ts) and 창 배치, one
 *  dropdown open at a time.
 *  - mouse: a click on a group button opens / closes its menu, the pointer on another group's button moves the open menu there; a pick,
 *    a click outside or Esc closes it (the old "closes when the pointer leaves the menu" is gone: keyboard use, the preset name field)
 *  - keyboard: ↓ / Enter / Space on a group button open its menu on the first entry (↑: the last), ↑ ↓ Home End move in the menu,
 *    ← → go to the group beside, Esc closes back to the group button, focus leaving the menubar closes it
 *  - the entries open what the old buttons / menus did (open on the active window's symbol / openBot / the rebound event; the method
 *    entries open the method board on that method, AutoBotH's sidebar entries); Ctrl+K / Alt+1~8 stay in App.tsx, shown beside their entry */
function MenuBar() {
  const area = useStore((s) => s.area);
  const customPresets = useStore((s) => s.customPresets);
  const openWins = useStore((s) => s.wins);
  const methodTab = useBot((s) => s.methodTab);
  const { open, openBot, arrange, minimizeAll, restoreAll, closeAll, applyPreset, savePreset, deletePreset } = useStore.getState();
  const [menu, setMenu] = useState<string | null>(null);
  const [presetName, setPresetName] = useState('');
  const close = () => setMenu(null);
  const barRef = useOutsideClose<HTMLSpanElement>(menu !== null, close);
  // the entry to focus once a menu opened by the keyboard is there
  const focusTo = useRef<'first' | 'last' | null>(null);
  // (agy1 P3) set while the menubar itself moves the focus to another group's button (pointer / ← →): its blur is no "focus left"
  const moving = useRef(false);
  const keys = [...MENU_GROUPS.map((g) => g.key), ARRANGE];
  const entries = () => Array.from(barRef.current?.querySelectorAll<HTMLElement>('.dd-menu [role="menuitem"]:not(:disabled)') ?? []);
  const focusEntry = (which: 'first' | 'last') => {
    const all = entries();
    all[which === 'first' ? 0 : all.length - 1]?.focus();
  };
  const buttonOf = (key: string) => barRef.current?.querySelector<HTMLElement>(`[data-menu="${key}"]`) ?? null;
  const focusButton = (key: string) => {
    moving.current = true;
    try {
      buttonOf(key)?.focus();
    } finally {
      moving.current = false;
    }
  };
  useEffect(() => {
    if (!menu || !focusTo.current) return;
    const which = focusTo.current;
    focusTo.current = null;
    focusEntry(which);
  }, [menu]);
  const has = (t: WinType) => openWins.some((w) => w.type === t);
  const pick = (fn: () => void) => () => {
    close();
    fn();
  };
  const run = (it: MenuItem) => {
    const s = useStore.getState();
    runEntry(it, s.wins.find((w) => w.id === s.active)?.code || s.lastCode, {
      open,
      openBot,
      openMethod: (m) => useBot.getState().openMethod(m),
      rebound: () => window.dispatchEvent(new Event('rebound-settings')),
    });
  };
  const entry = (it: MenuItem) => {
    const label = it.kind === 'bot' ? BOT_TITLE[it.tab] : it.label;
    const on =
      it.kind === 'win' ? has(it.win) : it.kind === 'bot' ? has(botWinOf(it.tab)) : it.kind === 'method' ? has(botWinOf('method')) && methodTab === it.method : has('rebound');
    const tip =
      it.kind === 'win'
        ? `${WIN_TITLE[it.win]} 창 열기`
        : it.kind === 'bot'
          ? `${BOT_TITLE[it.tab]} 창 열기 (열려 있으면 앞으로)`
          : it.kind === 'method'
            ? `${BOT_TITLE.method} 창 - ${it.label} (열려 있으면 앞으로)`
            : '바닥 반등 감시 설정 · 알림 히스토리 · 카카오톡';
    const keysOf = shortcutOf(it);
    return (
      <button key={itemKey(it)} type="button" role="menuitem" className={on ? 'dd-item on' : 'dd-item'} title={tip} onClick={pick(() => run(it))}>
        <span className="dd-label">{label}</span>
        {it.kind === 'method' && <MethodBadge method={it.method} />}
        {keysOf && <span className="dd-key">{keysOf}</span>}
      </button>
    );
  };
  const trigger = (key: string, label: string, tip: string) => (
    <button
      type="button"
      data-menu={key}
      className={menu === key ? 'mb-btn open' : 'mb-btn'}
      aria-haspopup="menu"
      aria-expanded={menu === key}
      title={tip}
      onClick={(e) => {
        if (menu === key) return close();
        if (e.detail === 0) focusTo.current = 'first'; // Enter / Space: on its first entry
        setMenu(key);
      }}
      onMouseEnter={() => {
        if (!menu || menu === key) return;
        // (agy1 P2) the keyboard focus follows when it is in the menubar (a group button / an entry of the menu that goes away), so
        // ↓ ← → Esc work from the menu that is open now
        if (barRef.current?.contains(document.activeElement)) focusButton(key);
        setMenu(key);
      }}
    >
      {label} ▾
    </button>
  );
  const onKey = (e: React.KeyboardEvent<HTMLSpanElement>) => {
    const t = e.target as HTMLElement;
    const all = entries();
    const a = menuKey(e.key, { menu, button: t.dataset.menu, inMenu: !!t.closest('.dd-menu'), inInput: t.tagName === 'INPUT', entry: all.indexOf(t), entries: all.length }, keys);
    if (!a) return;
    e.preventDefault();
    if (a.act === 'close') {
      close();
      focusButton(a.focus);
    } else if (a.act === 'open') {
      focusTo.current = a.focus;
      setMenu(a.key);
    } else if (a.act === 'button') {
      focusButton(a.key);
      if (a.open) setMenu(a.key);
    } else if (a.act === 'entry') focusEntry(a.which);
    else all[a.to]?.focus();
  };
  const presets = [...builtInPresets(area), ...customPresets];
  return (
    <span
      className="menubar"
      role="menubar"
      aria-label="메뉴"
      ref={barRef}
      onKeyDown={onKey}
      onBlur={(e) => {
        // focus moved out of the open group (Tab to another group's button or past the menubar, a window): closed (agy1 P3: Tab to
        // the next group button kept the old menu open). Not when the menubar moves it itself (pointer / ← →, `moving`), nor when it
        // goes to nothing (relatedTarget null: a click on a plain spot of a menu, the old menu's entry unmounted) - clicks outside
        // close it through useOutsideClose
        const to = e.relatedTarget as Node | null;
        if (!menu || moving.current || !to) return;
        if (!buttonOf(menu)?.parentElement?.contains(to)) close();
      }}
    >
      {MENU_GROUPS.map((g, i) => (
        <Fragment key={g.key}>
          {g.bot && !MENU_GROUPS[i - 1]?.bot && <span className="tb-sep" />}
          <span className="dropdown">
            {trigger(g.key, g.label, g.tip)}
            {menu === g.key && (
              <span className="dd-menu" role="menu" aria-label={g.label}>
                {g.items.map(entry)}
              </span>
            )}
          </span>
        </Fragment>
      ))}
      <span className="tb-sep" />
      <span className="dropdown">
        {trigger(ARRANGE, '창 배치', '창 정렬 · 레이아웃 프리셋 · 단축키')}
        {menu === ARRANGE && (
          <span className="dd-menu" role="menu" aria-label="창 배치">
            <span className="dd-caption">창 정렬</span>
            {ARR.map(([k, label]) => (
              <button
                key={k}
                type="button"
                role="menuitem"
                className="dd-item"
                onClick={pick(() => {
                  if (k === 'min') minimizeAll();
                  else if (k === 'restore') restoreAll();
                  else if (k === 'close') window.confirm('열린 창을 모두 닫을까요?') && closeAll();
                  else arrange(k);
                })}
              >
                <span className="dd-label">{label}</span>
              </button>
            ))}
            <span className="dd-caption">레이아웃 프리셋</span>
            {presets.map((p) => (
              <span key={p.id} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                <button type="button" role="menuitem" className="dd-item" style={{ flex: 1 }} onClick={pick(() => applyPreset(p))}>
                  <span className="dd-label">{p.name}</span>
                </button>
                {!p.builtIn && (
                  <button
                    type="button"
                    className="mini"
                    title="프리셋 삭제"
                    onClick={(e) => {
                      e.stopPropagation();
                      deletePreset(p.id);
                    }}
                  >
                    ✕
                  </button>
                )}
              </span>
            ))}
            <div style={{ display: 'flex', gap: 4, padding: '4px 6px' }} onClick={(e) => e.stopPropagation()}>
              <input
                value={presetName}
                placeholder="프리셋 이름"
                onChange={(e) => setPresetName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && savePreset(presetName)) setPresetName('');
                }}
                style={{ width: 96 }}
              />
              <button
                type="button"
                className="mini"
                disabled={!presetName.trim() || !openWins.length}
                onClick={() => {
                  if (savePreset(presetName)) setPresetName('');
                }}
              >
                저장
              </button>
            </div>
            <span className="dd-caption" title={SHORTCUT_LIST.map((s) => `${s.keys}: ${s.label}`).join('\n')}>
              단축키: Ctrl+K 검색 · Alt+1~8 창
            </span>
          </span>
        )}
      </span>
    </span>
  );
}

export function Toolbar() {
  const active = useStore((s) => s.wins.find((w) => w.id === s.active));
  const lastCode = useStore((s) => s.lastCode);
  const { open, setCode } = useStore.getState();
  return (
    <div className="toolbar main-tb">
      <SymbolSearch
        value={active?.code || lastCode}
        showCurrent
        onPick={(code) => {
          if (active && SYMBOL_WINS.includes(active.type)) setCode(active.id, code);
          else open('chart', { code });
        }}
      />
      <span className="tb-sep" />
      <MenuBar />
    </div>
  );
}
