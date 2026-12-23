// Update log
// - [2026-12-07] type=feat (ALARM tab kept as today's rebound alert symbols - store syncAlarm at start, on an alert, every minute)
// - [2026-11-06] type=feat (App shell: title bar, toolbar, MDI workspace; the login screen covers the workspace until a KIS login or demo
//   mode; ☰ > 설정 reopens it (account switch / logout / forget saved key). A first login opens a starter layout (chart + current price +
//   watchlist, linked) when no saved layout exists)
// - [2026-11-19] type=feat (Watchlist file read at start; picks files of the watchlist folder checked every 30 s)
// - [2026-11-20] type=feat (Thin scrollbars shown only at the right / bottom edge of a scroll area - installEdgeScrollbars)
// - [2026-11-20] type=feat (AutoBotHtsH: AutoBotH status line under the toolbar (BotStatusStrip) and its confirmation dialog)
// - [2026-11-24] type=feat (Strip under the toolbar: open windows (OpenWinList) left, bot status details right; connection / bot / day
//   moved to the title bar)
// - [2026-11-20] type=fix (<details> popovers (bot y축 항목) close on a click outside them - installDetailsAutoClose)
// - [2026-11-21] type=feat (A rebound alert popup's "열기" shows its symbol in every symbol window (setCodeAll))
// - [2026-11-21] type=feat (☰ > 반등 감시 설정 opens the rebound settings dialog (window event 'rebound-settings'))
// - [2026-11-23] type=feat (user 2026-11-23: the bot's r004 (종목 선별 -> 감시목록 반영) becomes the watchlist tab of the next trading
//   day at the front - store.syncR004 at start and every 60 s)
// - [2026-11-23] type=feat (user 2026-11-23: 'rebound-settings' opens the rebound window (MDI window 'rebound') instead of a dialog;
//   detail 'history' switches it to the history tab)
import { useEffect, useState } from 'react';
import { useStore } from './store';
import { OpenWinList, TitleBar, Toolbar } from './components/Chrome';
import { Workspace } from './components/Workspace';
import { Login } from './components/Login';
import { installEdgeScrollbars } from './edgeScrollbars';
import { installDetailsAutoClose } from './hooks';
import { BotConfirm, BotStatusDetails } from './windows/BotWindow';
import { isInputTarget, matchShortcut } from '../../shared/shortcuts';

export function App() {
  const auth = useStore((s) => s.auth);
  const [settings, setSettings] = useState(false);
  useEffect(() => {
    // [2026-11-23] the rebound window (one per app); detail 'history': the title bar's unread badge shows the history tab
    const open = (e: Event) => {
      const st = useStore.getState();
      const id = st.open('rebound');
      if ((e as CustomEvent).detail === 'history') st.setOpts(id, { tab: 'history' });
    };
    // [2026-11-27] the rule-trade settings window (bot control > 규칙 매매 > 세부 설정)
    const openRules = () => void useStore.getState().open('rules');
    window.addEventListener('rebound-settings', open);
    const openStrategy = (e: Event) => void useStore.getState().open((e as CustomEvent).detail === 'vwap' ? 'vwapcfg' : 'edgecfg');
    const openHtsOrder = (e: Event) => {
      const d = (e as CustomEvent<{ code?: string; side?: 'buy' | 'sell'; price?: number }>).detail;
      if (d?.code) useStore.getState().openOrder(d.code, d.side === 'buy' ? 'buy' : 'sell', d.price);
    };
    window.addEventListener('rule-settings', openRules);
    window.addEventListener('strategy-settings', openStrategy);
    window.addEventListener('hts-open-order', openHtsOrder);
    return () => {
      window.removeEventListener('rebound-settings', open);
      window.removeEventListener('rule-settings', openRules);
      window.removeEventListener('strategy-settings', openStrategy);
      window.removeEventListener('hts-open-order', openHtsOrder);
    };
  }, []);
  const loggedIn = auth?.status === 'in';

  useEffect(() => {
    if (!loggedIn) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const act = matchShortcut({
        key: e.key,
        ctrlKey: e.ctrlKey,
        altKey: e.altKey,
        metaKey: e.metaKey,
        shiftKey: e.shiftKey,
        inInput: isInputTarget(e.target),
      });
      if (!act) return;
      e.preventDefault();
      if (act === 'focusSearch') {
        const inp = document.querySelector<HTMLInputElement>('.main-tb .sym-search input');
        inp?.focus();
        inp?.select();
        return;
      }
      const st = useStore.getState();
      const activeCode = st.wins.find((w) => w.id === st.active)?.code || st.lastCode;
      if (act.startsWith('win:')) {
        const t = act.slice(4) as 'chart' | 'quote' | 'order' | 'watch';
        st.open(t, { code: activeCode });
      } else if (act.startsWith('bot:')) {
        const b = act.slice(4) as 'control' | 'positions' | 'trades' | 'paper';
        st.openBot(b);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [loggedIn]);

  // [2026-11-20] scrollbars appear at the edge under the cursor
  useEffect(() => installEdgeScrollbars(), []);
  useEffect(() => installDetailsAutoClose(), []);

  // [2026-11-19] watchlist file (%APPDATA%\htsh\watchlist) + picks files -> MMDD tabs
  useEffect(() => {
    void useStore.getState().initWatch();
    const t = setInterval(() => void useStore.getState().syncPicks(), 30000);
    // [2026-11-23] bot r004 -> tab of its trading day (each call runs r016 on the bot host, so once a minute)
    const first = setTimeout(() => void useStore.getState().syncR004(), 8000);
    const t2 = setInterval(() => void useStore.getState().syncR004(), 60000);
    // [2026-12-07] (user 2026-12-07) today's alert symbols -> the ALARM tab: at start, on each new alert and once a minute (day turn)
    const a0 = setTimeout(() => void useStore.getState().syncAlarm(), 3000);
    const a1 = setInterval(() => void useStore.getState().syncAlarm(), 60000);
    const offAlarm = window.hts.onReboundUnread(() => void useStore.getState().syncAlarm());
    return () => (clearInterval(t), clearTimeout(first), clearInterval(t2), clearTimeout(a0), clearInterval(a1), void offAlarm());
  }, []);

  // [2026-11-21] rebound alert popup > 열기
  useEffect(() => {
    // [2026-11-23] ... and the chart window comes to the front (opened when there is none, restored when minimized) - user 2026-11-23
    // [2026-12-04] (user 2026-12-04) an alert's 열기: the rebound window, 히스토리 tab, that alert picked (histFocus + a nonce so the
    // same alert can be shown again); the test popup has no history item and still opens the chart
    const off = window.hts.onReboundOpen(({ code, id }) => {
      const st = useStore.getState();
      if (!id) {
        st.setCodeAll(code);
        st.open('chart', { code });
        return;
      }
      const wid = st.open('rebound');
      st.setOpts(wid, { tab: 'history', histFocus: id, histFocusAt: Date.now() });
    });
    const offNews = window.hts.onNewsOpen(({ code, id }) => {
      const st = useStore.getState();
      const wid = st.open('news', { code });
      st.setOpts(wid, { newsTab: id ? 'alerts' : 'feed', newsFocusId: id, newsFocusAt: Date.now() });
    });
    return () => (void off(), void offNews());
  }, []);

  useEffect(() => {
    if (!loggedIn) return;
    const s = useStore.getState();
    if (s.wins.length) return;
    // starter layout
    s.open('chart', { code: s.lastCode, link: 1 });
    s.open('quote', { code: s.lastCode, link: 1 });
    s.open('watch', { link: 1 });
    s.arrange('tile');
  }, [loggedIn]);

  return (
    <div className="app">
      <TitleBar onSettings={() => setSettings(true)} />
      {loggedIn && <Toolbar />}
      {loggedIn && (
        <div className="status-strip">
          <OpenWinList />
          <BotStatusDetails />
        </div>
      )}
      {loggedIn ? <Workspace /> : <div className="workspace-wrap" />}
      {auth && (!loggedIn || settings) && <Login onClose={loggedIn ? () => setSettings(false) : undefined} />}
      {loggedIn && auth.mode === 'demo' && <div className="demo-banner">데모 모드 - 가상 데이터입니다. ☰ → 설정에서 KIS 앱키로 로그인하세요.</div>}
      <BotConfirm />
    </div>
  );
}
