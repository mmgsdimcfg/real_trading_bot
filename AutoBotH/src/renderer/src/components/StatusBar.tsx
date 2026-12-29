/*
 * Update log
 * - [2026-12-13] type=fix - (Codex 14th re-review) the bot running / stopped / not known from botRunningOf (shared/strategy): a status
 *   without its running field beside reported running values is the running bot's, as the cards / the summary (was !!status.running)
 * - [2026-11-04] type=feat - Top status bar: connection, day (live/past), last receive time, files/bytes, lines, parse warnings,
 *   market regime, watch-list split, condition source
 * - [2026-11-06] type=feat - The status bar is now the window's title bar (TermH style, frame:false): app icon + "AutoBotH", a gap,
 *   the status items, then ☰ (shared app-menu.js: 설정 / 업데이트 확인 / AutoBotH 정보) and minimize / maximize-restore / close.
 *   Empty space drags the window; double-click toggles maximize
 * - [2026-11-07] type=feat - Theme button left of ☰: 시스템 ◐ -> 라이트 ☀ -> 다크 ☾ (theme.ts)
 * - [2026-11-07] type=feat - Past day: price files download progress ("주가 받는 중 3/22", then "주가 로컬 보관" or the failure count)
 * - [2026-11-07] type=feat - Past day in replay: the day pill shows "재현 HH:MM:SS" instead of "1회 로드"
 * - [2026-11-05] type=feat - Bot summary (봇: 실행 중 / 정지 / 미적용 변경 N, dry-run marker, external r003 warning) - opens the 제어 tab
 * - [2026-11-10] type=feat - Title bar like the new layout: plain "AutoBotH", left = connection (이 PC · 연결됨) / bot / day + LIVE,
 *   right = one muted line (수신 · 경고 · 시장 · 감시 · 조건); files/bytes/lines moved into the tooltips
 * - [2026-11-10] type=feat - App icon (line chart, scripts/make-icon.cjs) left of "AutoBotH" again
 * - [2026-11-10] type=feat - Host tag in the connection item (이 PC / 라즈베리파이) and "☕ 절전 방지" while the local r003 keeps the PC awake
 * - [2026-11-20] type=feat - AutoBotHtsH: StatusBar({ embedded }) - only the status line (connection / bot / day / details), shown
 *   under the combined app's toolbar; the title bar, ☰ menu and window buttons are the HtsH ones there
 * - [2026-11-24] type=feat - AutoBotHtsH: StatusBar({ embedded, part }) - part 'left' (connection / bot / day / 절전 방지) goes to the
 *   right end of the combined app's title bar, part 'right' (message + details) stays in the strip under the toolbar
 */

import { useEffect, useState } from 'react';
import { useStore } from '../store';
import { fmtBytes, fmtInt } from '../lib';
import { fmtKstTime, ymdDash } from '../../../shared/time';
import { botSummary, pendingCount } from '../../../shared/control';
import { botRunningOf } from '../../../shared/strategy';
import { BOT_LABEL } from '../views/ControlView';
import { applyTheme, loadTheme, THEME_ICON, THEME_LABEL, THEME_NEXT, type ThemeChoice } from '../theme';

/** ☰ menu (app-menu.js is a classic script loaded before the React module runs) */
function useAppMenu(openSettings: () => void, off = false) {
  useEffect(() => {
    if (off) return;
    window.AppMenu?.init({
      button: '#appMenuBtn',
      productName: 'AutoBotH',
      icon: './icon.png',
      tagline: { en: 'Condition pipeline viewer and remote control for the r003 trading bot', ko: 'r003 자동매매 봇 조건 파이프라인 뷰어·원격 제어' },
      description: {
        en: 'Reads the r003 trading bot logs over SSH and shows how each symbol moves through the buy and sell conditions, with price charts, indicators and trade results. Starts and stops the bot, edits its settings and watchlist through the server control script.',
        ko: 'SSH로 r003 자동매매 봇의 로그를 읽어 종목별 매수·매도 조건 진행을 보여 주고, 주가 차트·보조지표·매매 결과를 함께 표시합니다. 서버 제어 스크립트를 통해 봇 실행·정지, 설정값과 감시목록 수정을 할 수 있습니다.',
      },
      onSettings: openSettings,
      lang: () => 'ko',
    });
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
}

function WindowButtons() {
  const [max, setMax] = useState(false);
  const [theme, setTheme] = useState<ThemeChoice>(loadTheme);
  useEffect(() => {
    void window.winCtl.isMaximized().then(setMax);
    return window.winCtl.onMaximized(setMax);
  }, []);
  return (
    <div className="win-controls">
      <button
        type="button"
        className="win-btn win-theme"
        title={`테마: ${THEME_LABEL[theme]} (누르면 ${THEME_LABEL[THEME_NEXT[theme]]})`}
        onClick={() => {
          const next = THEME_NEXT[theme];
          applyTheme(next);
          setTheme(next);
        }}
      >
        {THEME_ICON[theme]}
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

const CONN_LABEL: Record<string, string> = {
  idle: '연결 안 됨',
  connecting: '연결 중…',
  connected: '연결됨',
  reconnecting: '재연결 대기',
  error: '연결 오류',
  local: '로컬 폴더',
};
const SRC_LABEL: Record<string, string> = { server: '서버', cache: '캐시', bundled: '내장본' };

export function StatusBar({ embedded = false, part }: { embedded?: boolean; part?: 'left' | 'right' } = {}) {
  const status = useStore((s) => s.status);
  const snap = useStore((s) => s.snapshot);
  const setTab = useStore((s) => s.setTab);
  useAppMenu(() => setTab('settings'), embedded);
  const control = useStore((s) => s.control);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);

  const bytes = snap?.files.reduce((a, f) => a + f.offset, 0) || 0;
  const retry = status.nextRetryAt ? Math.max(0, Math.round((status.nextRetryAt - now) / 1000)) : null;
  const ago = status.lastReceivedAt ? Math.round((now - status.lastReceivedAt) / 1000) : null;
  const botRun = botRunningOf(control);
  const bot = botSummary(control.status, botRun);
  const nPend = botRun === true ? pendingCount(control.status) : 0;

  // Left: what is connected, the bot and the day. Right: the day's details as one "a · b · c" line (secondary information)
  const connText = `${status.conn !== 'idle' && status.conn !== 'local' ? (status.mode === 'local' ? '이 PC · ' : '라즈베리파이 · ') : ''}${CONN_LABEL[status.conn] || status.conn}${retry !== null && status.conn === 'reconnecting' ? ` (${retry}s)` : ''}`;
  const filesTip = snap?.files.map((f) => `${f.name}  ${f.offset}/${f.size}`).join('\n') || '';
  const leftItems = (
      <>
        <span className={`conn conn-${status.conn}`} title={status.message || ''}>
          {connText}
        </span>
        {(control.status || control.busy) && (
          <button
            className={`sb-item linklike bot bot-${bot}`}
            onClick={() => setTab('control')}
            title={control.error ? `상태 조회 오류: ${control.error}` : '제어 탭 열기'}
          >
            봇 {control.busy ? `${control.busy}…` : BOT_LABEL[bot]}
            {botRun === true && control.status?.dry_run ? ' (dry-run)' : ''}
            {nPend > 0 && <b className="pill pend">미적용 변경 {nPend}</b>}
          </button>
        )}
        <span className="sb-item">
          {status.date ? ymdDash(status.date) : '날짜 없음'}
          <b className={status.live ? 'pill live' : snap?.replay?.cursor != null ? 'pill replay-pill' : 'pill'}>
            {status.live ? 'LIVE' : snap?.replay?.cursor != null ? `재현 ${fmtKstTime(snap.replay.cursor)}` : '1회 로드'}
          </b>
        </span>
        {status.keepAwake && (
          <span className="sb-item muted" title="이 PC의 r003이나 틱 수집기가 실행 중이라 화면을 켜 둔 채 절전을 막고 있습니다 (앱이 켜져 있는 동안)">
            절전 방지
          </span>
        )}
      </>
  );
  const rightItems = (
      <>
        {status.message && <span className="sb-msg" title={status.message}>{status.message}</span>}
        <span className="sb-right">
          {status.prefetch && status.prefetch.date === status.date && (
            <span
              className={status.prefetch.failed ? 'warn-text' : ''}
              title={`지난 날짜의 주가 파일(틱·1분봉·일봉, 전날 예열분 포함)을 이 PC에 받아 둡니다. 받은 뒤에는 연결 없이도 차트가 보입니다.${status.prefetch.error ? `\n마지막 오류: ${status.prefetch.error}` : ''}`}
            >
              {status.prefetch.done < status.prefetch.total
                ? `주가 받는 중 ${status.prefetch.done}/${status.prefetch.total}`
                : status.prefetch.failed
                  ? `주가 ${status.prefetch.failed}종목 실패`
                  : '주가 로컬 보관'}
            </span>
          )}
          {status.lastReceivedAt && (
            <span title={`마지막으로 새 바이트를 받은 시각 (${ago}s 전)\n파일 ${snap?.files.length || 0} · ${fmtBytes(bytes)} · ${fmtInt(snap?.lines)}줄\n${filesTip}`}>
              수신 {fmtKstTime(status.lastReceivedAt)}
            </span>
          )}
          <button className={`linklike ${snap?.warnings ? 'warn' : ''}`} onClick={() => setTab('settings')} title="알 수 없는 태그/사유 목록 (설정 화면)">
            경고 {fmtInt(snap?.warnings || 0)}
          </button>
          <span>시장 {snap?.regime || 'N/A'}</span>
          {snap?.wl && (
            <span>
              감시 {snap.wl.active}/{snap.wl.backup}
            </span>
          )}
          <span title={`파일 ${snap?.files.length || 0} · ${fmtBytes(bytes)} · ${fmtInt(snap?.lines)}줄`}>조건 {SRC_LABEL[status.conditionsSource || ''] || '-'}</span>
        </span>
      </>
  );
  if (part === 'left') return <div className="statusbar sb-left">{leftItems}</div>;
  if (part === 'right') return <div className="statusbar">{rightItems}</div>;
  const line = (
      <div className="statusbar" onDoubleClick={(e) => !embedded && e.target === e.currentTarget && window.winCtl.toggleMaximize()}>
        {leftItems}
        {rightItems}
      </div>
  );
  if (embedded) return line;
  return (
    <header className="titlebar" onDoubleClick={(e) => e.target === e.currentTarget && window.winCtl.toggleMaximize()}>
      <span className="tb-brand">
        <img src="./icon.png" alt="" draggable={false} />
        AutoBotH
      </span>
      {line}
      <WindowButtons />
    </header>
  );
}
