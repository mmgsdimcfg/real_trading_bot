/*
 * Update log
 * - [2026-12-05] type=feat - Bot line: "· 한도 밖 N종목" (r016 collector.over_cap - watch codes after the 40th, never subscribed by g011);
 *   구독 누락 counts only the first 40 now
 * - [2026-12-04] type=feat - (user 2026-12-04) 매매 시간 per method: each method card has its own 매매 시간 (server RULE_ / EDGE_ /
 *   VWAP_NXT_TRADING - first values rule = 프리 / 애프터 + 정규장, Edge AI / VWAP = 정규장만), the top row applies one choice to all
 *   three (methods disagree: neither button lit, "방식별 다름"). The three method cards share one order: header -> 실행 대상 (two
 *   boxes; the rule trade's Normal / Extended are boxes too) -> 청산 방식 -> 매수 조건 -> 실제 주문 한도 -> 매매 시간 -> links
 * - [2026-12-02] type=feat - (user 2026-12-02) 매매 방식: the six unit cards become three method cards (components/MethodCards: ON | OFF,
 *   then Normal · Extended / 가상 · 실전, and for Edge AI / VWAP "실전 끄면 보유분" 청산 계속 / 직접 관리). Every method on / off switch
 *   of the tab (the cards and the per-method cards below: on / off, Normal · Extended, 실제 매매, 가상 매수, 규칙 매매 방식으로 전환)
 *   is usable only while r003 is stopped (methodLock) - the exits / limits stay editable
 * - [2026-12-01] type=perf - 매매 시간 / 청산 기준 / 실전 한도 / 전체 되돌리기 store with { quick } too (user 2026-12-01: every save)
 * - [2026-12-01] type=perf - the mode switches (전략 / 규칙 변형 / 자동 매도 / 범위 / 가상 매수) store with ctlSet { quick }: free again once
 *   the mode states are read back, the rest re-read in the background (user 2026-12-01)
 * - [2026-11-29] type=feat - 매매 방식 card (user 2026-11-28): the six units on top (규칙 Normal · Extended, Edge AI 가상 · 실전,
 *   VWAP 가상 · 실전) with the on / off switches that were on the method board (useMethodSwitch.setUnit - same confirmations; of
 *   each pair one is on) and the running bot's state beside the stored switch; 매매 시간 (정규장만 / 프리 · 애프터 + 정규장 =
 *   server ENABLE_NXT_TRADING, switching the monitoring hours on with it when needed). Charts / quotes do not follow it.
 * - [2026-11-28] type=feat - 봇 상태 card: "마지막 실행 종료" line while the bot is stopped and r016 status.last_exit is set (why the
 *   last start ended before trading - closed day, standby, another r003, KIS login, empty watchlist; lastExitText)
 * - [2026-11-05] type=feat - Control tab (guide 2.1): r003 service state (running/PID/start time/restarts/mode/profile), risk
 *   profile + dry-run choice, 실행/정지/재시작 with the guide's enable rules (start = not running and no external r003), a spinner
 *   while the main process waits for the unit to settle, the external-r003 warning, pending-restart items (overrides with
 *   [기본값으로], env, watchlist), override errors, and the last 20 history rows (`history -n 20`). Confirmations (live orders,
 *   market hours) are shown by the main process. Server times are shown as the server's KST strings, unconverted
 * - [2026-11-07] type=fix - Mode label: status.dry_run is null while the bot is stopped (no running snapshot); it was shown as a red
 *   '실주문'. Now '-' when stopped, '확인 불가' when running without a snapshot, dry-run/실주문 only from the snapshot
 * - [2026-11-10] type=feat - Local mode: host line (hostname, systemd / r020 supervisor, host role primary|standby with a switch,
 *   tick collector state + 시작), PeerPanel for the other host (status, its r003 stop, standby/primary, watchlist copy), local
 *   wording for the external-r003 warning and the restart note
 * - [2026-11-11] type=feat - "매매 실행 위치" section on top (HostPanel): this PC and the Raspberry Pi as two rows (role, r003, tick
 *   collector), the selected row is the host [실행] starts r003 on; [여기서 실행] on the other row saves runMode and reconnects
 *   (no trip to 설정/연결). HostLine + PeerPanel merged into it; role / collector / peer stop / watchlist copy moved under "고급".
 *   The start button says where it starts ("이 PC에서 실행" / "라즈베리파이에서 실행")
 * - [2026-11-11] type=fix - Host row: tick collector shows its symbol count and "구독 누락 n종목" (watch codes it does not collect)
 *   with a [수집기 재시작] button on the selected host
 * - [2026-11-11] type=feat - Card layout (reference design): every block is a card with a head row (title, muted subtitle / count,
 *   the actions on the right). 매매 실행 위치 = radio rows (host, role, r003 state, tick collector); 봇 상태 = buttons in the head
 *   ([재시작] [정지] [<host>에서 실행]), a 4-cell stat strip (상태 / 모드 / 시작 / PID · 재시작), then the profile row with the
 *   external-r003 / restart note on the right; 미적용 변경 and 최근 변경 이력 as cards. [정지] is red while r003 runs
 * - [2026-11-11] type=feat - "!" next to the profile select (ProfileInfo): one-line summary of conservative / neutral / aggressive
 *   and a table of the keys each profile changes (server risk_profiles/*.json), plus what stays the same in all of them
 * - [2026-11-18] type=perf - Peer status, change history, override list and Edge AI model: the last answers (dataCache) are shown
 *   at once when the tab is opened again, then refreshed
 * - [2026-11-25] type=feat - layout (user 2026-11-25): dry-run right beside the profile's "!" (the description opens below); 매매 방식 as
 *   a box with one block per feature - 규칙 매매 / Edge AI 매매 (sub-options indented: 가상 매수 (locked on - real orders are a later
 *   server feature), 신호 후보만 기록, 청산 기준) / 반등 알림 - and a separate 매도 설정 group (자동 매도, 자동 매도 대상)
 * - [2026-11-25] type=feat - every trading kind is paired with its exits right under it (user): 규칙 매매 > 청산 방식 (the built-in
 *   exits by 자동 매도, ruleExitDefaultText) + 추가 기준 (RuleExitEdit); Edge AI 매매 > 청산 방식 (PaperExitEdit). Unsaved input
 *   marks the 적용 button red with a "변경됨" note (exits and live limits)
 * - [2026-11-25] type=feat - 청산 기준 has one row per trading kind (user): 규칙 매매 (server RULE_EXIT_*, RuleExitEdit - empty = not
 *   applied) and Edge AI 매매 (EDGE_ONLY_*, PaperExitEdit)
 * - [2026-11-25] type=feat - layout (user): 청산 기준 on top (not under Edge AI), 매매 방식 = 규칙 매매 / Edge AI 매매 with the sub
 *   checkboxes 실제 매매 (EDGE_LIVE_ORDERS) / 가상 매매 (the opposite of EDGE_ONLY_LOG_ONLY; "신호 후보만 기록" is gone - both
 *   unchecked = candidates only), 반등 알림 as its own group
 * - [2026-11-26] type=feat - 매매 방식 tiles follow their own width (user 2026-11-26, design mock): field labels stay on one line, the
 *   Edge AI limits are a 4-column grid that becomes 2 x 2 in a narrow tile with 적용 on the line of the 현황 text (beside the fields
 *   again in a wide tile), the exit row's 적용 drops under the fields and the 실행 대상 cards stack in a narrow tile (container
 *   queries on .tm-card); 1회 금액 / 하루 손실 한도 show thousands separators (sent without them)
 * - [2026-11-25] type=feat - Edge AI 매매 > "가상 매수" can be unchecked (server EDGE_LIVE_ORDERS): Edge AI live orders beside the
 *   rule strategy. Its limits (1회 금액 / 동시 보유 / 하루 횟수 / 하루 손실 한도, EdgeLiveLimitsEdit) and today's edge summary
 *   (r016 status edge_live) appear below; needs 자동 매도 = 전체 (the server refuses the other combinations); an older server
 *   keeps the checkbox locked
 * - [2026-11-25] type=feat - 매매 방식 = checkboxes 규칙 매매 (server RULE_BUY_ENABLED) / Edge AI 가상 매매 (EDGE_ONLY_MODE) / 반등 알림
 *   (AutoBotHtsH only, found through window.api.reboundStatus / reboundEnable) in any combination (user 2026-11-25, Codex review).
 *   The checkboxes never change TRADING_STRATEGY_MODE; a server on edge / basic shows it with a 규칙 매매 방식으로 전환 button
 * - [2026-11-25] type=feat - the exits box is "Edge AI 청산": one place for the paper runner and the edge strategy's real sells
 *   (server r006 reads the same keys), shown in paper and edge mode; empty box = the model (paper) / the server default (edge)
 * - [2026-11-25] type=feat - 가상 청산 익절 / 손절 / 보유 시간 boxes beside 가상 매수 실행 (server r001 EDGE_ONLY_TP_PCT /
 *   EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN, empty = the model's label shown as the placeholder; r003 restart, new paper buys only)
 * - [2026-11-25] type=fix - Edge AI exit boxes (user: Backspace did nothing): the boxes were empty and showed the model's value as
 *   the placeholder. They now hold the value as text (stored value, or the model's value standing for a stored 0), an empty box is
 *   not saved and says so, 0 = the model's / server's value
 * - [2026-11-25] type=feat - design (user mock): 매매 방식 is its own card with one tile per kind (icon, name, Switch, exits as
 *   labelled fields ExitField, the rule engine as chips RULE_EXIT_CHIPS, 실행 대상 as option cards), 반등 알림 / 매도 설정 tiles;
 *   line icons (Ico) in every card head, stat tiles and rounded host rows in the rest of the tab (styles.css)
 * - [2026-11-25] type=fix - the tiles of a row have the same height; 반등 알림 narrow / 매도 설정 wide like the mock (user)
 */

import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { AUTO_SELL_KEY, AUTO_SELL_KO, AUTO_SELL_MODES, AUTO_SELL_SCOPE_KEY, AUTO_SELL_SCOPE_KO, AUTO_SELL_SCOPES, autoSellOf, autoSellScopeOf, type AutoSellScope, edgeLabelKo, edgeCutText, VWAP_MODE_KEY, VWAP_STEPS, vwapExitNote, vwapExitChanges, VWAP_LIVE_KEY, VWAP_LIVE_ON_WARNING, vwapLiveLimitChanges, parseVwapLiveSummary, RULE_VARIANT_KEY, RULE_VARIANTS, RULE_VARIANT_KO, RULE_VARIANT_NOTE, ruleVariantOf, type RuleVariant, TRADE_MODE_KO, tradeModeChanges, tradeModeOf, PAPER_LOG_ONLY_KEY, type AutoSellMode, type EdgeModelInfo, type TradeMode, PAPER_EXIT_KINDS, paperExitChanges, paperExitInput, type PaperExitKind, type PaperExitState, comboChanges, comboLabel, TRADE_KIND_KO, type TradeKind, EDGE_LIVE_KEY, EDGE_LIVE_ON_WARNING, edgeLiveExitNote, COMMON_EXIT_NOTE, ruleExitChanges, EDGE_LIVE_LIMIT_KINDS, EDGE_LIVE_LIMIT_KO, EDGE_LIVE_LIMIT_RANGE, EDGE_LIVE_LIMIT_UNIT, edgeLiveLimitChanges, edgeLiveLimitInput, edgeLiveSummaryText, parseEdgeLiveSummary, type EdgeLiveLimitKind, type EdgeLiveLimits, closeTextOf, closeChipOf, DAY_CLOSE_KEY } from '../../../shared/paper';
import { useStore } from '../store';
import { useMethodSwitch } from '../components/useMethodSwitch';
import { unitInfos } from '../../../shared/methodUnits';
import { MethodCards, methodLock } from '../components/MethodCards';
import { peek, put } from '../dataCache';
import type { RunMode } from '../../../shared/types';
import {
  collectorReasonKo,
  botSummary,
  fmtValue,
  historyText,
  lastExitText,
  NXT_KEY,
  NXT_TRADE_KEY,
  NXT_METHOD_KEYS,
  methodNxtOn,
  methodNxtRunning,
  type NxtMethod,
  pctHint,
  pendingCount,
  RISK_PROFILES,
  serviceButtons,
  type HistoryRow,
  type R016Status,
  type RiskProfile,
  type SchemaKey,
} from '../../../shared/control';

const isoShow = (s: string | null | undefined) => (s ? s.replace('T', ' ').slice(0, 19) : '-');
/** "HH:MM:SS" of a server KST string (the date stays in the tooltip) */
const timeOnly = (s: string | null | undefined) => (s ? isoShow(s).slice(11) || '-' : '-');

export const BOT_LABEL: Record<string, string> = {
  unknown: '상태 모름',
  running: '실행 중',
  starting: '시작 중',
  stopping: '정지 중',
  stopped: '정지',
  failed: '실패(정지)',
  external: '서비스 밖에서 실행 중',
};

const BUSY_LABEL: Record<string, string> = {
  start: '실행 중… 서비스가 올라올 때까지 확인합니다',
  stop: '정지 중… r003이 상태를 저장하고 내려갈 때까지 최대 90초 걸릴 수 있습니다',
  restart: '재시작 중… 정지(최대 90초) 후 다시 시작합니다',
};

const ACTION_LABEL: Record<string, string> = {
  set: '설정',
  unset: '기본값',
  reset: '전체 되돌림',
  env: '실행 환경',
  watchlist: '감시목록',
  'service.start': '실행',
  'service.stop': '정지',
  'service.restart': '재시작',
  role: '호스트 역할',
  'collector.start': '틱 수집기 시작',
  'collector.restart': '틱 수집기 재시작',
};

const roleLabel = (r: string | undefined) => (r === 'standby' ? 'standby (매매 안 함)' : 'primary (매매 호스트)');

/**
 * [2026-11-11] What the three risk profiles change (server live_trading/risk_profiles/<name>.json, applied over r001 when r003
 * starts - only keys the live code reads are listed; TAKE_PROFIT_PERCENT / STOP_LOSS_* in those files are legacy and unused).
 * Hard stop (-3.5% after 4 min), ATR stop (1.5 x ATR, never closer than -3.5%), TP1 (+3.0%, 40%) and profit lock are the same in every profile.
 */
const PROFILE_SUMMARY: Record<RiskProfile, string> = {
  conservative: '보수 - 종목당 30만원, 작은 반납에도 빨리 정리',
  neutral: '중립 - 종목당 50만원, 기본값 (현재 실전 기준)',
  aggressive: '공격 - 종목당 70만원, 되돌림을 더 참고 추세를 길게 탐',
};
const PROFILE_ROWS: { k: string; v: Record<RiskProfile, string>; hint?: string }[] = [
  { k: '종목당 주문 금액 상한', v: { conservative: '30만원', neutral: '50만원', aggressive: '70만원' } },
  { k: '익절 후 트레일 (1차 익절 뒤 잔량, 고점 대비)', v: { conservative: '사용 안 함', neutral: '-1.0%', aggressive: '-0.7%' }, hint: 'ENABLE_TP_EXTENSION_TRAILING / TP_EXTENSION_TRAIL_FROM_PEAK' },
  { k: '트레일링 스탑 (고점 대비 반납)', v: { conservative: '-1.2%', neutral: '-1.5%', aggressive: '-2.8%' }, hint: 'TRAILING_STOP_FROM_PEAK' },
  { k: '매수 직후 급락 가드 (0~4분)', v: { conservative: '-3.5% · 25초', neutral: '-3.5% · 60초', aggressive: '-3.5% · 60초' }, hint: 'POST_BUY_BB_DROP_PCT / POST_BUY_DROP_CONFIRM_SECONDS' },
  { k: '본전 실패 가드 (무장 손익 · 반납 · 확인)', v: { conservative: '+0.6% · 0.45% · 20초', neutral: '+1.0% · 0.8% · 60초', aggressive: '+1.2% · 1.0% · 45초' }, hint: 'BREAKEVEN_FAIL_ARM_PNL / GIVEBACK_PCT / CONFIRM_SECONDS' },
  { k: '무추세 청산 (보유 · 고점 미만 · 손익 이하 · 확인)', v: { conservative: '15분 · +0.2% · -0.35% · 60초', neutral: '20분 · +0.3% · -0.45% · 90초', aggressive: '25분 · +0.5% · -0.8% · 120초' }, hint: 'NO_TREND_EXIT_*' },
];

/** "!" next to the profile select: a toggle that shows what each profile changes */
/** children: what stays right beside the "!" (dry-run, user 2026-11-25) - the description panel opens below them on its own line */
function ProfileInfo({ current, children }: { current: RiskProfile; children?: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className={`mini info${open ? ' on' : ''}`} title="프로파일 3개가 무엇을 바꾸는지 보기" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        !
      </button>
      {children}
      {open && (
        <div className="profile-info">
          <ul className="small">
            {RISK_PROFILES.map((p) => (
              <li key={p} className={p === current ? 'cur' : ''}>
                <b>{p}</b> {PROFILE_SUMMARY[p]}
                {p === current && <span className="pill live">선택됨</span>}
              </li>
            ))}
          </ul>
          <table className="grid compact">
            <thead>
              <tr>
                <th>항목</th>
                {RISK_PROFILES.map((p) => (
                  <th key={p} className={p === current ? 'cur' : ''}>
                    {p}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {PROFILE_ROWS.map((r) => (
                <tr key={r.k} className="nohover" title={r.hint || ''}>
                  <td>{r.k}</td>
                  {RISK_PROFILES.map((p) => (
                    <td key={p} className={p === current ? 'cur' : ''}>
                      {r.v[p]}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            모든 프로파일에서 같은 것: 하드스탑 -3.5% (매수 4분 뒤 활성, 10초 확인), ATR 손절 1.5×ATR·최소 -3.5% (4분 뒤, 20초 확인), 1차 익절 +3.0%에 40% (ATR 연동), 이익 잠금 +1.0% 뒤
            -0.4% 반납 시 전량, 당일 청산은 제어 탭의 매매 시간 · 당일 청산 설정을 따름 (정규장만 15:20 / 프리 · 애프터면 NXT 가능 종목 19:59:50). 값은 서버 live_trading/risk_profiles/*.json 기준이며 바꾼 프로파일은 다음 실행/재시작부터
            적용됩니다.
          </p>
        </div>
      )}
    </>
  );
}

const HOST_NAME: Record<RunMode, string> = { local: '이 PC', remote: '라즈베리파이' };

/** [2026-11-25] line icons of the card heads / trading tiles (design mock) */
const ICO: Record<string, string> = {
  mode: 'M4 7h10M18 7h2M4 17h4M12 17h8M14 5v4M8 15v4',
  rules: 'M5 7h14M5 12h10M5 17h6',
  edge: 'M12 4l1.8 4.7 4.7 1.8-4.7 1.8L12 17l-1.8-4.7-4.7-1.8 4.7-1.8zM18.5 15.5l.7 1.8 1.8.7-1.8.7-.7 1.8-.7-1.8-1.8-.7 1.8-.7z',
  bell: 'M6 16v-5a6 6 0 0 1 12 0v5l1.5 2h-15zM10 20a2 2 0 0 0 4 0',
  sell: 'M4 8h13M14 5l3 3-3 3M20 16H7M10 13l-3 3 3 3',
  host: 'M4 5h16v6H4zM4 13h16v6H4zM7.5 8h.01M7.5 16h.01',
  bot: 'M3 12h4l2.5-6 4 12 2.5-6H21',
  pending: 'M12 7v5l3 2M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z',
  hist: 'M5 6h14M5 12h14M5 18h9',
};
function Ico({ n }: { n: string }) {
  return (
    <span className="c-ico" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
        <path d={ICO[n] || ''} />
      </svg>
    </span>
  );
}

/** [2026-11-25] on / off switch (a checkbox drawn as a switch) */
function Switch({ checked, disabled, title, onChange }: { checked: boolean; disabled?: boolean; title?: string; onChange: (on: boolean) => void }) {
  return (
    <label className={`sw${disabled ? ' dis' : ''}`} title={title}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <i />
    </label>
  );
}

/**
 * 매매 실행 위치: both hosts as radio rows (role, r003, tick collector). The checked row is the host the [실행] button starts r003
 * on (= settings.runMode / the open connection); checking the other row saves runMode and reconnects (what 설정/연결 > 실행 위치 >
 * [저장 후 연결] did). Role switches, collector start, the other host's r003 stop and the watchlist copy stay under "고급".
 */
function HostPanel() {
  const control = useStore((s) => s.control);
  const status = useStore((s) => s.status);
  const settings = useStore((s) => s.settings);
  const bumpHistory = useStore((s) => s.bumpHistory);
  const connected = status.conn === 'connected';
  const mode: RunMode = (connected && status.mode) || settings?.runMode || 'remote';
  const peerKind: RunMode = mode === 'local' ? 'remote' : 'local';
  const self = connected ? control.status : null;
  // [2026-11-18] last answers (dataCache) shown at once when the tab is opened again, then refreshed
  const [peer, setPeer] = useState<R016Status | null>(() => peek<R016Status>('control:peer') || null);
  const [peerErr, setPeerErr] = useState('');
  const [busy, setBusy] = useState(false);
  const [switching, setSwitching] = useState(false);
  const [msg, setMsg] = useState('');
  const ctlBusy = !!control.busy;

  const loadPeer = async () => {
    setBusy(true);
    setPeerErr('');
    const r = await window.api.peerStatus();
    setBusy(false);
    if (r.ok && r.data) setPeer(put('control:peer', r.data));
    else {
      setPeer(null);
      setPeerErr(r.notConfigured ? `설정되지 않음 (${r.error})` : `상태 확인 실패: ${r.error}`);
    }
  };
  useEffect(() => {
    if (connected) void loadPeer();
    else {
      setPeer(null);
      setPeerErr('');
    }
  }, [connected, mode]); // eslint-disable-line react-hooks/exhaustive-deps

  /** make `kind` the host that [실행] starts r003 on: save runMode, then connect (the view, the control and the scheduler follow) */
  const switchTo = async (kind: RunMode) => {
    if (!settings || switching) return;
    setSwitching(true);
    setMsg(kind === mode ? `${HOST_NAME[kind]}에 연결 중…` : `실행 위치를 ${HOST_NAME[kind]}로 바꾸는 중…`);
    const s = await window.api.saveSettings({ ...settings, runMode: kind });
    if (!s.ok) {
      setMsg(`실패: ${s.error}`);
      setSwitching(false);
      return;
    }
    useStore.setState({ settings: s.settings });
    const r = await window.api.connect();
    setSwitching(false);
    setMsg(r.ok ? `이제 [실행]은 ${HOST_NAME[kind]}에서 r003을 시작합니다.` : `${HOST_NAME[kind]} 연결 실패: ${r.error} - 설정/연결 탭에서 ${HOST_NAME[kind]} 연결 정보를 확인하세요.`);
  };

  const act = async (fn: () => Promise<{ ok: boolean; error?: string; cancelled?: boolean }>, okMsg: string, reloadPeer = true) => {
    setBusy(true);
    setMsg('');
    const r = await fn();
    setBusy(false);
    if (r.cancelled) return;
    setMsg(r.ok ? okMsg : `실패: ${r.error}`);
    bumpHistory();
    if (reloadPeer) await loadPeer();
  };
  const restartCollector = async () => {
    setMsg('틱 수집기 재시작 중…');
    const res = await window.api.ctlCollectorRestart();
    const d = res.data || {};
    setMsg(res.ok ? (d.restarted ? `틱 수집기를 현재 감시목록으로 다시 시작했습니다 (pid ${d.pid})` : `틱 수집기를 멈췄습니다${d.window ? ` - 다시 시작 안 함: ${d.window}` : ''}`) : `실패: ${res.error}`);
  };
  const startCollector = async () => {
    setMsg('틱 수집기 시작 중…');
    const res = await window.api.ctlCollectorStart(false);
    const d = res.data as { already_running?: boolean; pid?: number } | undefined;
    setMsg(res.ok ? (d?.already_running ? `이미 실행 중 (pid ${d.pid})` : `시작했습니다 (pid ${d?.pid})`) : `실패: ${collectorReasonKo(res.error)}`);
  };

  const selfRole = self?.host?.role?.role;
  const peerRole = peer?.host?.role?.role;
  const peerName = HOST_NAME[peerKind];
  const anyBusy = busy || switching || ctlBusy;

  const row = (kind: RunMode) => {
    const selected = kind === mode;
    const st = selected ? self : peer;
    const role = st?.host?.role?.role;
    const s = botSummary(st);
    const hostText = st?.host ? st.host.hostname : kind === 'local' ? 'Windows' : 'Linux · SSH';
    const coll = st?.collector;
    return (
      <label key={kind} className={`host-row${selected ? ' sel' : ''}`} title={selected ? '[실행]을 누르면 이 호스트에서 r003이 시작됩니다' : `실행 위치를 ${HOST_NAME[kind]}로 바꿉니다 (설정 저장 후 다시 연결)`}>
        <input type="radio" name="run-host" checked={selected} disabled={anyBusy} onChange={() => void switchTo(kind)} />
        <span className="hn">
          {HOST_NAME[kind]}
          <span>{hostText}</span>
        </span>
        <span className={role === 'standby' ? 'muted' : ''} title={st?.host?.role?.set ? `${st.host.role.by || ''} ${st.host.role.at || ''} ${st.host.role.note || ''}` : st?.host ? '역할 파일 없음 = primary' : ''}>
          {st?.host ? (role === 'standby' ? 'standby' : 'primary') : st ? '이전 버전 (git pull 필요)' : '-'}
        </span>
        <span>
          {st ? (
            <span className={`bot bot-${s}`}>
              <i className="dot" />
              {BOT_LABEL[s]}
            </span>
          ) : (
            <span className="muted small">{selected ? (connected ? '상태 확인 중…' : '연결 안 됨') : peerErr || '확인 안 됨'}</span>
          )}
        </span>
        <span className="muted small">
          {st && (
            <>
              틱 수집기 {coll?.running ? `실행 중${coll.symbols ? ` (${coll.symbols}종목)` : ''}` : '정지'}
              {coll?.running && !!coll.missing?.length && (
                <>
                  {' '}
                  <span className="warn-text" title={`수집기가 시작된 뒤 감시목록에 들어온 종목 - 틱 파일이 없어 1분봉 트리거가 평가되지 않습니다: ${coll.missing.join(', ')}`}>
                    구독 누락 {coll.missing.length}종목
                  </span>{' '}
                  {selected && (
                    <button className="mini" disabled={anyBusy || !connected} onClick={(e) => (e.preventDefault(), void restartCollector())}>
                      수집기 재시작
                    </button>
                  )}
                </>
              )}
              {coll?.running && !!coll.over_cap?.length && (
                <span title={`KIS 웹소켓은 한 세션에 40종목까지 - 감시목록 41번째부터는 틱을 받지 않습니다 (그 종목은 틱 트리거 없이 1분봉 조건으로 판단, Edge AI · VWAP 은 1분봉만 씀): ${coll.over_cap.join(', ')}`}>
                  {' '}· 한도 밖 {coll.over_cap.length}종목
                </span>
              )}
            </>
          )}
        </span>
      </label>
    );
  };

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <Ico n="host" />
          <span className="title">매매 실행 위치</span>
          <span className="sub">r003은 계좌당 한 호스트에서만 실행됩니다</span>
        </div>
        <div className="card-actions">
          {!connected && (
            <button className="primary" disabled={switching} onClick={() => void switchTo(mode)}>
              {HOST_NAME[mode]}에 연결
            </button>
          )}
          <button disabled={anyBusy || !connected} onClick={() => void loadPeer()}>
            {peerName} 상태 확인
          </button>
        </div>
      </div>
      <div className="host-rows">
        {row('local')}
        {row('remote')}
      </div>
      {(msg || busy || switching) && (
        <div className="card-row">
          {(busy || switching) && <i className="spinner" />}
          {msg && <span className={/실패/.test(msg) ? 'err-text small' : 'muted small'}>{msg}</span>}
        </div>
      )}
      <details className="adv card-adv">
        <summary>고급: 역할 바꾸기 · 틱 수집기 · {peerName} r003 정지 · 감시목록 복사</summary>
        <p className="muted small">
          [실행]은 시작 전에 {peerName}를 확인해 r003이 돌고 있으면 거부하고, primary 이면 standby 로 바꾼 뒤 {HOST_NAME[mode]}를 primary 로 해서 시작합니다 (standby 호스트는
          r003 시작을 거부하고 틱 수집기 cron 을 띄우지 않습니다). 아래 버튼은 그 역할을 손으로 바꿀 때만 씁니다.
        </p>
        <div className="actions">
          <span className="muted small">{HOST_NAME[mode]}:</span>
          {selfRole === 'standby' ? (
            <button className="mini" disabled={anyBusy || !connected} onClick={() => void act(() => window.api.ctlRole('primary'), `${HOST_NAME[mode]}를 primary 로 바꿨습니다.`, false)}>
              primary 로
            </button>
          ) : (
            <button
              className="mini"
              disabled={anyBusy || !connected || !self?.host || !!self?.running}
              title={self?.running ? 'r003 실행 중에는 standby 로 바꿀 수 없습니다' : ''}
              onClick={() => void act(() => window.api.ctlRole('standby'), `${HOST_NAME[mode]}를 standby 로 바꿨습니다.`, false)}
            >
              standby 로
            </button>
          )}
          {mode === 'local' && !self?.collector?.running && (
            <button className="mini" disabled={anyBusy || !connected || selfRole === 'standby'} onClick={() => void startCollector()}>
              틱 수집기 시작
            </button>
          )}
          <span className="muted small">{peerName}:</span>
          <button className="mini" disabled={anyBusy || !peer?.running} onClick={() => void act(() => window.api.peerStop(), `${peerName} r003 을 정지했습니다.`)}>
            r003 정지
          </button>
          <button className="mini" disabled={anyBusy || !peer?.host || peerRole === 'standby' || !!peer?.running} onClick={() => void act(() => window.api.peerRole('standby'), `${peerName}를 standby 로 바꿨습니다.`)}>
            standby 로
          </button>
          <button className="mini" disabled={anyBusy || !peer?.host || peerRole !== 'standby'} onClick={() => void act(() => window.api.peerRole('primary'), `${peerName}를 primary 로 바꿨습니다.`)}>
            primary 로
          </button>
          <button className="mini" disabled={anyBusy || !peer} onClick={() => void act(() => window.api.peerSyncWatchlist(), `감시목록을 ${peerName}로 보냈습니다.`)}>
            감시목록 보내기 →
          </button>
        </div>
        <p className="muted small">
          노트북을 못 쓰는 날: 라즈베리파이 줄을 고른 뒤 [라즈베리파이에서 실행]. 노트북이 켜져 있으면 자동으로 standby 가 됩니다. 장 마감 후 자동 작업이 끝나면 새 감시목록이
          라즈베리파이로도 복사됩니다 (설정).
        </p>
      </details>
    </section>
  );
}

export function ControlView() {
  const control = useStore((s) => s.control);
  const openResults = useStore((s) => s.openResults);
  const openMethod = useStore((s) => s.openMethod);
  const connected = useStore((s) => s.status.conn === 'connected');
  const isLocal = useStore((s) => s.status.mode === 'local');
  const historyRev = useStore((s) => s.historyRev);
  const bumpHistory = useStore((s) => s.bumpHistory);
  // [2026-11-27] rule-trade card "세부 설정": its own window (window event 'rule-settings' - a dialog here, an MDI window in AutoBotHtsH)
  const condDoc = useStore((s) => s.conditions);
  const st = control.status;
  const [mode, setMode] = useState<{ dryRun: boolean; profile: RiskProfile } | null>(null);
  const [history, setHistory] = useState<HistoryRow[]>(() => peek<HistoryRow[]>('control:history') || []);
  const [histErr, setHistErr] = useState('');
  const [overrides, setOverrides] = useState<SchemaKey[]>(() => peek<SchemaKey[]>('control:overrides') || []);
  const [msg, setMsg] = useState('');

  // form follows the server until the user changes it
  const dryRun = mode?.dryRun ?? st?.dry_run ?? false;
  const paper = control.paper;
  const strategy = control.strategy;
  const tradeMode = tradeModeOf(strategy?.effective, paper?.effective);
  const runningMode = tradeModeOf(strategy?.running ?? strategy?.effective, paper?.running ?? paper?.effective);
  const modePending = !!strategy && strategy.running !== null && (strategy.pending || !!paper?.pending || runningMode !== tradeMode);
  const [modeBusy, setModeBusy] = useState(false);
  const setTradeMode = async (next: TradeMode) => {
    const changes = tradeModeChanges(next);
    if (!changes || next === tradeMode) return;
    if (
      next === 'edge' &&
      !window.confirm(
        'Edge AI 방식은 모델 신호만으로 실제 주문을 냅니다.\n\n' +
          '과거 검증(2026-08-14~11-11, 58일)에서는 모든 확률 기준에서 거래당 -0.43 ~ -0.58% 손실이었습니다.\n' +
          '매도는 +2.0% 익절 / -1.7% 손절 / 60분 경과로 고정됩니다. 일일 손실 한도와 동시 보유 상한은 그대로 적용됩니다.\n\n' +
          'r003 재시작 후부터 적용됩니다. 바꿀까요?',
      )
    )
      return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet(changes, { quick: true });
      if (!r.ok) window.alert(`매매 방식을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setModeBusy(false);
    }
  };
  // [2026-11-25] 매매 방식 = any combination of 규칙 매매 (server RULE_BUY_ENABLED) / Edge AI 가상 매매 (EDGE_ONLY_MODE paper) /
  // 반등 알림 (AutoBotHtsH app setting; AutoBotH has no rebound watcher). TRADING_STRATEGY_MODE is not touched by the checkboxes
  const ruleBuy = control.ruleBuy;
  const normalMode = !strategy || tradeMode === 'rules' || tradeMode === 'rules+paper'; // not read yet: the (disabled) checkboxes
  const rulesOn = ruleBuy ? ruleBuy.effective === 'true' : true;
  // [2026-11-27] VWAP trade (server VWAP_TRADE_MODE off / paper, r029) - the fourth kind beside rules / Edge AI / rebound
  const vwapMode = control.vwapMode;
  const vwapOn = vwapMode?.effective === 'paper';
  const vwapPending = !!vwapMode && vwapMode.running !== null && (vwapMode.pending || vwapMode.running !== vwapMode.effective);
  // [2026-11-27] VWAP trade live orders (server VWAP_TRADE_LIVE_ORDERS; off with the VWAP trade itself)
  const vwapLive = control.vwapLive;
  const vwapLiveOn = vwapOn && vwapLive?.effective === 'true';
  const vwapLiveRunning = (vwapLive?.running ?? vwapLive?.effective) === 'true';
  const vwapLivePending = !!vwapLive && vwapLive.running !== null && (vwapLive.pending || vwapLive.running !== vwapLive.effective);
  const vwapLimits = control.vwapLiveLimits;
  const vwapSummary = parseVwapLiveSummary(st);
  // [2026-11-27] rule strategy variant: normal / extended (server RULE_TRADE_VARIANT, applied after an r003 restart)
  const ruleVariant = control.ruleVariant;
  const variantNow = ruleVariantOf(ruleVariant?.effective);
  const variantPending = !!ruleVariant && ruleVariant.running !== null && (ruleVariant.pending || ruleVariantOf(ruleVariant.running) !== variantNow);
  const setVariant = async (next: RuleVariant) => {
    if (next === variantNow || !ruleVariant) return;
    if (next === 'extended' && !window.confirm(`규칙 매매를 Extended 로 바꿉니다.\n\n${RULE_VARIANT_NOTE.extended}.\n\n백테스트 초기값이며 수익성이 검증된 값이 아닙니다. r003 재시작 후 적용됩니다. 바꿀까요?`)) return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [RULE_VARIANT_KEY]: next }, { quick: true });
      const rej = r.data?.rejected?.[RULE_VARIANT_KEY];
      if (!r.ok || rej) window.alert(`규칙 매매 변형을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
      else bumpHistory();
    } finally {
      setModeBusy(false);
    }
  };
  const rulesRunning = ruleBuy ? (ruleBuy.running ?? ruleBuy.effective) === 'true' : true;
  const rulesPending = !!ruleBuy && ruleBuy.running !== null && (ruleBuy.pending || rulesRunning !== rulesOn);
  const paperOn = tradeMode === 'rules+paper';
  const paperRunning = runningMode === 'rules+paper';
  const rb = reboundApi();
  const [reboundOn, setReboundOn] = useState<boolean | null>(null);
  useEffect(() => {
    if (!rb) return;
    let alive = true;
    const load = () =>
      void rb
        .reboundStatus()
        .then((s) => alive && setReboundOn(!!s.enabled))
        .catch(() => undefined);
    load();
    const id = window.setInterval(load, 10000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const kinds: TradeKind[] = ['rules', 'paper']; // [2026-11-25] 매매 방식 = these two; 반등 알림 is its own group
  const comboNow = { rules: rulesOn, paper: paperOn, rebound: !!reboundOn };
  const comboRunning = { rules: rulesRunning, paper: paperRunning, rebound: !!reboundOn };
  const setKind = async (kind: TradeKind, on: boolean) => {
    if (kind === 'rebound') {
      if (!rb) return;
      const s = await rb.reboundEnable(on);
      setReboundOn(!!s.enabled);
      return;
    }
    await setServerKind(kind, on);
  };
  /** the server runs another strategy (edge = Edge AI real orders, basic): back to the rule-based strategy */
  const toNormal = async () => {
    if (
      !window.confirm(
        `서버 매매 방식(${strategy?.effective || '-'})을 규칙 매매 방식(normal)으로 바꿉니다.\n\n` +
          '이미 보유한 종목의 매도 규칙도 규칙 매매 방식으로 바뀝니다. Edge AI 가상 매매는 꺼진 상태로 시작합니다.\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?',
      )
    )
      return;
    await setTradeMode('rules');
  };
  // [2026-11-12] the Edge AI model in use (current_meta.json of the connected host), re-read every minute like the bot does
  const [edgeModel, setEdgeModel] = useState<EdgeModelInfo | null | undefined>(() => peek<EdgeModelInfo | null>('control:edge'));
  useEffect(() => {
    if (!connected) return setEdgeModel(undefined);
    let alive = true;
    const load = () =>
      void window.api.getEdgeModel().then((r) => {
        if (r.ok) put('control:edge', r.model);
        if (alive) setEdgeModel(r.ok ? r.model : peek<EdgeModelInfo | null>('control:edge'));
      });
    load();
    const id = window.setInterval(load, 60000);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [connected, isLocal]);
  // [2026-11-27] the method on / off handlers live in useMethodSwitch (shared with the method board, MethodView)
  const { setServerKind, setVwap, setVwapLive, setEdgeLive, setUnit } = useMethodSwitch({ setBusy: setModeBusy, edgeModel });
  // [2026-11-29] the six units: what is stored (the switch) and what the running bot does (the state line)
  const units = useMemo(() => unitInfos(control, st ? !!st.running : null, { dryRun: !!st?.dry_run }), [control, st]);
  // [2026-12-02] (user 2026-12-02) every method on / off switch of this tab is usable only while r003 is stopped
  const methodLocked = !!methodLock(st ? !!st.running : null);
  // [2026-11-29] 매매 시간: orders in the NXT sessions too (ENABLE_NXT_TRADING, needs the monitoring hours ENABLE_NXT_SESSION)
  // [2026-12-04] (user 2026-12-04) per method (RULE_ / EDGE_ / VWAP_NXT_TRADING) - the top row applies one choice to all three
  const nxt = control.nxt;
  const nxtTrade = nxt?.trade;
  const nxtMethods = nxt?.methods;
  const hoursOf = (m: NxtMethod) => methodNxtOn(nxt, m);
  const hoursRunningOf = (m: NxtMethod) => (nxt && st?.running ? methodNxtRunning(nxt, m) : null);
  const hoursPendingOf = (m: NxtMethod) => {
    const r = hoursRunningOf(m);
    return r !== null && r !== hoursOf(m);
  };
  const hoursEach = HOURS_METHODS.map(hoursOf);
  /** some method trades the NXT sessions (the common close text: NXT symbols at 19:59:50) */
  const hoursAll = hoursEach.some(Boolean);
  /** the top row: the one choice of all three (null = the methods differ) */
  const hoursSame: boolean | null = hoursEach.every((v) => v === hoursEach[0]) ? hoursEach[0] : null;
  const hoursPending = HOURS_METHODS.some(hoursPendingOf);
  // [2026-12-04] (user 2026-12-04) 매매 시간 개별 / 일괄: 일괄 = the top row sets all three (card rows off), 개별 = each card (top row off).
  // A view choice only (kept in localStorage); with no choice yet it follows the stored values (they differ -> 개별)
  const [hoursModePick, setHoursModePick] = useState<'bulk' | 'each' | null>(() => {
    const v = localStorage.getItem('ctl.hoursMode');
    return v === 'bulk' || v === 'each' ? v : null;
  });
  const hoursMode: 'bulk' | 'each' = hoursModePick ?? (hoursSame === null ? 'each' : 'bulk');
  const pickHoursMode = (m: 'bulk' | 'each') => {
    setHoursModePick(m);
    localStorage.setItem('ctl.hoursMode', m);
  };
  // [2026-12-03] (user 2026-12-03) 당일 청산 (server DAY_CLOSE_ENABLED): with 매매 시간 it decides when / whether holdings close for the day
  const dayCloseSt = control.dayClose;
  const dayCloseOn = dayCloseSt ? dayCloseSt.effective !== 'false' : true;
  const dayClosePending = !!dayCloseSt && !!st?.running && dayCloseSt.running !== null && (dayCloseSt.running !== 'false') !== dayCloseOn;
  // [2026-12-04 Codex] the methods differ: each one's close time
  const closeTextFor = (dayOn: boolean) =>
    hoursSame !== null || !dayOn ? closeTextOf(hoursAll, dayOn) : `당일 청산 - ${HOURS_METHODS.map((m) => `${METHOD_HOURS_KO[m]} ${closeChipOf(hoursOf(m), true)}`).join(' · ')}`;
  const closeText = closeTextFor(dayCloseOn);
  const setDayClose = async (on: boolean) => {
    if (!dayCloseSt || on === dayCloseOn) return;
    const text = on
      ? `규칙 · Edge AI · VWAP 매매 보유분을 매매 시간 끝에 정리합니다: ${closeTextFor(true)}.`
      : '당일 청산을 하지 않습니다. 보유분은 다음 날로 넘어가고, 다음 날에도 봇이 각 방식의 청산 기준(손절 · 익절 · 보유 시간 등)으로 관리합니다.\n'
        + '보유 시간 기준은 날을 넘겨 계산되므로 다음 날 장 시작 뒤 바로 시간 청산될 수 있습니다. 가상 매매 기록은 지금처럼 장 마감에 정리됩니다.';
    if (!window.confirm(`당일 청산: ${on ? '켬' : '끔'}\n\n${text}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [DAY_CLOSE_KEY]: on }, { quick: true });
      const rej = r.data?.rejected?.[DAY_CLOSE_KEY];
      if (!r.ok || rej) window.alert(`당일 청산 설정을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
      else bumpHistory();
    } finally {
      setModeBusy(false);
    }
  };
  const setHours = async (all: boolean) => {
    // [2026-12-04 Codex] nothing to store only when every stored key already says so (a common switch off can hide a method's true)
    const stored = nxtMethods
      ? HOURS_METHODS.every((m) => nxtMethods[m].effective === all) && (!nxtTrade || nxtTrade.effective === all) && (!all || nxt?.effective)
      : all === hoursSame;
    if (!nxt || stored) return;
    if (!all && !nxtTrade) return void window.alert('서버가 매매 시간 설정(ENABLE_NXT_TRADING)을 모릅니다. 서버 코드 갱신 후 바꿀 수 있습니다.');
    const text = (nxtMethods ? '규칙 · Edge AI · VWAP 매매 모두에 같은 매매 시간을 적용합니다 (각 카드에서 방식별로 다시 바꿀 수 있습니다).\n\n' : '')
      + (all
      ? '프리 / 애프터(NXT 08:00~08:50, 15:30~20:00)와 정규장 모두에서 매매합니다. Edge AI 의 실제 신규 매수는 정규장에서만 합니다 (모델 미지원).\n'
        + (dayCloseOn ? 'NXT 거래 가능 종목은 19:59:50 에, 나머지는 15:20 에 당일 청산합니다 (규칙 · Edge AI · VWAP 공통).' : '당일 청산은 꺼져 있습니다 (다음 날에도 청산 기준으로 관리).')
        + (nxt.effective ? '' : '\n\n모니터링 시간도 08:00~20:00 으로 함께 바뀝니다 (틱 수집기 · 장 마감 작업 시각이 따라갑니다).')
      : '정규장(09:00~15:30)에서만 매매합니다. NXT 시간에는 주문이 나가지 않고, ' + (dayCloseOn ? '보유분은 15:20 에 당일 청산합니다.\n' : '당일 청산은 꺼져 있어 보유분은 다음 날 정규장에서 관리합니다.\n')
        + '정규장 밖에서는 손절도 나가지 않습니다.\n\n'
        + '차트 · 현재가 등 조회 화면과 모니터링 시간은 그대로입니다.');
    if (!window.confirm(`매매 시간 (일괄): ${HOURS_KO(all)}\n\n${text}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setModeBusy(true);
    try {
      const changes: Record<string, boolean> = {};
      if (nxtTrade) changes[NXT_TRADE_KEY] = all;
      if (nxtMethods) for (const m of HOURS_METHODS) changes[NXT_METHOD_KEYS[m]] = all;
      if (all && !nxt.effective) changes[NXT_KEY] = true;
      const r = await window.api.ctlSet(changes, { quick: true }); // [2026-12-01] NXT is in the quick re-read
      const rej = Object.values(r.data?.rejected || {})[0];
      if (!r.ok || rej) window.alert(`매매 시간을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
      else bumpHistory();
    } finally {
      setModeBusy(false);
    }
  };
  /** [2026-12-04] one method's 매매 시간. Switching the common NXT switches on for it keeps the other methods as they show now */
  const setMethodHours = async (m: NxtMethod, all: boolean) => {
    if (!nxt || all === hoursOf(m)) return;
    if (!nxtMethods) {
      return void window.alert('서버가 방식별 매매 시간 설정(RULE_ / EDGE_ / VWAP_NXT_TRADING)을 모릅니다. 서버 코드 갱신 후 바꿀 수 있습니다.\n(위 "매매 시간 · 일괄" 은 지금도 쓸 수 있습니다)');
    }
    const text = (all ? METHOD_HOURS_ON[m] : `${METHOD_HOURS_KO[m]}는 정규장(09:00~15:30)에서만 매매합니다. NXT 시간에는 이 방식의 주문이 나가지 않습니다.`)
      + `\n${closeTextOf(all, dayCloseOn)} (이 방식 보유분).`
      + (all && !nxt.effective ? '\n\n모니터링 시간도 08:00~20:00 으로 함께 바뀝니다 (틱 수집기 · 장 마감 작업 시각이 따라갑니다).' : '');
    if (!window.confirm(`${METHOD_HOURS_KO[m]} 매매 시간: ${HOURS_KO(all)}\n\n${text}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    const changes: Record<string, boolean> = { [NXT_METHOD_KEYS[m]]: all };
    if (all && (!nxt.effective || (nxtTrade && !nxtTrade.effective))) {
      // the common switches were off: every method showed 정규장만 - the others keep it
      for (const o of HOURS_METHODS) if (o !== m) changes[NXT_METHOD_KEYS[o]] = false;
      if (nxtTrade && !nxtTrade.effective) changes[NXT_TRADE_KEY] = true;
      if (!nxt.effective) changes[NXT_KEY] = true;
    }
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet(changes, { quick: true });
      const rej = Object.values(r.data?.rejected || {})[0];
      if (!r.ok || rej) window.alert(`매매 시간을 바꾸지 못했습니다: ${rej || r.error || '알 수 없는 오류'}`);
      else bumpHistory();
    } finally {
      setModeBusy(false);
    }
  };
  /** [2026-12-04] the 매매 시간 section of a method card */
  const hoursRow = (m: NxtMethod) => {
    const on = hoursOf(m);
    const chip = closeChipOf(on, dayCloseOn);
    const run = hoursRunningOf(m);
    const off = busy || !connected || modeBusy || !nxt || hoursMode === 'bulk';
    return (
      <div className={`tm-sec${hoursMode === 'bulk' ? ' tm-hours-bulk' : ''}`}>
        <div className="tm-lab">
          매매 시간 <i>{on ? '08:00~19:59' : '09:00~15:20'} · {chip === '안 함' ? '당일 청산 안 함' : `당일 청산 ${chip}`}{m === 'edge' && on ? ' · 실제 신규 매수는 정규장만' : ''}{hoursMode === 'bulk' ? ' · 일괄 설정 중 (위 매매 시간에서 "개별" 을 고르면 바꿀 수 있습니다)' : ''}</i>
        </div>
        <div className="tm-hours-line">
          <div className="seg tm-hours-seg" title={`서버 ${NXT_METHOD_KEYS[m]} - 프리 / 애프터 포함은 위 일괄 설정의 공통 스위치(ENABLE_NXT_SESSION / ENABLE_NXT_TRADING)도 켜져 있어야 합니다`}>
            <button type="button" className={nxt && !on ? 'on' : ''} disabled={off} onClick={() => void setMethodHours(m, false)}>
              정규장만
            </button>
            <button type="button" className={on ? 'on' : ''} disabled={off} onClick={() => void setMethodHours(m, true)}>
              프리 / 애프터 + 정규장
            </button>
          </div>
          {run !== null && run !== on && <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {HOURS_KO(run)})</span>}
        </div>
      </div>
    );
  };
  // [2026-11-12] AUTO_SELL_MODE: which sells the bot makes by itself (all / only the net -2% stop / none)
  const autoSell = control.autoSell;
  const autoSellMode = autoSellOf(autoSell?.effective);
  const autoSellRunning = autoSellOf(autoSell?.running ?? autoSell?.effective);
  const autoSellPending = !!autoSell && autoSell.running !== null && (autoSell.pending || autoSellRunning !== autoSellMode);
  const setAutoSell = async (next: AutoSellMode) => {
    if (next === autoSellMode) return;
    // [2026-11-25] Edge AI live orders need the full automatic sells (the server refuses it too)
    if (next !== 'all' && control.edgeLive?.effective === 'true') {
      window.alert('Edge AI 실제 매매가 켜져 있어 자동 매도를 바꿀 수 없습니다.\n먼저 Edge AI 매매의 "실제 매매"를 끈 뒤 바꾸세요.');
      return;
    }
    const text =
      next === 'all'
        ? `봇이 익절·트레일링·손절을 자동으로 하고, ${closeText}.\n서버 EXIT_ENGINE_MODE=live(기본)이면 적응형 청산 엔진(분할 익절·고점 되돌림·손절·15:15 청산 - NXT 종목은 프리/애프터 설정 시 19:59 기준)이 매도를 판정합니다.`
        : next === 'stop_only'
          ? '봇은 수수료+거래세 포함 순손익 -2% 손절만 자동으로 매도합니다.\n익절·트레일링·당일 청산은 하지 않으므로 직접 매도해야 하고, 팔지 않으면 다음 날로 넘어갑니다.'
          : '봇은 어떤 매도도 하지 않습니다(손절 포함). 모든 매도를 직접 해야 하고, 팔지 않으면 다음 날로 넘어갑니다.';
    const edgeNote = control.edgeLive ? `\n\n단, ${edgeLiveExitNote(closeTextOf(hoursOf('edge'), dayCloseOn))}` : '';
    if (!window.confirm(`자동 매도: ${AUTO_SELL_KO[next]}\n\n${text}${edgeNote}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [AUTO_SELL_KEY]: next }, { quick: true });
      if (!r.ok) window.alert(`자동 매도 설정을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setModeBusy(false);
    }
  };
  // [2026-11-23] EDGE_ONLY_LOG_ONLY (user 2026-11-23: paper trading that is on should paper-buy): the checkbox beside 매매 방식
  // switches the new paper buys on / off; off = candidates are recorded only (the server default since 2026-11-20)
  const logOnly = control.paperLogOnly;
  const paperBuys = logOnly ? logOnly.effective !== 'true' : false;
  const paperBuysRunning = logOnly ? (logOnly.running ?? logOnly.effective) !== 'true' : false;
  const paperBuysPending = !!logOnly && logOnly.running !== null && (logOnly.pending || paperBuysRunning !== paperBuys);
  const setPaperBuys = async (on: boolean) => {
    const text = on
      ? 'Edge AI 신호가 뜨면 가상 매수 / 가상 청산을 기록합니다 (실제 주문 없음).'
      : '신규 가상 매수를 하지 않고, 신호가 뜬 봉을 후보로만 기록합니다. 이미 있는 가상 보유는 그대로 청산됩니다.';
    if (!window.confirm(`가상 매수 실행: ${on ? '켬' : '끔'}\n\n${text}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [PAPER_LOG_ONLY_KEY]: !on }, { quick: true });
      if (!r.ok) window.alert(`가상 매수 설정을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setModeBusy(false);
    }
  };
  // [2026-11-25] EDGE_LIVE_ORDERS: "가상 매수" unchecked = Edge AI live orders beside the rule strategy (real orders, small limits).
  // A server without the key keeps the checkbox locked on 가상 매수
  const edgeLive = control.edgeLive;
  const liveOn = edgeLive ? edgeLive.effective === 'true' : false;
  const liveRunning = edgeLive?.running === 'true'; // the running r003's value only (stopped / unknown: not running)
  const livePending = !!edgeLive && edgeLive.running !== null && (edgeLive.pending || liveRunning !== liveOn);
  const liveLimits = control.edgeLiveLimits;
  const liveSummary = parseEdgeLiveSummary(st);
  const liveHeld = !!liveSummary && (liveSummary.held.length > 0 || liveSummary.openBuys.length > 0);
  // [2026-11-27] real Edge AI orders only from a model that passed the promotion check (server r001 EDGE_LIVE_REQUIRE_PROMOTED:
  // r016 refuses to switch it on, r003 refuses each signal). undefined = model info not loaded yet - the server decides
  const modelNotPromoted = edgeModel !== undefined && !edgeModel?.promoted;
  // [2026-11-13] AUTO_SELL_SCOPE: the automatic sells sell only what the bot bought / the whole holding (hand-bought included)
  const sellScope = control.autoSellScope;
  const sellScopeMode = autoSellScopeOf(sellScope?.effective);
  const sellScopeRunning = autoSellScopeOf(sellScope?.running ?? sellScope?.effective);
  const sellScopePending = !!sellScope && sellScope.running !== null && (sellScope.pending || sellScopeRunning !== sellScopeMode);
  const setSellScope = async (next: AutoSellScope) => {
    if (next === sellScopeMode) return;
    const text =
      next === 'all'
        ? '봇이 관리하는 종목(오늘 감시목록에 있고 오늘 매수된 종목)은 계좌 수량 전부를 자동 매도합니다.\nMTS 등으로 직접 매수한 수량도 함께 팔립니다.'
        : '봇이 매수한 수량만 자동 매도합니다.\n같은 종목을 MTS 등으로 더 샀으면 봇 수량만 팔고 직접 매수분은 남기며, 전부 직접 매수한 종목은 매도 평가를 하지 않습니다.';
    if (!window.confirm(`자동 매도 대상: ${AUTO_SELL_SCOPE_KO[next]}\n\n${text}\n\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setModeBusy(true);
    try {
      const r = await window.api.ctlSet({ [AUTO_SELL_SCOPE_KEY]: next }, { quick: true });
      if (!r.ok) window.alert(`자동 매도 대상을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setModeBusy(false);
    }
  };
  const profile = mode?.profile ?? ((st?.risk_profile as RiskProfile) || 'neutral');
  const busy = !!control.busy;
  const btn = serviceButtons(st, busy || !connected);
  const summary = botSummary(st);
  const svc = st?.service;
  const nPending = pendingCount(st);
  const hostName = isLocal ? '이 PC' : '라즈베리파이';

  useEffect(() => {
    if (!connected) return;
    void window.api.ctlStatus();
  }, [connected]);

  useEffect(() => {
    if (!connected) return;
    let alive = true;
    void window.api.ctlHistory(20).then((r) => {
      if (!alive) return;
      if (r.ok && r.data) {
        setHistory(put('control:history', [...r.data.rows].reverse()));
        setHistErr('');
      } else setHistErr(r.error || '이력 조회 실패');
    });
    void window.api.ctlSchema(false).then((r) => {
      if (r.ok && r.data) put('control:overrides', r.data.keys.filter((k) => k.has_override));
      if (alive && r.ok && r.data) setOverrides(r.data.keys.filter((k) => k.has_override));
    });
    return () => {
      alive = false;
    };
  }, [connected, historyRev, st?.override_count, st?.pending_restart, st?.service?.started_at]);

  const run = async (verb: 'start' | 'stop' | 'restart') => {
    setMsg('');
    const r = await window.api.ctlService(verb, verb === 'stop' ? {} : { dryRun, profile });
    if (r.cancelled) return;
    setMsg(r.ok ? '' : `실패: ${r.error}`);
    if (r.ok) setMode(null);
    bumpHistory();
  };

  const unset = async (key: string) => {
    // [2026-12-01] quick: the override list here re-reads on bumpHistory; the condition JSON etc. follow in the background
    const r = await window.api.ctlUnset([key], { quick: true });
    setMsg(r.ok ? `${key} 기본값으로 되돌림 - 재시작 후 반영` : `실패: ${r.error}`);
    bumpHistory();
  };

  const reset = async () => {
    const r = await window.api.ctlReset({ quick: true });
    if (r.cancelled) return;
    setMsg(r.ok ? '모든 오버라이드를 지웠습니다 - 재시작 후 반영' : `실패: ${r.error}`);
    bumpHistory();
  };

  const pendingRows = useMemo(() => {
    const rows: { k: string; text: string; key?: string; pending?: boolean }[] = [];
    for (const o of overrides) {
      const h = pctHint(o.key, o.override);
      rows.push({
        k: o.key,
        key: o.key,
        pending: o.pending,
        text: `${o.key} = ${fmtValue(o.override)}${h ? ` (${h.slice(2)})` : ''}  (기본 ${fmtValue(o.base)})`,
      });
    }
    if (st?.pending?.env?.changed_since_start) rows.push({ k: 'env', pending: true, text: `실행 환경(r003.env) 변경 ${isoShow(st.pending.env.mtime)}` });
    if (st?.pending?.watchlist?.changed_since_start) rows.push({ k: 'wl', pending: true, text: `감시목록 변경 ${isoShow(st.pending.watchlist.mtime)}` });
    return rows;
  }, [overrides, st]);

  if (!connected && !st) {
    return (
      <div className="control cards">
        <HostPanel />
        <div className="empty">연결되어 있지 않습니다 - 위에서 실행 위치를 고르고 [연결]을 누르세요 (연결 정보는 설정/연결 탭).</div>
      </div>
    );
  }

  // mode cell: dry_run is null while the bot is stopped (no running snapshot) - never show that as 실주문
  const modeCell =
    st?.dry_run === true ? (
      <span>dry-run</span>
    ) : st?.dry_run === false ? (
      <span className="live-mode">실주문</span>
    ) : (
      <span className="muted" title={st?.running ? '실행 스냅샷이 없어 실행 모드를 확인할 수 없습니다 (재시작 후 정확)' : '정지 중 - 다음 실행 모드는 아래 dry-run 체크'}>
        {st?.running ? '확인 불가' : '-'}
      </span>
    );
  const noteRight = [
    st?.external_r003?.length ? `외부 r003 ${st.external_r003.length}개 감지` : '외부 r003 없음',
    isLocal ? '크래시 시 60초 후 재시작 (10분 3회까지)' : '서버 재부팅 후에는 여기서 [실행]',
  ].join(' · ');

  return (
    <div className="control cards">
      <HostPanel />

      <section className="card">
        <div className="card-head">
          <div>
            <Ico n="bot" />
            <span className="title">봇 상태</span>
            <span className="sub">r003 · {svc?.unit || 'autobot-r003.service'}</span>
          </div>
          <div className="card-actions">
            {busy && (
              <span className="busy small">
                <i className="spinner" />
                {BUSY_LABEL[control.busy!] || `${control.busy} 진행 중…`}
              </span>
            )}
            <button disabled={!btn.restart} onClick={() => void run('restart')}>
              재시작
            </button>
            <button className={st?.running ? 'danger-text' : ''} disabled={!btn.stop} onClick={() => void run('stop')}>
              정지
            </button>
            <button className="primary" disabled={!btn.start} title={btn.startReason || ''} onClick={() => void run('start')}>
              {hostName}에서 실행
            </button>
          </div>
        </div>
        <div className="stats">
          <div>
            <span className="k">상태</span>
            <span className={`v bot bot-${summary}`}>
              <i className="dot" />
              {BOT_LABEL[summary]}
            </span>
          </div>
          <div>
            <span className="k">모드</span>
            <span className="v">{modeCell}</span>
          </div>
          <div>
            <span className="k">시작</span>
            <span className="v" title={isoShow(svc?.started_at)}>
              {timeOnly(svc?.started_at)}
            </span>
          </div>
          <div>
            <span className="k">PID · 재시작</span>
            <span className="v">
              {svc?.main_pid ?? '-'} · {svc?.restarts ?? 0}회
            </span>
          </div>
        </div>
        <div className="card-row">
          <label>
            프로파일{' '}
            <select value={profile} disabled={busy} onChange={(e) => setMode({ dryRun, profile: e.target.value as RiskProfile })}>
              {RISK_PROFILES.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </label>
          <ProfileInfo current={profile}>
            {/* [2026-11-25] dry-run right beside the "!" whether the description is open or not (user 2026-11-25) */}
            <label className="check">
              <input type="checkbox" checked={dryRun} disabled={busy} onChange={(e) => setMode({ dryRun: e.target.checked, profile })} /> dry-run
            </label>
            {mode && (mode.dryRun !== st?.dry_run || mode.profile !== st?.risk_profile) && <span className="muted small">다음 실행/재시작부터 적용 (r003.env에 저장)</span>}
          </ProfileInfo>
        </div>
        <div className="card-row">
          {edgeModel !== undefined && <EdgeModelLine m={edgeModel} tradeMode={tradeMode} filterOn={!condDoc || condDoc.buy.some((c) => c.func === '_020_edge_ai_meta_filter')} />}
          {nPending > 0 && st?.running && (
            <span className="badge-warn" title="서비스 시작 이후 바뀐 파일이 있습니다">
              ⚠ 미적용 변경 {nPending}건 → 재시작 필요
            </span>
          )}
          <span className="push-right muted small" title={`상태 기준 시각 ${isoShow(st?.generated_at)} (KST)`}>
            {noteRight}
          </span>
        </div>
        {(msg || (control.lastAction && !busy) || control.error || st?.external_r003?.length || (st && !st.running && (st.override_count > 0 || st.last_exit))) && (
          <div className="card-body notes">
            {msg && <p className="err-text">{msg}</p>}
            {control.lastAction && !busy && <p className={control.lastAction.ok ? 'muted small' : 'err-text small'}>마지막 동작: {control.lastAction.message}</p>}
            {st && !st.running && st.last_exit && !busy && (
              <div className="callout">
                <b>마지막 실행 종료</b> ({isoShow(st.last_exit.at)}) - {lastExitText(st.last_exit)}
              </div>
            )}
            {control.error && <p className="err-text small">상태 조회 오류: {control.error}</p>}
            {!!st?.external_r003?.length && (
              <div className="callout danger">
                <b>외부 r003 감지</b> -{' '}
                {isLocal ? '감시 프로세스 밖에서 실행된 r003입니다 (콘솔 등). [정지]를 누르면 상태를 저장하고 끝내도록 요청합니다.' : '서버의 screen 세션에서 r003을 종료한 뒤 앱에서 실행하세요.'}
                <ul>
                  {st.external_r003.map((p) => (
                    <li key={p.pid} className="mono">
                      PID {p.pid} · {p.cmdline}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {st && !st.running && st.override_count > 0 && <p className="callout small">봇이 꺼져 있습니다. 저장된 오버라이드 {st.override_count}건은 다음 실행 때 적용됩니다.</p>}
            {svc?.sub_state === 'auto-restart' && <p className="warn-text small">크래시 후 재시작 대기 중</p>}
            {svc?.active_state === 'failed' && <p className="warn-text small">마지막 실행 실패 (result={svc.result})</p>}
          </div>
        )}
      </section>

      {/* [2026-11-25] 매매 방식 (user 2026-11-25, design mock): its own card - one tile per trading kind (icon, name, switch) with its
          exits inside (rule: engine chips + 추가 기준 fields; Edge AI: exit fields + 실행 대상 option cards), then 반등 알림 and 매도 설정 */}
      <section className="card tm">
        <div className="card-head">
          <div>
            <Ico n="mode" />
            <div className="ch-txt">
              <div>
                <span className="title">매매 방식</span>
                <span className="sub">각 방식에 청산 규칙이 한 쌍으로 묶입니다</span>
              </div>
              {/* [2026-12-04] (user 2026-12-04) the lock line moved from under the cards to under the title */}
              {methodLock(st ? !!st.running : null) && <p className="muted small mc-lock">매매 방식 설정: {methodLock(st ? !!st.running : null)}</p>}
            </div>
          </div>
          <div className="card-actions">
            {strategy && normalMode && (rulesPending || modePending || comboLabel(comboNow, kinds) === '모두 꺼짐') && (
              <span className="badge-warn">
                {rulesPending || modePending
                  ? `→ r003 재시작 후 적용 (실행 중: ${
                      strategy.running && strategy.running !== 'normal' ? `서버 설정 ${strategy.running}` : comboLabel(comboRunning, kinds)
                    })`
                  : '모두 꺼짐 - 신규 매수 없음 (보유 매도는 자동 매도 설정대로)'}
              </span>
            )}
            {!normalMode && (
              <>
                <span className="badge-warn">
                  서버 설정: {tradeMode === 'edge' ? 'Edge AI 실주문 (edge)' : strategy?.effective || '-'}
                  {modePending && ` → r003 재시작 후 적용 (실행 중: ${strategy?.running || '-'})`}
                </span>
                <button className="mini" disabled={busy || !connected || modeBusy || methodLocked} onClick={() => void toNormal()}>
                  규칙 매매 방식으로 전환
                </button>
              </>
            )}
          </div>
        </div>
        {/* [2026-12-02] (user 2026-12-02) three method cards: ON / OFF, then Normal · Extended or 가상 · 실전 - only while r003 is stopped */}
        <MethodCards units={units} botRunning={st ? !!st.running : null} disabled={busy || !connected || modeBusy} setUnit={setUnit} onStored={bumpHistory} />
        <div className="tm-hours">
          <b title="개별 = 아래 각 카드의 매매 시간에서 방식별로 · 일괄 = 여기서 규칙 · Edge AI · VWAP 매매에 한 번에">매매 시간</b>
          <span className="seg" title="개별: 각 카드에서 방식별로 정합니다 (이 줄의 일괄 버튼은 꺼짐) · 일괄: 이 줄에서 세 방식에 한 번에 정합니다 (카드의 매매 시간은 꺼짐). 화면 선택일 뿐 서버 설정은 바꾸지 않습니다">
            <button type="button" className={hoursMode === 'each' ? 'on' : ''} onClick={() => pickHoursMode('each')}>
              개별
            </button>
            <button type="button" className={hoursMode === 'bulk' ? 'on' : ''} onClick={() => pickHoursMode('bulk')}>
              일괄
            </button>
          </span>
          <span className={`seg${hoursMode === 'each' ? ' dis' : ''}`} title="세 방식 모두에 적용: 서버 RULE_ / EDGE_ / VWAP_NXT_TRADING + ENABLE_NXT_TRADING (프리 / 애프터 포함은 모니터링 시간 ENABLE_NXT_SESSION 도 필요)">
            <button type="button" className={nxt && hoursSame === false ? 'on' : ''} disabled={busy || !connected || modeBusy || !nxt || hoursMode === 'each'} onClick={() => void setHours(false)}>
              정규장만
            </button>
            <button type="button" className={hoursSame === true ? 'on' : ''} disabled={busy || !connected || modeBusy || !nxt || hoursMode === 'each'} onClick={() => void setHours(true)}>
              프리 / 애프터 + 정규장
            </button>
          </span>
          {nxt && hoursSame === null && (
            <span className="muted small" title="방식별 매매 시간 - 개별: 각 카드에서 바꿉니다 · 일괄: 왼쪽에서 하나를 고르면 세 방식에 같은 값이 들어갑니다">
              방식별 다름: {HOURS_METHODS.map((m) => `${METHOD_HOURS_KO[m]} ${hoursOf(m) ? '프리 / 애프터 + 정규장' : '정규장만'}`).join(' · ')}
            </span>
          )}
          {hoursPending && <span className="badge-warn">→ r003 재시작 후 적용 (방식별 매매 시간)</span>}
          {/* [2026-12-03] (user 2026-12-03) 당일 청산 next to 매매 시간 - the rule / Edge AI / VWAP holdings, one switch */}
          <b className="tm-hours-gap">당일 청산</b>
          <span className="seg" title={dayCloseSt ? `서버 DAY_CLOSE_ENABLED - 켬: ${closeTextFor(true)} · 끔: 다음 날에도 청산 기준으로 관리 (규칙 · Edge AI · VWAP 공통)` : '서버가 당일 청산 설정(DAY_CLOSE_ENABLED)을 모릅니다 - 서버 코드 갱신 필요'}>
            <button type="button" className={dayCloseSt && dayCloseOn ? 'on' : ''} disabled={busy || !connected || modeBusy || !dayCloseSt} onClick={() => void setDayClose(true)}>
              켬
            </button>
            <button type="button" className={dayCloseSt && !dayCloseOn ? 'on' : ''} disabled={busy || !connected || modeBusy || !dayCloseSt} onClick={() => void setDayClose(false)}>
              끔
            </button>
          </span>
          {dayClosePending && <span className="badge-warn">→ r003 재시작 후 적용</span>}
          <span className="muted small">
            {hoursSame === null ? '방식별 매매 시간' : hoursAll ? '08:00~19:59 매매' : '09:00~15:20 매매'} · {closeText} · 차트 · 현재가 등 조회 화면은 이 설정과 관계없이 계속 갱신됩니다
          </span>
        </div>
        <p className="muted small tm-units-note">
          각 방식은 ON / OFF 로 켜고, ON 이면 규칙 매매는 Normal · Extended, Edge AI / VWAP 매매는 가상 · 실전 중 하나를 고릅니다. 매매 방식은 r003 을 "정지"한 뒤에 바꿀 수 있고, 다음 시작부터 적용됩니다. 아래 카드는 방식별 청산 · 한도 설정입니다.
        </p>
        {(normalMode || (tradeMode === 'edge' && control.paperExit)) && (
          <div className="tm-grid">
            {normalMode && (
              <div className={`tm-card${rulesOn ? ' on' : ''}`}>
                <div className="tm-top">
                  <Ico n="rules" />
                  <div className="tm-name">
                    <b>{TRADE_KIND_KO.rules}</b>
                    <span>규칙 매수 조건으로 실제 매수 주문</span>
                  </div>
                  <span className="tm-apply">↻ 재시작 후 적용</span>
                  <Switch
                    checked={rulesOn}
                    disabled={busy || !connected || modeBusy || methodLocked || !ruleBuy}
                    title={ruleBuy ? '규칙 매수 조건(r005)으로 실제 매수 주문 (서버 RULE_BUY_ENABLED)' : '서버 코드 갱신 후 끌 수 있습니다'}
                    onChange={(v) => void setKind('rules', v)}
                  />
                </div>
                {ruleVariant && (
                  <div className="tm-sec">
                    <div className="tm-lab">
                      실행 대상 <i>매수 조건값 둘 중 하나 · r003 재시작 후 적용</i>
                    </div>
                    {/* [2026-12-04] (user 2026-12-04) Normal / Extended as boxes like 실제 매매 / 가상 매매 */}
                    <div className="opt-grid">
                      {RULE_VARIANTS.map((v) => {
                        const dis = busy || !connected || modeBusy || methodLocked;
                        return (
                          <label key={v} className={`opt-card${variantNow === v ? ' on' : ''}${dis ? ' dis' : ''}`} title={RULE_VARIANT_NOTE[v]}>
                            <input type="checkbox" checked={variantNow === v} disabled={dis || variantNow === v} onChange={() => void setVariant(v)} />
                            <span className="opt-txt">
                              <b>{RULE_VARIANT_KO[v]}</b>
                              <span>{RULE_VARIANT_SHORT[v]}</span>
                            </span>
                          </label>
                        );
                      })}
                    </div>
                    {variantPending && (
                      <div className="tm-notes">
                        <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {RULE_VARIANT_KO[ruleVariantOf(ruleVariant.running)]})</span>
                      </div>
                    )}
                    {variantNow === 'extended' && <div className="muted small rule-variant-note">{RULE_VARIANT_NOTE.extended}</div>}
                  </div>
                )}
                <div className="tm-sec">
                  <div className="tm-lab">
                    청산 방식 <i>기본 엔진 · 자동 매도 설정에 따름</i>
                  </div>
                  <div className="tm-inset" title={RULE_EXIT_DEFAULT_TITLE}>
                    <div className="tm-inset-t">
                      <i className={`sdot ${autoSellMode === 'all' ? 'ok' : 'warn'}`} />
                      {RULE_EXIT_CHIPS[autoSellMode].title}
                    </div>
                    <div className="chips">
                      {RULE_EXIT_CHIPS[autoSellMode].chips.map(([label, v]) => [label, label === '당일 청산' ? closeChipOf(hoursOf('rule'), dayCloseOn) : label === '강제 청산' && (hoursOf('rule') || !dayCloseOn) ? (dayCloseOn ? '15:15 (NXT 종목 제외)' : '안 함') : v] as [string, string?]).map(([label, val]) => (
                        <span key={label + (val || '')} className="chip">
                          {label}
                          {val && <b className={val.startsWith('-') ? 'dn' : val.startsWith('+') ? 'up' : ''}>{val}</b>}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
                {control.ruleExit && (
                  <div className="tm-sec">
                    <div className="tm-lab">
                      추가 기준 <i>빈칸 = 미적용 · 기본 청산보다 먼저 닿으면 전량 매도</i>
                    </div>
                    <RuleExitEdit st={control.ruleExit} disabled={busy || !connected || modeBusy} />
                  </div>
                )}
                {hoursRow('rule')}
                {/* [2026-11-27] like the rebound card's "세부 설정": opens the rule settings window (conditions, thresholds, on / off per condition) */}
                <div className="chips">
                  {condDoc?.buy?.length ? <span className="chip">매수 조건 {condDoc.buy.length}개</span> : null}
                  {condDoc?.sell?.length ? <span className="chip">매도 조건 {condDoc.sell.length}개</span> : null}
                  <button type="button" className="chip link" title="규칙 매매 세부 설정 창 열기 (매수 / 매도 조건 · 기준값 · 조건별 켜기 / 끄기)" onClick={() => window.dispatchEvent(new Event('rule-settings'))}>
                    세부 설정 →
                  </button>
                  <button type="button" className="chip link" title="규칙 매매의 감시 · 기록 종목, 종목별 지금 상태, 오늘 결과를 한 화면에서 봅니다" onClick={() => openMethod('rule')}>
                    대상 종목 · 현황 →
                  </button>
                  <button type="button" className="chip link" title="매매 결과 탭에서 규칙 매매의 실제 매매 내역만 봅니다" onClick={() => openResults('rule', 'live')}>
                    매매 결과 →
                  </button>
                </div>
              </div>
            )}
            {normalMode && (
              <div className={`tm-card${paperOn ? ' on' : ''}`}>
                <div className="tm-top">
                  <Ico n="edge" />
                  <div className="tm-name">
                    <b>
                      Edge AI 매매
                      {edgeModel && (
                        <span className="chip mono" title="배포된 Edge AI 모델">
                          {edgeModel.modelId}
                        </span>
                      )}
                    </b>
                    <span>{paper ? '모델 신호로 매수 / 청산' : '서버 코드 갱신 후 선택할 수 있습니다'}</span>
                  </div>
                  <span className="tm-apply">↻ 재시작 후 적용</span>
                  <Switch
                    checked={paperOn}
                    disabled={busy || !connected || modeBusy || methodLocked || !paper}
                    title="Edge AI 모델 신호로 매수 / 청산 (서버 EDGE_ONLY_MODE)"
                    onChange={(v) => void setKind('paper', v)}
                  />
                </div>
                {!paperOn && (liveHeld || liveRunning) && (
                  <div className="tm-sec">
                    <span className="badge-warn" title="Edge AI 매매는 꺼져 있지만 Edge 가 산 수량은 Edge 규칙으로 청산됩니다">
                      {liveRunning ? '실행 중인 r003 은 재시작 전까지 Edge AI 실제 매매 설정으로 동작합니다. ' : ''}
                      {liveSummary ? `실제 매매 현황: ${edgeLiveSummaryText(liveSummary, null)}` : '실제 매매 현황을 읽을 수 없습니다 (체결 장부 없음)'}
                    </span>
                  </div>
                )}
                {paperOn && (
                  <div className="tm-sec">
                    <div className="tm-lab">
                      실행 대상 <i>실제 매매 중에는 가상 매수 없이 신호 후보만 기록</i>
                    </div>
                    <div className="opt-grid">
                      <label
                        className={`opt-card${liveOn ? ' on' : ''}${busy || !connected || modeBusy || !edgeLive ? ' dis' : ''}`}
                        title={
                          edgeLive
                            ? 'Edge AI 신호로 실제 주문 (서버 EDGE_LIVE_ORDERS, 규칙 매매와 병행, 작은 한도). r003 재시작 후 적용'
                            : '실제 매매는 서버 코드 갱신 후 쓸 수 있습니다'
                        }
                      >
                        <input type="checkbox" checked={liveOn} disabled={busy || !connected || modeBusy || methodLocked || !edgeLive} onChange={(e) => void setEdgeLive(e.target.checked)} />
                        <span className="opt-txt">
                          <b>
                            실제 매매 <span className="tag live">LIVE</span>
                          </b>
                          <span className={edgeLive && modelNotPromoted ? 'warn-text' : undefined}>
                            {!edgeLive
                              ? '서버 코드 갱신 후 쓸 수 있습니다'
                              : modelNotPromoted
                                ? liveOn
                                  ? '모델 미승격 - 켜져 있어도 실제 주문은 나가지 않습니다'
                                  : '모델 미승격 - 승격된 모델에서만 켤 수 있습니다'
                                : liveOn
                                  ? 'Edge AI 신호로 실제 주문 (규칙 매매와 병행)'
                                  : '실제 계좌로 주문 · 작은 한도 · 자동 매도가 전체일 때만'}
                          </span>
                        </span>
                      </label>
                      <label
                        className={`opt-card${!liveOn && paperBuys ? ' on' : ''}${busy || !connected || modeBusy || !logOnly || liveOn ? ' dis' : ''}`}
                        title="실제 주문 없이 가상 매수 / 청산을 기록 (가상 매매 탭, 서버 EDGE_ONLY_LOG_ONLY 의 반대). r003 재시작 후 적용"
                      >
                        <input
                          type="checkbox"
                          checked={!liveOn && paperBuys}
                          disabled={busy || !connected || modeBusy || methodLocked || !logOnly || liveOn}
                          onChange={(e) => void setPaperBuys(e.target.checked)}
                        />
                        <span className="opt-txt">
                          <b>가상 매매</b>
                          <span>
                            {liveOn
                              ? '실제 매매 중에는 가상 매수 없이 신호 후보만 기록합니다'
                              : paperBuys
                                ? '실제 주문 없이 가상 매매 탭에 기록'
                                : '꺼짐 - 신호가 뜬 봉을 후보로만 기록'}
                          </span>
                        </span>
                      </label>
                    </div>
                    {(livePending || (!liveOn && paperBuysPending)) && (
                      <div className="tm-notes">
                        {livePending && (
                          <span className="badge-warn">
                            → r003 재시작 후 적용 (실행 중: {liveRunning ? '실제 매매 - 가상은 후보만 기록' : '실제 매매 꺼짐'})
                          </span>
                        )}
                        {!liveOn && paperBuysPending && <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {paperBuysRunning ? '가상 매매' : '후보만'})</span>}
                      </div>
                    )}
                  </div>
                )}
                {control.paperExit && (paperOn || liveHeld || liveRunning) && (
                  <div className="tm-sec">
                    <div className="tm-lab">청산 방식</div>
                    <PaperExitEdit st={control.paperExit} model={edgeModel || null} real={liveOn || liveRunning || liveHeld} disabled={busy || !connected || modeBusy} />
                  </div>
                )}
                {paperOn && (
                  <div className="tm-sec">
                    {(liveOn || liveRunning) && liveLimits && (
                      <>
                        <div className="tm-lab">
                          실제 주문 한도 <i>한도에 닿으면 그날 Edge 신규 매수 중단</i>
                        </div>
                        <EdgeLiveLimitsEdit
                          st={liveLimits}
                          disabled={busy || !connected || modeBusy}
                          status={
                            liveSummary && (
                              <span className={liveSummary.unpricedSells > 0 ? 'badge-warn' : 'muted small'} title="Edge AI 실제 매매의 오늘 현황 (서버 체결 장부 기준, 상태 조회 때마다 갱신)">
                                현황: {edgeLiveSummaryText(liveSummary, liveLimits.entries.running ?? liveLimits.entries.effective)}
                              </span>
                            )
                          }
                        />
                      </>
                    )}
                    {liveSummary && !((liveOn || liveRunning) && liveLimits) && (liveSummary.held.length > 0 || liveSummary.openBuys.length > 0) && (
                      <div className="tm-notes">
                        <span className={liveSummary.unpricedSells > 0 ? 'badge-warn' : 'muted small'} title="Edge AI 실제 매매의 오늘 현황 (서버 체결 장부 기준, 상태 조회 때마다 갱신)">
                          현황: {edgeLiveSummaryText(liveSummary, liveLimits ? liveLimits.entries.running ?? liveLimits.entries.effective : null)}
                        </span>
                      </div>
                    )}
                  </div>
                )}
                {hoursRow('edge')}
                <div className="chips">
                  <button
                    type="button"
                    className="chip link"
                    title="Edge AI 매매 세부 설정 창 열기 (신호 · 한도 · 청산 등 설정값)"
                    onClick={() => window.dispatchEvent(new CustomEvent('strategy-settings', { detail: 'edge' }))}
                  >
                    세부 설정 →
                  </button>
                  <button type="button" className="chip link" title="Edge AI 매매의 감시 · 기록 종목, 종목별 지금 상태, 오늘 결과를 한 화면에서 봅니다" onClick={() => openMethod('edge')}>
                    대상 종목 · 현황 →
                  </button>
                  <button type="button" className="chip link" title="가상 매매 탭의 Edge AI 장부 (주문 없는 가상 매수 / 매도)" onClick={() => openResults('edge', 'paper')}>
                    가상 결과 →
                  </button>
                  <button type="button" className="chip link" title="매매 결과 탭에서 Edge AI 매매의 실제 주문 내역만 봅니다" onClick={() => openResults('edge', 'live')}>
                    실제 결과 →
                  </button>
                </div>
              </div>
            )}
            {normalMode && vwapMode && (
              <div className={`tm-card${vwapOn ? ' on' : ''}`}>
                <div className="tm-top">
                  <Ico n="rules" />
                  <div className="tm-name">
                    <b>VWAP 매매</b>
                    <span>VWAP 위 + 60틱 골든크로스로 매수 / 청산</span>
                  </div>
                  <span className="tm-apply">↻ 재시작 후 적용</span>
                  <Switch
                    checked={vwapOn}
                    disabled={busy || !connected || modeBusy || methodLocked}
                    title="VWAP 매매 (서버 VWAP_TRADE_MODE off / paper, r029). 켜면 가상 매매로 시작하고, 실제 주문은 아래 '실제 매매'를 따로 켜야 나갑니다"
                    onChange={(v) => void setVwap(v)}
                  />
                </div>
                {vwapOn && (
                  <div className="tm-sec">
                    <div className="tm-lab">
                      실행 대상 <i>실제 매매 중에는 가상 매수 없음</i>
                    </div>
                    <div className="opt-grid">
                      <label
                        className={`opt-card danger${vwapLiveOn ? ' on' : ''}${busy || !connected || modeBusy || !vwapLive ? ' dis' : ''}`}
                        title={
                          vwapLive
                            ? '실제 계좌로 VWAP 매매 주문 (서버 VWAP_TRADE_LIVE_ORDERS). 작은 한도 안에서 규칙 매매와 병행, 켜려면 자동 매도가 전체여야 합니다. r003 재시작 후 적용'
                            : '서버 코드 갱신 후 사용할 수 있습니다'
                        }
                      >
                        <input type="checkbox" checked={vwapLiveOn} disabled={busy || !connected || modeBusy || methodLocked || !vwapLive} onChange={(e) => void setVwapLive(e.target.checked)} />
                        <span className="opt-txt">
                          <b>
                            실제 매매 <span className="tag danger">LIVE</span>
                          </b>
                          <span>{vwapLiveOn ? '켜짐 · 실제 계좌로 주문 중' : '실제 계좌로 주문 · 작은 한도 · 자동 매도가 전체일 때만'}</span>
                        </span>
                      </label>
                      <label className={`opt-card${!vwapLiveOn ? ' on' : ''} dis`} title="실제 주문 없이 가상 매수 / 청산을 기록 (가상 매매 탭의 VWAP 매매 장부)">
                        <input type="checkbox" checked={!vwapLiveOn} disabled readOnly />
                        <span className="opt-txt">
                          <b>가상 매매</b>
                          <span>{vwapLiveOn ? '실제 매매 중에는 가상 매수를 하지 않습니다' : '실제 주문 없이 가상 매매 탭에 기록'}</span>
                        </span>
                      </label>
                    </div>
                    {vwapLivePending && (
                      <div className="tm-notes">
                        <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {vwapLiveRunning ? '실제 매매' : '실제 매매 꺼짐'})</span>
                      </div>
                    )}
                  </div>
                )}
                {control.vwapExit && (
                  <div className="tm-sec">
                    <div className="tm-lab">
                      청산 방식 <i>먼저 닿는 것 · 남으면 {closeChipOf(hoursOf('vwap'), dayCloseOn) === '안 함' ? '다음 날에도 관리' : `당일 청산 ${closeChipOf(hoursOf('vwap'), dayCloseOn)}`}</i>
                    </div>
                    <RuleExitEdit st={control.vwapExit} vwap disabled={busy || !connected || modeBusy} />
                  </div>
                )}
                <div className="tm-sec">
                  <div className="tm-lab">
                    매수 조건 <i>네 단계 모두 충족 시</i>
                  </div>
                  <div className="tm-inset">
                    {VWAP_STEPS.map(([a, b], i) => (
                      <div key={a} className="vwap-step">
                        <span className="mono">{i + 1}</span>
                        <b>{a}</b>
                        <span>{b}</span>
                      </div>
                    ))}
                  </div>
                </div>
                {vwapOn && (vwapLiveOn || vwapLiveRunning) && vwapLimits && (
                  <div className="tm-sec">
                    {(vwapLiveOn || vwapLiveRunning) && vwapLimits && (
                      <>
                        <div className="tm-lab">
                          실제 주문 한도 <i>한도에 닿으면 그날 VWAP 신규 매수 중단</i>
                        </div>
                        <EdgeLiveLimitsEdit
                          st={vwapLimits}
                          vwap
                          disabled={busy || !connected || modeBusy}
                          status={
                            vwapSummary && (
                              <span className={vwapSummary.unpricedSells > 0 ? 'badge-warn' : 'muted small'} title="VWAP 매매 실제 매매의 오늘 현황 (서버 체결 장부 기준)">
                                현황: {edgeLiveSummaryText(vwapSummary, vwapLimits.entries.running ?? vwapLimits.entries.effective)}
                              </span>
                            )
                          }
                        />
                      </>
                    )}
                  </div>
                )}
                {hoursRow('vwap')}
                <div className="chips">
                  <button
                    type="button"
                    className="chip link"
                    title="VWAP 매매 세부 설정 창 열기 (신호 · 한도 · 청산 등 설정값)"
                    onClick={() => window.dispatchEvent(new CustomEvent('strategy-settings', { detail: 'vwap' }))}
                  >
                    세부 설정 →
                  </button>
                  <button type="button" className="chip link" title="VWAP 매매의 감시 · 기록 종목, 종목별 지금 상태, 오늘 결과를 한 화면에서 봅니다" onClick={() => openMethod('vwap')}>
                    대상 종목 · 현황 →
                  </button>
                  <button type="button" className="chip link" title="가상 매매 탭의 VWAP 장부 (주문 없는 가상 매수 / 매도)" onClick={() => openResults('vwap', 'paper')}>
                    가상 결과 →
                  </button>
                  <button type="button" className="chip link" title="매매 결과 탭에서 VWAP 매매의 실제 주문 내역만 봅니다" onClick={() => openResults('vwap', 'live')}>
                    실제 결과 →
                  </button>
                </div>
                {vwapPending && (
                  <div className="tm-notes">
                    <span className="badge-warn">→ r003 재시작 후 적용 (실행 중: {vwapMode.running === 'paper' ? '켜짐' : '꺼짐'})</span>
                  </div>
                )}
                {vwapSummary && !((vwapLiveOn || vwapLiveRunning) && vwapLimits) && (vwapSummary.held.length > 0 || vwapSummary.openBuys.length > 0) && (
                  <div className="tm-notes">
                    <span className={vwapSummary.unpricedSells > 0 ? 'badge-warn' : 'muted small'} title="VWAP 매매 실제 매매의 오늘 현황 (서버 체결 장부 기준)">
                      현황: {edgeLiveSummaryText(vwapSummary, vwapLimits ? vwapLimits.entries.running ?? vwapLimits.entries.effective : null)}
                    </span>
                  </div>
                )}
              </div>
            )}
            {tradeMode === 'edge' && control.paperExit && (
              <div className="tm-card on">
                <div className="tm-top">
                  <Ico n="edge" />
                  <div className="tm-name">
                    <b>Edge AI 실주문 (edge)</b>
                    <span>서버 설정으로 Edge AI 단독 실주문</span>
                  </div>
                </div>
                <div className="tm-sec">
                  <div className="tm-lab">청산 방식</div>
                  <PaperExitEdit st={control.paperExit} model={edgeModel || null} real disabled={busy || !connected || modeBusy} />
                </div>
              </div>
            )}
          </div>
        )}
        <div className={`tm-grid tm-grid-low${rb ? ' two' : ''}`}>
          {rb && (
            <div className={`tm-card${reboundOn ? ' on' : ''}`}>
              <div className="tm-top">
                <Ico n="bell" />
                <div className="tm-name">
                  <b>
                    {TRADE_KIND_KO.rebound} <span className="tag ok">즉시 적용</span>
                  </b>
                  <span>관심 종목 반등 감시</span>
                </div>
                <Switch
                  checked={!!reboundOn}
                  disabled={reboundOn === null}
                  title="관심 종목의 반등 조건 감시 + 팝업 / 카카오 알림 (이 PC 의 앱에서 동작, 바로 적용)"
                  onChange={(v) => void setKind('rebound', v)}
                />
              </div>
              <div className="chips">
                <span className="chip">팝업</span>
                <span className="chip">카카오</span>
                <button type="button" className="chip link" title="반등감시 창 열기 (조건 · 알림 · 히스토리)" onClick={() => window.dispatchEvent(new Event('rebound-settings'))}>
                  세부 설정 →
                </button>
              </div>
            </div>
          )}
          <div className="tm-card">
            <div className="tm-top">
              <Ico n="sell" />
              <div className="tm-name">
                <b>매도 설정</b>
                <span>자동 매도 범위와 대상 · r003 재시작 후 적용</span>
              </div>
            </div>
            <div className="sel-grid">
              {/* [2026-11-12] automatic sells: everything / only the net -2% stop / none (the user sells by hand) */}
              <label
                className="sel-field"
                title="r003 재시작 후 적용됩니다. '손절만'은 수수료+거래세 포함 순손익 -2%에서만 자동 매도하고, '끔'은 봇이 어떤 매도도 하지 않습니다. 두 경우 모두 당일 청산을 하지 않습니다."
              >
                <span>자동 매도</span>
                <select value={autoSellMode} disabled={busy || !autoSell || !connected || modeBusy} onChange={(e) => void setAutoSell(e.target.value as AutoSellMode)}>
                  {AUTO_SELL_MODES.map((m) => (
                    <option key={m} value={m}>
                      {AUTO_SELL_KO[m]}
                    </option>
                  ))}
                </select>
              </label>
              {/* [2026-11-13] which quantity the automatic sells may sell: the bot's own buys only / hand-bought (MTS) shares too */}
              {sellScope && (
                <label
                  className="sel-field"
                  title="r003 재시작 후 적용됩니다. '봇 매수분만'은 봇이 매수한 수량만 자동 매도하고 MTS 등으로 직접 매수한 수량은 남깁니다. '직접 매수분 포함'은 봇이 관리하는 종목의 계좌 수량 전부를 매도합니다. 어느 쪽이든 전일 이월·감시목록 밖 보유분은 매도하지 않습니다."
                >
                  <span>자동 매도 대상</span>
                  <select value={sellScopeMode} disabled={busy || !connected || modeBusy || autoSellMode === 'off'} onChange={(e) => void setSellScope(e.target.value as AutoSellScope)}>
                    {AUTO_SELL_SCOPES.map((m) => (
                      <option key={m} value={m}>
                        {AUTO_SELL_SCOPE_KO[m]}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
            {((autoSell && (autoSellPending || autoSellMode !== 'all')) || (!autoSell && strategy) || (sellScope && (sellScopePending || sellScopeMode === 'all'))) && (
              <div className="tm-notes">
                {autoSell ? (
                  (autoSellPending || autoSellMode !== 'all') && (
                    <span className="badge-warn">{autoSellPending ? `→ r003 재시작 후 적용 (실행 중: ${AUTO_SELL_KO[autoSellRunning]})` : '매도는 직접 해야 합니다 (당일 청산 없음)'}</span>
                  )
                ) : (
                  strategy && <span className="muted small">자동 매도 선택은 서버 코드 갱신 후 쓸 수 있습니다</span>
                )}
                {sellScope && (sellScopePending || sellScopeMode === 'all') && (
                  <span className={sellScopePending ? 'badge-warn' : 'muted small'}>
                    {sellScopePending ? `→ r003 재시작 후 적용 (실행 중: ${AUTO_SELL_SCOPE_KO[sellScopeRunning]})` : '직접 매수한 수량도 자동 매도됩니다'}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <Ico n="pending" />
            <span className="title">미적용 변경</span>
            <span className="count">{pendingRows.length}건</span>
          </div>
          <div className="card-actions">
            <button disabled={busy || !connected || !overrides.length} onClick={() => void reset()}>
              기본값으로 되돌리기
            </button>
          </div>
        </div>
        <div className="card-body">
          {(st?.override_errors?.length || 0) > 0 && (
            <div className="callout warn small">
              서버(r001)가 거부한 오버라이드 항목:
              <ul>
                {st!.override_errors.map((e) => (
                  <li key={e}>{e}</li>
                ))}
              </ul>
            </div>
          )}
          {pendingRows.length ? (
            <table className="grid compact">
              <tbody>
                {pendingRows.map((r) => (
                  <tr key={r.k} className="nohover">
                    <td>{r.pending ? <i className="pend-dot">미적용</i> : <i className="ovr-mark">{st?.running ? '◆ 적용 중' : '◆ 저장됨'}</i>}</td>
                    <td className="mono wrap">{r.text}</td>
                    <td>
                      {r.key && (
                        <button className="mini" disabled={busy || !connected} onClick={() => void unset(r.key!)}>
                          기본값으로
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="muted">재시작을 기다리는 변경이 없습니다.</p>
          )}
          <p className="muted small">설정값은 파이프라인 탭에서 노드를 눌러 바꾸거나, 설정/연결 탭의 "고급: 전체 설정값"에서 바꿉니다.</p>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <Ico n="hist" />
            <span className="title">최근 변경 이력</span>
            <span className="count">{history.length}건</span>
          </div>
        </div>
        {histErr && <p className="err-text small card-body">{histErr}</p>}
        <div className="table-wrap short">
          <table className="hist">
            <tbody>
              {history.map((h, i) => (
                <tr key={`${h.ts}-${i}`}>
                  <td className="t" title={isoShow(h.ts)}>
                    {timeOnly(h.ts)}
                  </td>
                  <td className="a">{ACTION_LABEL[h.action] || h.action}</td>
                  <td className="b muted">{h.by}</td>
                  <td className="c mono wrap">{historyText(h)}</td>
                </tr>
              ))}
              {!history.length && (
                <tr>
                  <td colSpan={4} className="muted center">
                    이력 없음
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

const pct1 = (v: number) => `${(v * 100).toFixed(1)}%`;

/** [2026-11-12] one line: which Edge AI model the bot uses now, what it was trained on and how it did out of sample */
function EdgeModelLine({ m, tradeMode, filterOn = true }: { m: EdgeModelInfo | null; tradeMode: TradeMode; filterOn?: boolean }) {
  if (!m) return <span className="muted small">Edge AI 모델: 배포된 모델 없음 (runtime/edge_ai/current_meta.json)</span>;
  const use =
    m.role === 'trade'
      ? tradeMode === 'edge' ? '매수 신호로 사용 중' : tradeMode === 'rules+paper' ? '가상 매매에 사용 중' : 'Edge AI 매매용 (지금은 사용 안 함)'
      : tradeMode === 'edge' ? '매수 신호로 사용 중'
      // [2026-11-27] filterOn = the server's buy list still has the Edge AI filter (_020); it was left out of the check on 2026-11-27
      : filterOn ? (tradeMode === 'rules+paper' ? '매수 필터(_020) + 가상 매매에 사용 중' : '매수 필터(_020)에 사용 중')
      : tradeMode === 'rules+paper' ? '가상 매매에 사용 중 (규칙 매매 필터 _020 은 제외됨)' : '사용 안 함 (규칙 매매 필터 _020 은 제외됨)';
  const detail = [
    `모델 ${m.modelId} (생성 ${m.created.replace('T', ' ')})`,
    `학습 대상: ${edgeLabelKo(m)}${m.horizon && m.target === 'y_tp' ? ` · 당일 장 마감까지 관찰` : ''}`,
    `데이터셋 ${m.dataset || '-'} · ${m.nDays ?? '?'}일 · 최종 학습 구간 ${m.trainRange || '-'}`,
    `매수 기준 ${edgeCutText(m.threshold, m.noTrade)} · 검증 AUC ${m.aucOos === null ? '-' : m.aucOos.toFixed(3)}`,
    m.noTrade ? '매수 기준 없음: 검증 구간에서 기대 순손익이 0보다 큰 기준이 없어 Edge AI 매매(가상/실제)는 매수하지 않습니다. 매일 재학습 때 다시 판단합니다.' : '',
    m.role === 'trade' ? 'Edge AI 매매 전용 모델입니다 (runtime/edge_ai/trade). 규칙 매매의 매수 필터(_020)는 예전 모델(runtime/edge_ai/current_meta.json)을 그대로 씁니다.' : '',
    m.kept && m.base ? `검증 구간 순손익: 통과 ${m.kept.n.toLocaleString()}건 ${m.kept.meanNet.toFixed(3)}% / 전체 ${m.base.n.toLocaleString()}건 ${m.base.meanNet.toFixed(3)}%` : '',
    m.runKept && m.runBase
      ? `손절 전 도달률(통과 / 전체): +2% ${pct1(m.runKept.tp2)} / ${pct1(m.runBase.tp2)} · +3% ${pct1(m.runKept.tp3)} / ${pct1(m.runBase.tp3)} · +5% ${pct1(m.runKept.tp5)} / ${pct1(m.runBase.tp5)} · 손절 ${pct1(m.runKept.stopped)} / ${pct1(m.runBase.stopped)}`
      : '',
    m.promoted ? '승격됨: 검증 구간에서 통과 진입의 순손익이 0보다 컸습니다.' : '승격 안 됨: 검증 구간에서 통과 진입의 순손익이 0보다 크지 않았습니다.',
    '봇은 이 파일이 바뀌면 1분 안에 새 모델을 읽습니다 (재시작 불필요).',
  ]
    .filter(Boolean)
    .join('\n');
  return (
    <span className="muted small edge-model" title={detail}>
      Edge AI 모델 <b className="mono">{m.modelId}</b> · {edgeLabelKo(m)} · 매수 기준 {edgeCutText(m.threshold, m.noTrade)}
      {m.runKept ? ` · +2% 도달 ${pct1(m.runKept.tp2)}` : ''} · <span className={m.promoted ? '' : 'warn-text'}>{m.promoted ? '승격됨' : '승격 안 됨'}</span> · {use}
    </span>
  );
}

const EXIT_KO: Record<PaperExitKind, string> = { tp: '익절', sl: '손절', horizon: '보유 시간' };
/** [2026-11-25] one labelled field of the exit editors: label on top, sign + input + unit below (design mock) */
function ExitField({ kind, label, sign, unit, bad, has, wide, children }: { kind: string; label: string; sign?: string; unit: string; bad: boolean; has: boolean; wide?: boolean; children: ReactNode }) {
  return (
    <label className={`xf xf-${kind}${has ? ' has' : ''}${bad ? ' bad' : ''}${wide ? ' wide' : ''}`}>
      <span className="xf-lab">
        <i />
        {label}
      </span>
      <span className="xf-row">
        {sign && <em>{sign}</em>}
        {children}
        <u>{unit}</u>
      </span>
    </label>
  );
}
const EXIT_SIGN: Record<PaperExitKind, string> = { tp: '+', sl: '−', horizon: '' };
const EXIT_UNIT: Record<PaperExitKind, string> = { tp: '%', sl: '%', horizon: '분' };
const EXIT_LAB: Record<PaperExitKind, string> = { tp: '익절', sl: '손절', horizon: '보유' };
/** "+2%" / "-1.77%" / "400분" */
const exitText = (k: PaperExitKind, v: number | null | undefined): string =>
  v === null || v === undefined ? '?' : k === 'tp' ? `+${v}%` : k === 'sl' ? `-${v}%` : `${v}분`;

/** [2026-11-25] the Edge AI exits (server r001 EDGE_ONLY_TP_PCT / EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN), one place for the paper
 *  runner (r022) and the edge strategy's real sells (r006 _e10~_e12). An empty box = 0 = paper: the model's label (the placeholder),
 *  edge: the server's EDGE_TP_PCT / EDGE_SL_PCT / EDGE_MAX_HOLD_MINUTES. Paper: new paper buys after the next r003 start (open paper
 *  positions keep theirs); edge: every evaluation after the restart, held positions too. real = the server runs the edge strategy
 *  [2026-11-25] user: the boxes looked filled but Backspace did nothing - they were empty and showed the model's value as the
 *  placeholder. Now a box holds real text: the stored value, or (stored 0, paper) the model's value it stands for; that text can be
 *  erased like any input. An empty box is not saved (a notice says so); typing 0 stores 0 = the model's / server's value */
/** [2026-12-04] 매매 시간 per method (user 2026-12-04) */
const HOURS_METHODS: NxtMethod[] = ['rule', 'edge', 'vwap'];
const HOURS_KO = (all: boolean) => (all ? '프리 / 애프터 + 정규장' : '정규장만');
const METHOD_HOURS_KO: Record<NxtMethod, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매' };
const METHOD_HOURS_ON: Record<NxtMethod, string> = {
  rule: '규칙 매매가 정규장과 NXT 시간(08:00~08:50, 15:30~20:00) 모두에서 신규 매수 · 매도합니다.',
  edge: 'Edge AI 매매가 NXT 시간에도 가상 매매 판정과 보유분 청산 관리를 합니다. 실제 신규 매수는 정규장에서만 합니다 (모델 미지원).',
  vwap: 'VWAP 매매가 NXT 장전(08:00~08:40) 매수와 NXT 시간 보유분 청산까지 합니다.',
};
/** [2026-12-04] the rule trade's two boxes */
const RULE_VARIANT_SHORT: Record<RuleVariant, string> = { normal: '지금까지의 조건값 (세부 설정 저장값 포함)', extended: '상승 초입 매수용 조건값 묶음 (백테스트 초기값)' };

/** [2026-12-03] how holdings end the day under the stored 매매 시간 + 당일 청산 (for the exit dialogs) */
function useCloseText(m: NxtMethod): string {
  const control = useStore((s) => s.control);
  // [2026-12-04] the method's own 매매 시간
  return closeTextOf(methodNxtOn(control.nxt, m), control.dayClose ? control.dayClose.effective !== 'false' : true);
}

function PaperExitEdit({ st, model, real, disabled }: { st: PaperExitState; model: EdgeModelInfo | null; real: boolean; disabled: boolean }) {
  const closeText = useCloseText('edge');
  const modelOf = (k: PaperExitKind) => (model ? model[k] : null);
  /** the number a box shows for the stored value: the value itself, or (stored 0, paper) the model's value in use; 0 = nothing to show */
  const shown = (k: PaperExitKind): number => {
    if (st[k].effective > 0) return st[k].effective;
    const m = real ? null : modelOf(k);
    return typeof m === 'number' && m > 0 ? m : 0;
  };
  const fromState = (): Record<PaperExitKind, string> => ({
    tp: shown('tp') > 0 ? String(shown('tp')) : '',
    sl: shown('sl') > 0 ? String(shown('sl')) : '',
    horizon: shown('horizon') > 0 ? String(shown('horizon')) : '',
  });
  const [text, setText] = useState(fromState);
  const [saving, setSaving] = useState(false);
  const stKey = PAPER_EXIT_KINDS.map((k) => `${st[k].effective}:${shown(k)}`).join(',');
  useEffect(() => setText(fromState()), [stKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const vals = { tp: paperExitInput('tp', text.tp), sl: paperExitInput('sl', text.sl), horizon: paperExitInput('horizon', text.horizon) };
  const bad = PAPER_EXIT_KINDS.filter((k) => vals[k] === null);
  /** an empty box is not a value: nothing is saved while one is empty */
  const empty = PAPER_EXIT_KINDS.filter((k) => text[k].trim() === '');
  /** a box still showing what the state gave it (the stored value, or the model's value standing for a stored 0) */
  const same = (k: PaperExitKind) => vals[k] === st[k].effective || vals[k] === shown(k);
  /** fresh state with an empty box (stored 0 and no value to show): nothing was erased, so no "변경됨" */
  const touched = PAPER_EXIT_KINDS.some((k) => text[k].trim() !== (shown(k) > 0 ? String(shown(k)) : ''));
  const changed = !bad.length && !empty.length && PAPER_EXIT_KINDS.some((k) => !same(k));
  const pending = PAPER_EXIT_KINDS.some((k) => st[k].running !== null && (st[k].pending || st[k].running !== st[k].effective));
  /** what a stored value means: the set value, or the model's */
  const meaning = (k: PaperExitKind, v: number) =>
    v > 0 ? exitText(k, v) : real ? '서버 기본값 (EDGE_TP_PCT 등)' : `모델 값 ${exitText(k, modelOf(k))}`;
  const save = async () => {
    if (!changed) return;
    // a box the user did not change keeps what is stored (a stored 0 stays 0, not the model's value shown for it)
    const v = Object.fromEntries(PAPER_EXIT_KINDS.map((k) => [k, same(k) ? st[k].effective : vals[k]])) as Record<PaperExitKind, number>;
    const lines = PAPER_EXIT_KINDS.map((k) => `${EXIT_KO[k]}: ${meaning(k, v[k])}`).join('\n');
    const custom = PAPER_EXIT_KINDS.some((k) => v[k] > 0);
    const note =
      custom ? '\n\n모델 확률은 모델 라벨 기준(익절/손절/시간)으로 학습된 값이라, 기준을 바꾸면 확률의 뜻과 어긋납니다.' : '';
    if (
      !window.confirm(
        real
          ? `Edge AI 청산 기준 (실제 주문)\n\n${lines}${note}\n\nEdge AI 실제 매도 기준이 바뀝니다. r003 재시작 후부터 이미 보유한 종목에도 적용됩니다.\n${edgeLiveExitNote(closeText)}\n(Edge AI 단독 방식 edge 는 자동 매도가 전체일 때만 적용) 바꿀까요?`
          : `Edge AI 청산 기준 (가상 매매)\n\n${lines}${note}\n\n실제 주문은 없습니다. r003 재시작 후 새 가상 매수부터 적용되고, 이미 있는 가상 보유는 매수 때 정한 기준 그대로입니다. 가상 매매와 Edge AI 실주문 방식이 같은 값을 씁니다. 바꿀까요?`,
      )
    )
      return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet(paperExitChanges(v), { quick: true });
      if (!r.ok) window.alert(`Edge AI 청산 기준을 바꾸지 못했습니다:${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setSaving(false);
    }
  };
  const box = (k: PaperExitKind) => (
    <ExitField kind={k} label={EXIT_LAB[k]} sign={EXIT_SIGN[k]} unit={EXIT_UNIT[k]} bad={vals[k] === null} has={text[k].trim() !== ''}>
      <input
        type="text"
        inputMode="decimal"
        value={text[k]}
        placeholder="입력"
        disabled={disabled || saving}
        aria-invalid={vals[k] === null}
        onChange={(e) => setText((t) => ({ ...t, [k]: e.target.value }))}
        onKeyDown={(e) => e.key === 'Enter' && void save()}
      />
    </ExitField>
  );
  return (
    <div
      className="xf-wrap"
      title={`Edge AI 청산 기준 - 가상 매매와 Edge AI 실주문 공통 (서버 EDGE_ONLY_TP_PCT / EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN). 가격 기준(수수료 제외). 빈칸은 저장되지 않습니다. 0 = 가상: 모델 값, 실주문: 서버 기본(+2.0% / -1.7% / 60분). 규칙 매매는 위의 규칙 매매 줄을 씁니다. 익절·손절 0~30%, 보유 시간 0~720분. r003 재시작 후 적용`}
    >
      <div className="xf-set">
        {box('tp')}
        {box('sl')}
        {box('horizon')}
        <button className="xf-apply" disabled={disabled || saving || !changed} onClick={() => void save()}>
          적용
        </button>
      </div>
      <div className="tm-notes">
      {changed && <span className="dirty-note">변경 사항이 있습니다 · 적용을 눌러 저장</span>}
      {empty.length > 0 && (
        <span className={touched ? 'badge-warn' : 'muted small'} title="빈칸은 저장할 수 없습니다. 모델 값(가상) / 서버 기본값(실주문)을 쓰려면 0 을 입력하세요">
          {touched
            ? `${empty.map((k) => EXIT_KO[k]).join(', ')} 빈칸은 저장되지 않습니다 · 값을 입력하세요 (0 = ${real ? '서버 기본값' : '모델 값'})`
            : `저장된 값 없음 - 지금은 ${real ? '서버 기본값' : '모델 값'}으로 동작 · 바꾸려면 값을 입력하세요`}
        </span>
      )}
      {bad.length > 0 && <span className="badge-warn">{bad.map((k) => EXIT_KO[k]).join(', ')} 값 확인</span>}
      {pending && (
        <span className="badge-warn">
          → r003 재시작 후 적용 (실행 중: {PAPER_EXIT_KINDS.map((k) => meaning(k, st[k].running ?? st[k].effective)).join(' / ')})
        </span>
      )}
      </div>
    </div>
  );
}

/** [2026-11-25] what closes rule-strategy positions without any extra bound (user: tell the built-in exits), by 자동 매도 */
const ruleExitDefaultText = (mode: AutoSellMode): string =>
  mode === 'all'
    ? '기본: 적응형 청산 엔진 - 분할 익절(일반 +2 / +3 / +4%, 급등 +3 / +4 / +5%) · 고점 되돌림 트레일링 · 올리기만 하는 손절 · 시간 손절 · 15:15 청산, 당일 청산 15:20'
    : mode === 'stop_only'
      ? '기본: 순손익 -2% 손절만 자동 (자동 매도 = 손절만) - 익절·당일 청산은 직접'
      : '기본: 자동 청산 없음 (자동 매도 = 끔) - 모든 매도를 직접';
/** [2026-11-25] the same built-in exits as chips (design mock): [label, coloured value] */
const RULE_EXIT_CHIPS: Record<AutoSellMode, { title: string; chips: [string, string?][] }> = {
  all: {
    title: '적응형 청산 엔진',
    chips: [['분할 익절 · 일반', '+2 / +3 / +4%'], ['급등', '+3 / +4 / +5%'], ['고점 되돌림 트레일링'], ['올리기만 하는 손절'], ['시간 손절'], ['강제 청산', '15:15'], ['당일 청산', '15:20']],
  },
  stop_only: { title: '손절만 자동 (자동 매도 = 손절만)', chips: [['순손익 손절', '-2%'], ['익절 · 당일 청산은 직접']] },
  off: { title: '자동 청산 없음 (자동 매도 = 끔)', chips: [['모든 매도를 직접']] },
};
const RULE_EXIT_DEFAULT_TITLE =
  '규칙 매매 보유분의 기본 청산 방식 (아래 매도 설정의 자동 매도에 따름).\n' +
  '전체 자동: 서버 EXIT_ENGINE_MODE=live(기본)이면 적응형 청산 엔진이 판정 - 급등 / 일반 레짐 구분, 분할 익절, 고점 되돌림 2단계 트레일링, ' +
  '올리기만 하는 손절, 시간 손절, 15:15 강제 청산. 엔진을 끈 서버는 기존 다단계 규칙(1차 분할 익절 +3% / 트레일링 / ATR·하드 손절 -3.5%). ' +
  '당일 청산 15:20 (NXT 운용 시 NXT 종목은 19:59).\n손절만: 수수료 + 거래세 포함 순손익 -2% 에서만 매도. 끔: 자동 매도 없음.\n' +
  '"추가 기준"에 값을 넣으면 이 기본 청산에 더해, 먼저 닿는 쪽에서 잔량 전부를 매도합니다.';

/** [2026-11-25] the rule strategy's own exit bounds (server r001 RULE_EXIT_TP_PCT / RULE_EXIT_SL_PCT / RULE_EXIT_HORIZON_MIN, r006
 *  _c03_common_exit_bounds): an empty box = 0 = that bound is not applied. The rule exits stay; a set bound reached first sells all */
/** [2026-11-27] `vwap`: the VWAP trade's exits (server VWAP_TRADE_TP_PCT / SL_PCT / HORIZON_MIN) - all three required (> 0) */
function RuleExitEdit({ st, disabled, vwap = false }: { st: PaperExitState; disabled: boolean; vwap?: boolean }) {
  const closeText = useCloseText(vwap ? 'vwap' : 'rule');
  const fromState = (): Record<PaperExitKind, string> => ({
    tp: st.tp.effective > 0 ? String(st.tp.effective) : '',
    sl: st.sl.effective > 0 ? String(st.sl.effective) : '',
    horizon: st.horizon.effective > 0 ? String(st.horizon.effective) : '',
  });
  const [text, setText] = useState(fromState);
  const [saving, setSaving] = useState(false);
  const stKey = PAPER_EXIT_KINDS.map((k) => st[k].effective).join(',');
  useEffect(() => setText(fromState()), [stKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const vals = { tp: paperExitInput('tp', text.tp), sl: paperExitInput('sl', text.sl), horizon: paperExitInput('horizon', text.horizon) };
  const bad = PAPER_EXIT_KINDS.filter((k) => vals[k] === null || (vwap && vals[k] === 0));
  const changed = !bad.length && PAPER_EXIT_KINDS.some((k) => vals[k] !== st[k].effective);
  const pending = PAPER_EXIT_KINDS.some((k) => st[k].running !== null && (st[k].pending || st[k].running !== st[k].effective));
  const meaning = (k: PaperExitKind, v: number) => (v > 0 ? exitText(k, v) : '미적용');
  const what = vwap ? 'VWAP 매매 청산 기준' : '규칙 매매 청산 기준';
  const save = async () => {
    if (!changed) return;
    const v = vals as Record<PaperExitKind, number>;
    const lines = PAPER_EXIT_KINDS.map((k) => `${EXIT_KO[k]}: ${meaning(k, v[k])}`).join('\n');
    const ask = vwap
      ? `${what}\n\n${lines}\n\n${vwapExitNote(closeText)}\n바꿀까요?`
      : `규칙 매매 청산 기준 (실제 주문)\n\n${lines}\n\n${COMMON_EXIT_NOTE}\n이미 보유한 규칙 매매 종목에도 적용됩니다. 바꿀까요?`;
    if (!window.confirm(ask)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet(vwap ? vwapExitChanges(v) : ruleExitChanges(v), { quick: true });
      if (!r.ok) window.alert(`${what}을 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setSaving(false);
    }
  };
  const box = (k: PaperExitKind) => (
    <ExitField kind={k} label={EXIT_LAB[k]} sign={EXIT_SIGN[k]} unit={EXIT_UNIT[k]} bad={vals[k] === null} has={text[k].trim() !== ''}>
      <input
        type="text"
        inputMode="decimal"
        value={text[k]}
        placeholder={vwap ? '필수' : '없음'}
        disabled={disabled || saving}
        aria-invalid={vals[k] === null || (vwap && vals[k] === 0)}
        onChange={(e) => setText((t) => ({ ...t, [k]: e.target.value }))}
        onKeyDown={(e) => e.key === 'Enter' && void save()}
      />
    </ExitField>
  );
  return (
    <div className="xf-wrap" title={`규칙 매매 청산 기준 (서버 RULE_EXIT_TP_PCT / RULE_EXIT_SL_PCT / RULE_EXIT_HORIZON_MIN). ${COMMON_EXIT_NOTE} 가격 기준(수수료 제외). 익절·손절 0~30%, 보유 시간 0~720분`}>
      <div className="xf-set">
        {box('tp')}
        {box('sl')}
        {box('horizon')}
        <button className="xf-apply" disabled={disabled || saving || !changed} onClick={() => void save()}>
          적용
        </button>
      </div>
      <div className="tm-notes">
      {changed && <span className="dirty-note">변경 사항이 있습니다 · 적용을 눌러 저장</span>}
      {bad.length > 0 && <span className="badge-warn">{bad.map((k) => EXIT_KO[k]).join(', ')} 값 확인</span>}
      {pending && (
        <span className="badge-warn">
          → r003 재시작 후 적용 (실행 중: {PAPER_EXIT_KINDS.map((k) => meaning(k, st[k].running ?? st[k].effective)).join(' / ')})
        </span>
      )}
      </div>
    </div>
  );
}

/** [2026-11-25] the limits of the Edge AI live orders (server r001 EDGE_LIVE_ORDER_KRW / EDGE_LIVE_MAX_POSITIONS /
 *  EDGE_LIVE_MAX_ENTRIES_PER_DAY / EDGE_LIVE_DAILY_LOSS_KRW; r016 checks the same ranges). Whole numbers, applied after the next
 *  r003 start. At a limit the server stops new edge buys for the day - what the edge strategy holds is still closed */
/** [2026-11-26] the KRW boxes (1회 금액, 하루 손실 한도) show thousands separators; edgeLiveLimitInput drops them again */
const LIMIT_MONEY: Record<EdgeLiveLimitKind, boolean> = { order: true, positions: false, entries: false, loss: true };
const limitText = (k: EdgeLiveLimitKind, raw: string): string => {
  if (!LIMIT_MONEY[k]) return raw;
  const digits = raw.replace(/[^\d]/g, '');
  return digits ? Number(digits.slice(0, 15)).toLocaleString('ko-KR') : '';
};

/** [2026-11-27] `vwap`: the same four limits of the VWAP trade's live orders (server VWAP_LIVE_*) */
function EdgeLiveLimitsEdit({ st, disabled, status, vwap = false }: { st: EdgeLiveLimits; disabled: boolean; status?: ReactNode; vwap?: boolean }) {
  const who = vwap ? 'VWAP 매매' : 'Edge AI';
  const fromState = (): Record<EdgeLiveLimitKind, string> => ({
    order: limitText('order', String(st.order.effective)),
    positions: String(st.positions.effective),
    entries: String(st.entries.effective),
    loss: limitText('loss', String(st.loss.effective)),
  });
  const [text, setText] = useState(fromState);
  const [saving, setSaving] = useState(false);
  const stKey = EDGE_LIVE_LIMIT_KINDS.map((k) => st[k].effective).join(',');
  useEffect(() => setText(fromState()), [stKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const vals = Object.fromEntries(EDGE_LIVE_LIMIT_KINDS.map((k) => [k, edgeLiveLimitInput(k, text[k])])) as Record<EdgeLiveLimitKind, number | null>;
  const bad = EDGE_LIVE_LIMIT_KINDS.filter((k) => vals[k] === null);
  const changed = !bad.length && EDGE_LIVE_LIMIT_KINDS.some((k) => vals[k] !== st[k].effective);
  const pending = EDGE_LIVE_LIMIT_KINDS.some((k) => st[k].running !== null && (st[k].pending || st[k].running !== st[k].effective));
  const show = (k: EdgeLiveLimitKind, v: number) => `${EDGE_LIVE_LIMIT_KO[k]} ${v.toLocaleString('ko-KR')}${EDGE_LIVE_LIMIT_UNIT[k]}`;
  const save = async () => {
    if (!changed) return;
    const v = vals as Record<EdgeLiveLimitKind, number>;
    const lines = EDGE_LIVE_LIMIT_KINDS.map((k) => show(k, v[k])).join('\n');
    if (!window.confirm(`${who} 실제 주문 한도\n\n${lines}\n\n한도에 닿으면 그날 ${vwap ? 'VWAP' : 'Edge'} 신규 매수를 멈춥니다(보유분 청산은 계속).\nr003 재시작 후부터 적용됩니다. 바꿀까요?`)) return;
    setSaving(true);
    try {
      const r = await window.api.ctlSet(vwap ? vwapLiveLimitChanges(v) : edgeLiveLimitChanges(v), { quick: true });
      if (!r.ok) window.alert(`${who} 실제 주문 한도를 바꾸지 못했습니다: ${r.error || JSON.stringify(r.data?.rejected || {})}`);
    } finally {
      setSaving(false);
    }
  };
  const box = (k: EdgeLiveLimitKind) => (
    <ExitField kind={`lim-${k}`} label={EDGE_LIVE_LIMIT_KO[k]} unit={EDGE_LIVE_LIMIT_UNIT[k]} bad={vals[k] === null} has={false} wide={k === 'order' || k === 'loss'}>
      <input
        type="text"
        inputMode="numeric"
        value={text[k]}
        disabled={disabled || saving}
        aria-invalid={vals[k] === null}
        title={`${EDGE_LIVE_LIMIT_RANGE[k][0].toLocaleString('ko-KR')} ~ ${EDGE_LIVE_LIMIT_RANGE[k][1].toLocaleString('ko-KR')}${EDGE_LIVE_LIMIT_UNIT[k]}`}
        onChange={(e) => setText((t) => ({ ...t, [k]: limitText(k, e.target.value) }))}
        onKeyDown={(e) => e.key === 'Enter' && void save()}
      />
    </ExitField>
  );
  return (
    <div className="xf-wrap" title="Edge AI 실제 주문 한도 (서버 EDGE_LIVE_*). 한도에 닿으면 그날 Edge 신규 매수 중단. r003 재시작 후 적용">
      <div className="lim">
        <div className="lim-fields">
          {box('order')}
          {box('positions')}
          {box('entries')}
          {box('loss')}
        </div>
        <div className="lim-foot">
          <span className="lim-status">{status}</span>
          <button className="xf-apply" disabled={disabled || saving || !changed} onClick={() => void save()}>
            적용
          </button>
        </div>
      </div>
      <div className="tm-notes">
      {changed && <span className="dirty-note">변경 사항이 있습니다 · 적용을 눌러 저장</span>}
      {bad.length > 0 && <span className="badge-warn">{bad.map((k) => EDGE_LIVE_LIMIT_KO[k]).join(', ')} 값 확인</span>}
      {pending && (
        <span className="badge-warn">
          → r003 재시작 후 적용 (실행 중: {EDGE_LIVE_LIMIT_KINDS.map((k) => show(k, st[k].running ?? st[k].effective)).join(' / ')})
        </span>
      )}
      </div>
    </div>
  );
}

/** [2026-11-25] the rebound watcher's on / off of AutoBotHtsH (its preload has these; AutoBotH has no rebound watcher -> null) */
type ReboundApi = { reboundStatus: () => Promise<{ enabled: boolean }>; reboundEnable: (on: boolean) => Promise<{ enabled: boolean }> };
function reboundApi(): ReboundApi | null {
  // AutoBotHtsH's preload exposes them on window.hts (Codex review)
  const a = (window as unknown as { hts?: Partial<ReboundApi> }).hts;
  return a && typeof a.reboundStatus === 'function' && typeof a.reboundEnable === 'function' ? (a as ReboundApi) : null;
}
