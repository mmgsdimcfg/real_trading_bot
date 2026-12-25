/*
 * Update log
 * - [2026-11-04] type=feat - App shell: status bar + tabs (pipeline / board / timeline / trades / settings)
 * - [2026-11-06] type=feat - 차트 tab (HTS-style chart) after 타임라인
 * - [2026-11-07] type=feat - ReplayBar under the tabs (past day / local folder): time replay of the loaded day for every tab
 * - [2026-11-05] type=feat - 제어 tab (r003 start/stop/restart, pending changes, history) left of the pipeline tab
 * - [2026-11-10] type=feat - 데이터 작업 tab (post-close collection / watchlist selection jobs) after 제어
 * - [2026-11-10] type=feat - Tabs moved to a vertical list on the left (.sidenav, a rule between rows); the replay bar and the tab
 *   content fill the area to its right (.app-main)
 * - [2026-11-10] type=feat - Sidebar in groups (운영 / 분석 / 시스템) with a line icon per tab; the current tab is a rounded
 *   highlight instead of rules between rows
 * - [2026-11-11] type=feat - ConfirmDialog mounted in the shell: app-styled confirmations asked by the main process
 * - [2026-11-11] type=feat - 보유 현황 tab (PositionsView) between 차트 and 매매 결과
 * - [2026-12-25] type=feat - (user 2026-12-25) 매매 방식: "VRM 매매" after VWAP 매매 -> the method board's VRM view (methodTab 'vrm');
 *   its badge = the timeline VRM tab's (useVrmBoard -> vrmBadge: 실제 / 가상 / 실제 · 매수 없음 / 꺼짐 / 확인 안 됨, tooltip = the card)
 */

import { MethodView } from './views/MethodView';
import { botRunningOf, strategyModeKo, strategyModes } from '../../shared/strategy';
import { vrmBadge } from '../../shared/vrm';
import { useVrmBoard } from './components/VrmBoardCard';
import { useEffect, useState } from 'react';
import { useStore, type MethodTab, type Tab } from './store';
import { StatusBar } from './components/StatusBar';
import { ConfirmDialog } from './components/ConfirmDialog';
import { ReplayBar } from './components/ReplayBar';
import { RuleSettingsModal, StrategySettingsModal } from './components/RuleSettings';
import type { StrategyKind } from '../../shared/paper';
import { PipelineView } from './views/PipelineView';
import { ControlView } from './views/ControlView';
import { JobsView } from './views/JobsView';
import { CollectorView } from './views/CollectorView';
import { BoardView } from './views/BoardView';
import { TimelineView } from './views/TimelineView';
import { ChartView } from './views/ChartView';
import { TradesView } from './views/TradesView';
import { PositionsView } from './views/PositionsView';
import { PaperView } from './views/PaperView';
import { SettingsView } from './views/SettingsView';

// 16 px line icons (stroke = currentColor, so they follow the item's text color and the theme)
const ICON: Record<Tab, JSX.Element> = {
  method: (
    <>
      <circle cx="4" cy="4" r="1.6" />
      <circle cx="4" cy="12" r="1.6" />
      <path d="M8 4h6M8 12h6M8 8h4" />
    </>
  ),
  control: (
    <>
      <path d="M2 4.5h7M12 4.5h2M2 11.5h2M7 11.5h7" />
      <circle cx="10.5" cy="4.5" r="1.5" />
      <circle cx="5.5" cy="11.5" r="1.5" />
    </>
  ),
  jobs: (
    <>
      <ellipse cx="8" cy="3.5" rx="5" ry="1.8" />
      <path d="M3 3.5v9c0 1 2.2 1.8 5 1.8s5-.8 5-1.8v-9M3 8c0 1 2.2 1.8 5 1.8S13 9 13 8" />
    </>
  ),
  // [2026-11-16] 수집기: an antenna receiving prints
  collector: (
    <>
      <path d="M8 9v5.5M5.5 14.5h5" />
      <circle cx="8" cy="7.5" r="1.3" />
      <path d="M5.2 4.8a4 4 0 0 0 0 5.4M10.8 4.8a4 4 0 0 1 0 5.4M3.2 2.8a6.8 6.8 0 0 0 0 9.4M12.8 2.8a6.8 6.8 0 0 1 0 9.4" />
    </>
  ),
  pipeline: (
    <>
      <circle cx="4" cy="3.5" r="1.5" />
      <circle cx="4" cy="12.5" r="1.5" />
      <circle cx="12" cy="6" r="1.5" />
      <path d="M4 5v6M12 7.5c0 2.5-3 3-6.6 4.3" />
    </>
  ),
  board: <path d="M2.5 3.5h2M2.5 8h2M2.5 12.5h2M7 3.5h6.5M7 8h6.5M7 12.5h6.5" />,
  timeline: <path d="M1.5 11.5l3.5-4 3 2.5 5.5-6M11 4h2.5v2.5" />,
  chartIndex: <path d="M1 14h14M1 9l4-5 4 3 6-5M2 12h2m2-2h2m2 1h2" />,
  chart: <path d="M4 2v12M4 5h-1.5v6H5.5V5H4M10.5 3v11M9 6h3v4.5H9z" />,
  positions: (
    <>
      <rect x="2" y="4.5" width="12" height="9" rx="1.5" />
      <path d="M5.5 4.5v-2h5v2M2 8.5h12" />
    </>
  ),
  trades: (
    <>
      <path d="M3.5 1.5h9v13l-1.5-1-1.5 1-1.5-1-1.5 1-1.5-1-1.5 1z" />
      <path d="M6 5.5h4M6 8.5h4" />
    </>
  ),
  paper: (
    <>
      <rect x="2.5" y="2" width="11" height="12" rx="1.5" strokeDasharray="2.2 1.6" />
      <path d="M5 10l2-2.5 1.5 1.5L11 6" />
    </>
  ),
  settings: (
    <>
      <circle cx="8" cy="8" r="2.2" />
      <path d="M8 1.5v2M8 12.5v2M1.5 8h2M12.5 8h2M3.4 3.4l1.4 1.4M11.2 11.2l1.4 1.4M3.4 12.6l1.4-1.4M11.2 4.8l1.4-1.4" />
    </>
  ),
};

// Sidebar groups: 운영 (run the bot and its data jobs) / 분석 (look at the day) / 시스템
// [2026-11-27] 매매 방식: one entry per trading method -> the method board (MethodView) on that method, with its mode. The two
// rule-only views say so in their names (규칙 종목 보드 / 규칙 파이프라인) [user 2026-11-27, Codex review]
const NAV: { group: string; tabs: [Tab, string, MethodTab?][] }[] = [
  { group: '운영', tabs: [['control', '제어'], ['jobs', '데이터 작업'], ['collector', '수집기']] },
  { group: '매매 방식', tabs: [['method', '전체 현황', 'all'], ['method', '규칙 매매', 'rule'], ['method', 'Edge AI 매매', 'edge'], ['method', 'VWAP 매매', 'vwap'], ['method', 'VRM 매매', 'vrm']] },
  { group: '분석', tabs: [['board', '규칙 종목 보드'], ['pipeline', '규칙 파이프라인'], ['timeline', '타임라인'], ['chart', '차트'], ['chartIndex', '차트+지수'], ['positions', '보유 현황'], ['trades', '매매 결과'], ['paper', '가상 매매']] },
  { group: '시스템', tabs: [['settings', '설정·연결']] },
];

export function App() {
  const tab = useStore((s) => s.tab);
  const setTab = useStore((s) => s.setTab);
  const methodTab = useStore((s) => s.methodTab);
  const openMethod = useStore((s) => s.openMethod);
  const control = useStore((s) => s.control);
  const modes = strategyModes(control);
  // [2026-12-25] the VRM entry's badge: the same reading as the timeline's VRM tab and the control tab's VRM card
  const [vrmText, vrmTone, vrmTitle] = vrmBadge(useVrmBoard(control.vrm, botRunningOf(control)));
  // [2026-11-27] rule-trade settings window (control tab > 규칙 매매 > 세부 설정)
  const [ruleSettings, setRuleSettings] = useState(false);
  const [strategySettings, setStrategySettings] = useState<StrategyKind | null>(null);
  useEffect(() => {
    const open = () => setRuleSettings(true);
    // [2026-11-27] Edge AI / VWAP trade settings (their cards' "세부 설정"): detail = 'edge' | 'vwap'
    const openStrategy = (e: Event) => setStrategySettings((e as CustomEvent).detail === 'vwap' ? 'vwap' : 'edge');
    window.addEventListener('rule-settings', open);
    window.addEventListener('strategy-settings', openStrategy);
    return () => {
      window.removeEventListener('rule-settings', open);
      window.removeEventListener('strategy-settings', openStrategy);
    };
  }, []);
  return (
    <div className="app">
      <ConfirmDialog />
      {ruleSettings && <RuleSettingsModal onClose={() => setRuleSettings(false)} />}
      {strategySettings && <StrategySettingsModal kind={strategySettings} onClose={() => setStrategySettings(null)} />}
      <StatusBar />
      <div className="app-body">
        {/* sidebar: group captions, then one row per tab (icon + label); the current tab sits on a rounded highlight */}
        <nav className="sidenav" aria-label="탭">
          {NAV.map(({ group, tabs }) => (
            <div key={group} className="nav-group">
              <div className="nav-caption">{group}</div>
              {/* [2026-12-04] (user 2026-12-04) the tabs of a group sit in one rounded box (the common .seg look) */}
              <div className="nav-box">
              {tabs.map(([k, label, m]) => {
                const on = tab === k && (!m || methodTab === m);
                return (
                  <button key={m ? `${k}-${m}` : k} className={on ? 'tab active' : 'tab'} onClick={() => (m ? openMethod(m) : setTab(k))} aria-current={on ? 'page' : undefined}>
                    <svg className="nav-icon" viewBox="0 0 16 16" aria-hidden="true">
                      {ICON[k]}
                    </svg>
                    {label}
                    {m === 'vrm' ? (
                      <i className={`tl-mode nav-mode ${vrmTone}`} title={vrmTitle}>{vrmText}</i>
                    ) : (
                      m && m !== 'all' && <i className={`tl-mode nav-mode ${modes[m].live ? 'live' : modes[m].paper ? 'paper' : 'off'}`}>{strategyModeKo(modes[m]).replace(' 매매', '')}</i>
                    )}
                  </button>
                );
              })}
              </div>
            </div>
          ))}
        </nav>
        <div className="app-main">
          {tab !== 'control' && tab !== 'settings' && tab !== 'jobs' && tab !== 'collector' && tab !== 'positions' && tab !== 'timeline' && <ReplayBar />}
          <main className="view">
            {tab === 'control' && <ControlView />}
            {tab === 'jobs' && <JobsView />}
            {tab === 'collector' && <CollectorView />}
            {tab === 'method' && <MethodView />}
            {tab === 'pipeline' && <PipelineView />}
            {tab === 'board' && <BoardView />}
            {tab === 'timeline' && <TimelineView />}
            {tab === 'chart' && <ChartView />}
            {tab === 'chartIndex' && <ChartView withIndices />}
            {tab === 'positions' && <PositionsView />}
            {tab === 'trades' && <TradesView />}
            {tab === 'paper' && <PaperView />}
            {tab === 'settings' && <SettingsView />}
          </main>
        </div>
      </div>
    </div>
  );
}
