// Update log
// - [2026-11-20] type=feat (AutoBotHtsH: one AutoBotH view (src/bot/renderer/src/views) inside a workspace window, under .bot-root so
//   the AutoBotH stylesheet (styles.scoped.css) and colour tokens apply only there. The views keep their own state (bot store); the
//   window that gets the focus becomes the bot store's current tab. The replay bar is shown where AutoBotH showed it (not on 제어 /
//   데이터 작업 / 수집기 / 보유 현황 / 가상 매매 / 설정). BotStatusStrip: the AutoBotH status line under the toolbar; BotConfirm: its
//   app-styled confirmation dialog)
// - [2026-11-20] type=feat (A symbol picked in a bot window (timeline, board, positions, trades, paper, bot chart, timeline 자동 보기)
//   is shown in every open HTS symbol window too - chart, current price, stock info, news (followCode; nothing is opened). One way
//   only: a symbol picked in an HTS window does not change the bot's selection - user 2026-11-20)
// - [2026-11-20] type=feat (showCode handler: a double click on a paper-trading row shows the symbol in every symbol window - a chart
//   opens when none is open; collector symbols (not in the day's list) too)

import { useEffect, type ReactNode } from 'react';
import { BOT_TABS, isBotWin, useStore, type BotTab, type Win } from '../store';
import { setTabHandlers, useStore as useBot } from '../../../bot/renderer/src/store';
import { setFollowCodeHandler, setShowCodeHandler } from '../../../bot/renderer/src/showCode';
import { StatusBar } from '../../../bot/renderer/src/components/StatusBar';
import { ConfirmDialog } from '../../../bot/renderer/src/components/ConfirmDialog';
import { ReplayBar } from '../../../bot/renderer/src/components/ReplayBar';
import { PipelineView } from '../../../bot/renderer/src/views/PipelineView';
import { ControlView } from '../../../bot/renderer/src/views/ControlView';
import { JobsView } from '../../../bot/renderer/src/views/JobsView';
import { CollectorView } from '../../../bot/renderer/src/views/CollectorView';
import { BoardView } from '../../../bot/renderer/src/views/BoardView';
import { TimelineView } from '../../../bot/renderer/src/views/TimelineView';
import { ChartView } from '../../../bot/renderer/src/views/ChartView';
import { TradesView } from '../../../bot/renderer/src/views/TradesView';
import { PositionsView } from '../../../bot/renderer/src/views/PositionsView';
import { PaperView } from '../../../bot/renderer/src/views/PaperView';
import { MethodView } from '../../../bot/renderer/src/views/MethodView';
import { SettingsView } from '../../../bot/renderer/src/views/SettingsView';
import { RuleSettingsPanel, StrategySettingsPanel } from '../../../bot/renderer/src/components/RuleSettings';

const VIEW: Record<BotTab, () => ReactNode> = {
  control: ControlView,
  jobs: JobsView,
  collector: CollectorView,
  method: MethodView,
  pipeline: PipelineView,
  board: BoardView,
  timeline: TimelineView,
  chart: ChartView,
  positions: PositionsView,
  trades: TradesView,
  paper: PaperView,
  settings: SettingsView,
};
const NO_REPLAY: BotTab[] = ['control', 'settings', 'jobs', 'collector', 'positions', 'paper', 'timeline']; // timeline: in its own top row (2026-12-08)

export const botTabOf = (w: Win): BotTab | null => {
  if (!isBotWin(w.type)) return null;
  const t = w.type.slice(4) as BotTab;
  return (BOT_TABS as readonly string[]).includes(t) ? t : null;
};

/** bot store <-> workspace: a tab request opens / focuses its window; a tab is "shown" while its window is open and not minimized */
export function linkBotTabs(): void {
  setTabHandlers({
    open: (t) => void useStore.getState().openBot(t),
    shown: (t) => useStore.getState().wins.some((w) => botTabOf(w) === t && !w.min),
  });
  setShowCodeHandler((code) => useStore.getState().setCodeAll(code));
  // [2026-11-29] a symbol clicked in a bot list: the HTS symbol windows follow in the background (nothing opens, no focus change)
  setFollowCodeHandler((code) => useStore.getState().followCode(code));
  useBot.subscribe((s, prev) => {
    if (s.selected && s.selected !== prev.selected && /^[0-9A-Z]{6}$/.test(s.selected)) useStore.getState().followCode(s.selected);
  });
}

export function BotWindow({ win }: { win: Win }) {
  const tab = botTabOf(win);
  const active = useStore((s) => s.active === win.id);
  useEffect(() => {
    if (tab && (active || !useBot.getState().tab) && useBot.getState().tab !== tab) useBot.setState({ tab });
  }, [active, tab]);
  if (!tab) return <div className="empty">알 수 없는 봇 창입니다.</div>;
  const View = VIEW[tab];
  return (
    <div className="bot-root bot-win">
      <div className="app-main">
        {!NO_REPLAY.includes(tab) && <ReplayBar />}
        <main className="view">
          <View />
        </main>
      </div>
    </div>
  );
}

/** [2026-11-27] MDI window 'rules': the rule-trade settings (control > 규칙 매매 > 세부 설정, window event 'rule-settings') */
export function RuleSettingsWindow() {
  return (
    <div className="bot-root bot-win">
      <div className="app-main">
        <main className="view rule-set-view">
          <RuleSettingsPanel />
        </main>
      </div>
    </div>
  );
}

/** [2026-11-27] MDI windows 'edgecfg' / 'vwapcfg': the Edge AI / VWAP trade settings (their cards' 세부 설정, event 'strategy-settings') */
function StrategyWindow({ kind }: { kind: 'edge' | 'vwap' }) {
  return (
    <div className="bot-root bot-win">
      <div className="app-main">
        <main className="view rule-set-view">
          <StrategySettingsPanel kind={kind} />
        </main>
      </div>
    </div>
  );
}
export const EdgeSettingsWindow = () => <StrategyWindow kind="edge" />;
export const VwapSettingsWindow = () => <StrategyWindow kind="vwap" />;

/** [2026-11-24] AutoBotH status, left half (connection · bot · day · 절전 방지) - right end of the title bar */
export function BotStatusTitle() {
  return (
    <div className="bot-root bot-tb">
      <StatusBar embedded part="left" />
    </div>
  );
}

/** AutoBotH status details (message · 수신 · 경고 · 시장 · 감시 · 조건) - right side of the strip under the toolbar */
export function BotStatusDetails() {
  return (
    <div className="bot-root bot-strip-r">
      <StatusBar embedded part="right" />
    </div>
  );
}

export function BotConfirm() {
  return (
    <div className="bot-root bot-confirm">
      <ConfirmDialog />
    </div>
  );
}
