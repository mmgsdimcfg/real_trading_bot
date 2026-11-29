/*
 * Update log
 * - [2026-11-20] type=feat - "show this symbol elsewhere" for a double click on a paper-trading row (user 2026-11-20). Same file in
 *   AutoBotH and AutoBotHtsH: AutoBotHtsH sets a handler (its chart / current price / stock info / news windows show the code);
 *   without one (AutoBotH) the 차트 tab opens with the code
 * - [2026-11-29] type=feat - syncCode / staysHere (user 2026-11-29: a symbol clicked in any symbol list is shown by the other windows in
 *   the background, the window clicked in stays in front). AutoBotHtsH sets a follow handler: its symbol windows follow the code
 *   and the bot pages do not jump to the timeline. AutoBotH (tabs, no other windows) has none: the click selects and jumps as before
 */

import { useStore } from './store';

let handler: ((code: string) => void) | null = null;

export function setShowCodeHandler(h: ((code: string) => void) | null): void {
  handler = h;
}

let follow: ((code: string) => void) | null = null;

/** AutoBotHtsH: its symbol windows show the code, nothing opens and nothing comes to the front */
export function setFollowCodeHandler(h: ((code: string) => void) | null): void {
  follow = h;
}

/** true when other windows follow a clicked symbol in the background (AutoBotHtsH): a list click must not leave its window */
export const staysHere = (): boolean => follow !== null;

/** a symbol clicked in a list: the bot's selection when the day's log has it (timeline / chart pages follow), and the other
 *  windows in the background. Nothing is opened, the window clicked in keeps the focus */
export function syncCode(code: string): void {
  if (!/^[0-9A-Z]{6}$/.test(code)) return;
  const st = useStore.getState();
  if (st.snapshot?.symbols.some((s) => s.code === code)) {
    if (st.selected !== code) st.select(code);
  }
  follow?.(code);
}

export function showCode(code: string): void {
  if (!/^[0-9A-Z]{6}$/.test(code)) return;
  if (handler) handler(code);
  else useStore.getState().openChart(code);
}
