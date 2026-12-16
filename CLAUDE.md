# Repository layout

- `AutoBot/` - auto-trading code (r003 live trading, scanners/collectors/backtests, control CLI r016). Runs on **both** hosts:
  the Raspberry Pi (Ubuntu, systemd) and the Windows notebook (AutoBotH local mode, r020 supervisor). Its own rules:
  `AutoBot/CLAUDE.md`, `AutoBot/AGENTS.md`.
- `AutoBotH/` - Windows Electron app AutoBotH (display + control through `AutoBot/live_trading/r016_control.py`, over SSH exec for the
  Pi or as a local child process on the notebook).
- `AutoBotHtsH/` - Windows Electron app AutoBotHtsH (2026-11-20): the HtsH screen (MDI windows, KIS inquiry only) with the AutoBotH
  views as windows. `src/bot/` is a copy of `AutoBotH/src` (same relative layout); a change to AutoBotH that should reach both apps
  is copied there too (and `npm run scope-css` after an AutoBotH `styles.css` change). The local-mode scheduler is shared with
  AutoBotH through `%APPDATA%/autoboth-shared/scheduler.json` (`sharedSched.ts`, same file in both apps).
- `runtime/` and `open-trading-api/` live OUTSIDE the repo, next to the repo folder (`<repo>/../runtime`) on each host.

Rules
1. One KIS account, two hosts: r003 may trade on only one host at a time. The host role file (`runtime/config/host_role.json`,
   `r016 role`) marks the other one standby; r003 refuses to start on a standby host. Never add a start path that skips this
   (AutoBotH `peer.ts` guardStart, r003 `_host_role_refusal`).
2. The app never re-implements trading decisions and never sends an order by itself. Its only KIS order code is the AutoBotHtsH order
   window (2026-11-26, user): manual orders the user enters, each confirmed in a native dialog of the main process, through the
   six trading TRs of `AutoBotHtsH/src/shared/order.ts` (`KisClient.trade`, `main/kisOrder.ts`) - nothing else may call them (no
   automatic / scheduled / signal-driven orders, not reachable by guests; the market-data allowlist of `shared/kis.ts` still
   rejects every account TR). AutoBotH has no order code. Every change of bot state goes through `r016_control.py`
   (both hosts) - the app writes no bot files itself, except the one-time KIS config import into the notebook's own `%USERPROFILE%\KIS\config`.
3. AutoBot code must stay runnable on Linux and Windows: file locks / process checks / detached starts go through
   `live_trading/r019_platform.py` (no direct `fcntl`, `/proc`, `systemctl` outside the systemd backend of r016).
4. A change to an r016/r017/r021 JSON contract must update the apps (`AutoBotH/`, and `AutoBotHtsH/src/bot/`) and the contract docs
   (`AutoBot/autoboth_*.md`, latest: `AutoBot/autoboth_local_mode_20261110.md`) in the same change set.
5. Prefix commit messages with `autobot:` or `autoboth:` (or both); `autobothtsh:` for AutoBotHtsH.
6. Never read `AutoBot/live_trading/r033_rule_paper.py` whole (962 lines, ~40 KB). Search it (Grep) for the symbol or text you
   need, then read only those lines (Read with offset/limit).
