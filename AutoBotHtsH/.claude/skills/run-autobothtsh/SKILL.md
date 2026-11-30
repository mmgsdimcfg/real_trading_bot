---
name: run-autobothtsh
description: Build, run and drive the AutoBotHtsH Electron app (HtsH screen - charts, index window, watch lists) in demo mode and take screenshots. Use when asked to run / start / launch AutoBotHtsH, check a UI change in the real app, screenshot a window (지수 / 차트 / 관심 ...), or click through it.
---

Launch the **built** app in demo mode (made-up market data, no KIS login) and drive it with
`.claude/skills/run-autobothtsh/driver.mjs`, a one-shot Playwright `_electron` script. It runs a list of steps
(click, select, eval, screenshot) and kills the app at the end. Windows host; all paths are relative to
`AutoBotHtsH/`.

## Prerequisites

The project's own `node_modules` (Electron is there). `playwright-core` is **not** a project dependency. Install it
once into a folder outside the repo, so `package.json` stays unchanged:

```bash
PW="$(node -p "require('os').tmpdir()")/autobothtsh-pw"
mkdir -p "$PW" && npm install --prefix "$PW" playwright-core@1 --no-audit --no-fund
```

The driver looks for it in `$PW_DIR` (default `%TEMP%/autobothtsh-pw`).

## Build

The driver runs `out/` (electron-vite output), not the sources. Rebuild after every source change:

```bash
npx electron-vite build
```

## Run (agent path)

```bash
node .claude/skills/run-autobothtsh/driver.mjs '[{"open":"지수"},{"wait":2500},{"maximize":"지수"},{"wait":2500},{"shot":"index"},{"click":"히트맵","exact":true},{"wait":800},{"shot":"heat"}]' "$(node -p "require('os').tmpdir()")/autobothtsh-shots"
```

Output: `shot <path>` per screenshot (`NN_<name>.png` in the out dir), `step failed ...` for a step that timed out
(5 s), and finally `errors: [...]` with page errors and console errors. **Read the PNGs.**

Steps run in order. One step can hold several keys:

| key | does |
|---|---|
| `{"open":"지수"}` | clicks the top-bar window button `+ 지수` (also `차트`, `현재가`, `관심(목록)`, `순위` ...) |
| `{"maximize":"지수"}` | clicks the □ button of the MDI window whose title contains the text |
| `{"click":"text","exact":true,"nth":0}` | `getByText` click |
| `{"css":"selector","nth":0}` | Playwright selector click, e.g. `.idx-card:has-text(\"코스피200 선물\")`, `.idx-tb button:text-is(\"일\")`, `.ind-pop label:has-text(\"베이시스\")` |
| `{"selectHas":{"has":"분할 없음","label":"분할: KOSDAQ"}}` | picks an option in the `<select>` that has an option containing `has` |
| `{"wait":ms}` / `{"shot":"name"}` / `{"eval":"js expression"}` | wait, screenshot, `page.evaluate` (result printed as JSON) |

| `{"profile":8000,"top":30}` | CPU profile of the window for 8 s (CDP); prints busy ms and the functions with the most self time (the renderer bundle keeps function names) |

Long step lists can go in a file: `driver.mjs @steps.json <outDir>`. Use a Windows path for the file (`/tmp` of Git Bash
is not the `/tmp` Node sees).

**Load / speed checks:** `HTSH_DEMO_TPS=20` makes the demo feed send 20 trades a second per symbol, like a busy stock (the
default 1/s hides per-trade redraw costs). Zoom the chart out first, since costs grow with the visible bars: the wheel
`eval` below shows all of them. Then use `profile`, or count long tasks / frames:

```bash
# steps file: 분봉, 일목 + ADX on, zoom out, then 8 s profile (2026-11-30: busy 4.7 s -> 3.4 s after the name-tag cache)
[{"css":".mdi-win:has(.mdi-title:has-text(\"차트\")) button:text-is(\"분\")"},{"wait":3000},
 {"css":".mdi-win:has(.mdi-title:has-text(\"차트\")) button:has-text(\"지표\")"},{"wait":400},
 {"css":".ind-pop label:has-text(\"일목\")"},{"css":".ind-pop label:has-text(\"ADX\")"},
 {"css":".mdi-win:has(.mdi-title:has-text(\"차트\")) .price-chart"},{"wait":2000},
 {"eval":"(async()=>{const el=document.querySelector('.mdi-win .price-chart svg');const r=el.getBoundingClientRect();for(let i=0;i<40;i++){el.dispatchEvent(new WheelEvent('wheel',{deltaY:300,bubbles:true,cancelable:true,clientX:r.left+r.width/2,clientY:r.top+200}));await new Promise(x=>setTimeout(x,30))}return 1})()"},
 {"wait":3000},{"profile":8000,"top":30}]
```

```bash
HTSH_DEMO_TPS=20 node .claude/skills/run-autobothtsh/driver.mjs @"<windows path>/perf.json" "$(node -p "require('os').tmpdir()")/autobothtsh-perf"
```

Example (checked in this session): the futures card, the 지표 menu, the 베이시스 pane, then the KOSPI daily chart with
거래대금:

```bash
node .claude/skills/run-autobothtsh/driver.mjs '[{"open":"지수"},{"wait":2500},{"maximize":"지수"},{"wait":1500},{"css":".idx-card:has-text(\"코스피200 선물\")"},{"wait":1500},{"css":".idx-tb button:has-text(\"지표\")"},{"wait":500},{"css":".ind-pop label:has-text(\"베이시스\")"},{"css":".idx-chart"},{"wait":4000},{"shot":"kf_min_basis"},{"css":".idx-card:has-text(\"KOSPI\")","nth":0},{"css":".idx-tb button:text-is(\"일\")"},{"wait":1500},{"css":".idx-tb button:has-text(\"지표\")"},{"wait":500},{"css":".ind-pop label:has-text(\"거래대금\")"},{"css":".idx-chart"},{"wait":3500},{"shot":"kospi_amount"}]' "$(node -p "require('os').tmpdir()")/autobothtsh-shots"
```

## Run (human path)

`npm run start` (electron-vite build + preview) opens the window with the real profile and the KIS login. For
screen checks, use the driver.

## Test

```bash
npx tsc --noEmit -p tsconfig.json
npx vitest run
```

## Gotchas

- **Throwaway profile:** the driver passes `--user-data-dir=<outDir>/userdata`, which keeps the user's real layout and
  settings (`%APPDATA%`) untouched. The demo windows start from the default layout (차트 / 현재가 / 관심(목록)).
- **Demo is not offline for the bot views:** the top bar still shows the real local bot status ("이 PC · 연결됨 · 봇
  실행 중"). Don't click bot control (봇 ▾ menu) in a driver run. `button:has-text("봇")` matched a button that opened the
  **제어** window, with the running bot's 재시작 / 정지 buttons (2026-11-30). Never use a loose selector near the bot views.
  Check bot views (매매 방식 현황 ...) with unit tests, or ask the user to look.
- **The test profile persists between runs** (`<outDir>/userdata`): windows opened in an earlier run come back. Delete the
  folder for a clean layout.
- **`app.close()` hangs** (the quit path waits on its sessions). A plain `process.kill()` left 25 Chromium child
  processes running. The driver kills the tree with `taskkill /T /F` and exits.
- **Piping the driver into `tail`** hid all output until exit, and looked like a hang. Redirect to a file instead
  (`> log.txt 2>&1`).
- **Text clicks hit hidden windows:** `getByText('거래대금')` matched the 관심(목록) column header behind the maximized
  index window, and timed out. Scope with CSS, e.g. `.ind-pop label:has-text("거래대금")`.
- **A new window opens small:** the index window's toolbar wraps onto three lines, and the 업종 panel or split chart
  are out of view. Use `{"maximize":"지수"}` first.
- **Demo data is synthetic:** demo index levels, sector names and VI rows are made up. Check layout and behaviour
  only. Real KIS response shapes need a KIS-logged-in run (not covered here).

## Troubleshooting

- `Cannot find module 'playwright-core'`: install it into `$PW_DIR` (see Prerequisites), or point `PW_DIR` at the folder you used.
- Screenshots show old UI: `out/` is stale. Run `npx electron-vite build` again.
