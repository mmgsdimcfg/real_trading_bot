// One-shot driver for AutoBotHtsH (Windows): launches the BUILT app (out/) in demo mode with a throwaway profile, runs a list of
// steps (click / select / eval / screenshot ...), prints page errors, then kills the whole Electron process tree.
//
//   node .claude/skills/run-autobothtsh/driver.mjs '<steps JSON>' <outDir>
//   node .claude/skills/run-autobothtsh/driver.mjs @steps.json <outDir>
//
// playwright-core is NOT a project dependency: it is loaded from $PW_DIR (default %TEMP%/autobothtsh-pw), see SKILL.md.
import { createRequire } from 'node:module';
import { execSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const APP = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const PW_DIR = process.env.PW_DIR || path.join(os.tmpdir(), 'autobothtsh-pw');
const { _electron: electron } = createRequire(path.join(PW_DIR, 'x.js'))('playwright-core');

const arg = process.argv[2] || '[]';
const steps = JSON.parse(arg.startsWith('@') ? fs.readFileSync(arg.slice(1), 'utf8') : arg);
const outDir = path.resolve(process.argv[3] || path.join(os.tmpdir(), 'autobothtsh-shots'));
fs.mkdirSync(outDir, { recursive: true });

const app = await electron.launch({
  executablePath: path.join(APP, 'node_modules/electron/dist/electron.exe'),
  // a throwaway profile: the user's saved layout / settings (%APPDATA%) stay untouched
  args: [`--user-data-dir=${path.join(outDir, 'userdata')}`, APP],
  cwd: APP,
  env: { ...process.env, HTSH_DEMO: process.env.HTSH_DEMO ?? '1' },
  timeout: 60000,
});
const errors = [];
const page = await app.firstWindow();
page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
page.on('console', (m) => m.type() === 'error' && errors.push(`console: ${m.text()}`));
await page.waitForLoadState('domcontentloaded');
await page.setViewportSize({ width: 1600, height: 1000 }).catch(() => {});
await page.waitForTimeout(3000);

let n = 0;
for (const s of steps) {
  try {
    // {"open":"지수"}: the "+ 지수" window button of the top bar; {"maximize":"지수"}: that MDI window's □ button
    if (s.open) await page.locator(`button:text-is("+ ${s.open}")`).first().click({ timeout: 5000 });
    if (s.maximize) await page.locator(`.mdi-win:has(.mdi-title:has-text("${s.maximize}")) .mdi-btns button`).nth(1).click({ timeout: 5000 });
    if (s.click) await page.getByText(s.click, { exact: s.exact ?? false }).nth(s.nth ?? 0).click({ timeout: 5000 });
    if (s.css) await page.locator(s.css).nth(s.nth ?? 0).click({ timeout: 5000 });
    if (s.selectHas) await page.locator('select', { has: page.locator('option', { hasText: s.selectHas.has }) }).first().selectOption({ label: s.selectHas.label });
    if (s.wait) await page.waitForTimeout(s.wait);
    if (s.eval) console.log('eval:', JSON.stringify(await page.evaluate(s.eval)));
    // {"profile":ms}: CPU profile of the window for ms, prints the functions with the most self time
    if (s.profile) {
      const cdp = await page.context().newCDPSession(page);
      await cdp.send('Profiler.enable');
      await cdp.send('Profiler.start');
      await page.waitForTimeout(s.profile);
      const { profile } = await cdp.send('Profiler.stop');
      const dt = new Map();
      const ids = profile.samples;
      const deltas = profile.timeDeltas;
      const byId = new Map(profile.nodes.map((nd) => [nd.id, nd]));
      for (let i = 0; i < ids.length; i++) {
        const cf = byId.get(ids[i]).callFrame;
        const k = `${cf.functionName || '(anon)'} ${cf.url.split('/').pop()}:${cf.lineNumber + 1}`;
        dt.set(k, (dt.get(k) || 0) + (deltas[i] || 0) / 1000);
      }
      const top = [...dt.entries()].filter(([k]) => !/^\((idle|program|garbage collector)\)/.test(k)).sort((a, b) => b[1] - a[1]).slice(0, s.top || 25);
      const busy = [...dt.entries()].filter(([k]) => !/^\(idle\)/.test(k)).reduce((a, [, v]) => a + v, 0);
      console.log(`profile ${s.profile} ms: busy ${Math.round(busy)} ms`);
      for (const [k, v] of top) console.log(`  ${v.toFixed(1).padStart(8)} ms  ${k}`);
    }
    if (s.shot) {
      const f = path.join(outDir, `${String(++n).padStart(2, '0')}_${s.shot}.png`);
      await page.screenshot({ path: f });
      console.log('shot', f);
    }
  } catch (e) {
    console.log('step failed', JSON.stringify(s), String(e).split('\n')[0]);
  }
}
console.log('errors:', JSON.stringify(errors.slice(0, 20)));
// app.close() hangs (the app's quit path waits on its sessions) and a plain kill leaves the Chromium children running: kill the tree
const pid = app.process().pid;
try {
  if (process.platform === 'win32') execSync(`taskkill /PID ${pid} /T /F`, { stdio: 'ignore' });
  else app.process().kill('SIGKILL');
} catch {
  /* already gone */
}
process.exit(0);
