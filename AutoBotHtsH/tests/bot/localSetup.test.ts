import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  bootstrapLocalEnv,
  buildGitAuthArgs,
  fileSha256,
  hasRuntimeData,
  redactToken,
  updateLocalEnv,
  validateBranch,
  validateRepoUrl,
  type CmdRunner,
} from '../../src/bot/main/localSetup';
import { localManualNotices, localSetupPrereqs, type LocalEnvStatus } from '../../src/bot/shared/control';

const temps: string[] = [];
function makeTemp(): string {
  const dir = mkdtempSync(join(tmpdir(), 'autobothtsh-localsetup-'));
  temps.push(dir);
  return dir;
}

afterEach(() => {
  while (temps.length) {
    const dir = temps.pop()!;
    rmSync(dir, { recursive: true, force: true });
  }
});

describe('localSetup helpers', () => {
  it('redacts raw PAT and base64 basic auth header', () => {
    const tok = 'github_pat_secret_12345';
    const b64 = Buffer.from(`x-access-token:${tok}`, 'utf8').toString('base64');
    const out = redactToken(`fatal: header AUTHORIZATION: basic ${b64} using ${tok}`, tok);
    expect(out).not.toContain(tok);
    expect(out).not.toContain(b64);
    expect(out).toContain('[REDACTED]');
  });

  it('builds transient auth args only for HTTPS URLs', () => {
    expect(buildGitAuthArgs('https://github.com/a/b.git', 'tok')).toHaveLength(2);
    expect(buildGitAuthArgs('git@github.com:a/b.git', 'tok')).toEqual([]);
    expect(buildGitAuthArgs('https://github.com/a/b.git', '')).toEqual([]);
  });

  it('rejects leading-dash injection and invalid URLs/branches', () => {
    expect(() => validateRepoUrl('--upload-pack=evil')).toThrow();
    expect(() => validateRepoUrl('file:///etc/passwd')).toThrow();
    expect(validateRepoUrl(' https://github.com/a/b.git ')).toBe('https://github.com/a/b.git');
    expect(() => validateBranch('--force')).toThrow();
    expect(() => validateBranch('main..other')).toThrow();
    expect(validateBranch('main')).toBe('main');
  });
});

describe('updateLocalEnv & bootstrapLocalEnv', () => {
  it('refuses update while r003 is running', async () => {
    const root = makeTemp();
    mkdirSync(join(root, 'real_trading_bot', '.git'), { recursive: true });
    const runner: CmdRunner = async (_file, args) => {
      if (args.includes('--version')) return { ok: true, stdout: 'git version 2.45', stderr: '', code: 0 };
      if (args.includes('--porcelain')) return { ok: true, stdout: '', stderr: '', code: 0 };
      return { ok: true, stdout: 'abc123', stderr: '', code: 0 };
    };
    const res = await updateLocalEnv({ root }, async () => true, runner);
    expect(res.ok).toBe(false);
    expect(res.error).toContain('실행 중');
  });

  it('refuses update when worktree has uncommitted changes', async () => {
    const root = makeTemp();
    mkdirSync(join(root, 'real_trading_bot', '.git'), { recursive: true });
    const runner: CmdRunner = async (_file, args) => {
      if (args.includes('--porcelain')) return { ok: true, stdout: ' M file.py\n', stderr: '', code: 0 };
      return { ok: true, stdout: 'main', stderr: '', code: 0 };
    };
    const res = await updateLocalEnv({ root }, async () => false, runner);
    expect(res.ok).toBe(false);
    expect(res.error).toContain('미커밋');
  });

  it('updates cleanly, runs pip only when requirements hash changes, and never sends PAT to KIS repo', async () => {
    const root = makeTemp();
    const botDir = join(root, 'real_trading_bot', 'AutoBot');
    mkdirSync(join(root, 'real_trading_bot', '.git'), { recursive: true });
    mkdirSync(botDir, { recursive: true });
    mkdirSync(join(root, 'open-trading-api', '.git'), { recursive: true });
    mkdirSync(join(root, 'venv', 'Scripts'), { recursive: true });
    writeFileSync(join(root, 'venv', 'Scripts', 'python.exe'), '');
    const reqFile = join(botDir, 'requirements.txt');
    writeFileSync(reqFile, 'pandas>=2.2,<3\n');

    const calls: Array<{ file: string; args: string[] }> = [];
    const tok = 'pat_private_only';
    const runner: CmdRunner = async (file, args) => {
      calls.push({ file, args });
      if (args.includes('--porcelain')) return { ok: true, stdout: '', stderr: '', code: 0 };
      if (args.includes('get-url')) return { ok: true, stdout: 'https://github.com/mmgsdimcfg/real_trading_bot.git', stderr: '', code: 0 };
      return { ok: true, stdout: 'deadbeef', stderr: '', code: 0 };
    };

    const first = await updateLocalEnv({ root, githubToken: tok, updateKis: true }, async () => false, runner);
    expect(first.ok).toBe(true);
    expect(first.pipRan).toBe(true);
    expect(readFileSync(join(root, 'venv', '.autobot-req.sha256'), 'utf8')).toBe(fileSha256(reqFile));

    const kisCalls = calls.filter((c) => c.args.some((a) => a.includes('open-trading-api')));
    expect(kisCalls.length).toBeGreaterThan(0);
    for (const c of kisCalls) {
      expect(c.args.join(' ')).not.toContain('extraheader');
    }

    const second = await updateLocalEnv({ root, githubToken: tok }, async () => false, runner);
    expect(second.ok).toBe(true);
    expect(second.pipRan).toBe(false);
  });

  it('bootstraps fresh root with standby role without overwriting existing role', async () => {
    const root = makeTemp();
    const runner: CmdRunner = async (file, args) => {
      if (file === 'py' && args.includes('-c')) return { ok: true, stdout: '3.12\n', stderr: '', code: 0 };
      if (args[0] === 'clone' || args.includes('clone')) {
        const target = args[args.length - 1];
        mkdirSync(join(target, '.git'), { recursive: true });
        if (target.endsWith('real_trading_bot')) {
          mkdirSync(join(target, 'AutoBot'), { recursive: true });
          writeFileSync(join(target, 'AutoBot', 'requirements.txt'), 'numpy>=1.26\n');
        }
        return { ok: true, stdout: '', stderr: '', code: 0 };
      }
      if (args.includes('venv')) {
        const venvDir = args[args.length - 1];
        mkdirSync(join(venvDir, 'Scripts'), { recursive: true });
        writeFileSync(join(venvDir, 'Scripts', 'python.exe'), '');
        return { ok: true, stdout: '', stderr: '', code: 0 };
      }
      return { ok: true, stdout: '', stderr: '', code: 0 };
    };

    const res = await bootstrapLocalEnv({ root }, async () => false, runner);
    expect(res.ok).toBe(true);
    expect(res.pipRan).toBe(true);
    expect(existsSync(join(root, 'runtime', 'data'))).toBe(true);
    expect(existsSync(join(root, 'runtime', 'log'))).toBe(true);
    const rolePath = join(root, 'runtime', 'config', 'host_role.json');
    expect(JSON.parse(readFileSync(rolePath, 'utf8')).role).toBe('standby');

    writeFileSync(rolePath, JSON.stringify({ role: 'primary' }));
    const res2 = await bootstrapLocalEnv({ root }, async () => false, runner);
    expect(res2.ok).toBe(true);
    expect(JSON.parse(readFileSync(rolePath, 'utf8')).role).toBe('primary');
  });

  it('detects runtime historical data folders accurately', () => {
    const rt = join(makeTemp(), 'runtime');
    expect(hasRuntimeData(rt)).toBe(false);
    mkdirSync(join(rt, 'data', 'live_runtime'), { recursive: true });
    expect(hasRuntimeData(rt)).toBe(false);
    mkdirSync(join(rt, 'data', '20261215'), { recursive: true });
    expect(hasRuntimeData(rt)).toBe(true);
  });

  it('builds missing prerequisite and security manual-file notices', () => {
    const base: LocalEnvStatus = {
      root: 'D:\\Trading',
      rootExists: true,
      gitAvailable: false,
      pythonSpec: '',
      repo: { exists: false, isGit: false, branch: '', commit: '', dirty: false, remote: '' },
      kisRepo: { exists: false, commit: '' },
      venv: { exists: false, python: '', reqSynced: false },
      runtime: { exists: true, role: 'standby', hasData: false },
      kisConfig: { exists: false, path: 'C:\\Users\\test\\KIS\\config\\kis_devlp.yaml' },
      r003Running: false,
    };
    const prereqs = localSetupPrereqs(base);
    expect(prereqs.map((p) => p.id)).toEqual(['git', 'python']);
    expect(prereqs[0].installCmd).toContain('Git.Git');
    expect(prereqs[1].installCmd).toContain('Python.Python.3.12');

    const notices = localManualNotices(base);
    expect(notices.map((n) => n.id)).toEqual(['kis_config', 'runtime_data', 'standby_role']);
    expect(notices[0].severity).toBe('warn');
    expect(notices[0].path).toContain('kis_devlp.yaml');

    const clean: LocalEnvStatus = {
      ...base,
      gitAvailable: true,
      pythonSpec: '3.12 (py -3.12)',
      runtime: { exists: true, role: 'primary', hasData: true },
      kisConfig: { exists: true, path: 'C:\\Users\\test\\KIS\\config\\kis_devlp.yaml' },
    };
    expect(localSetupPrereqs(clean)).toEqual([]);
    expect(localManualNotices(clean)).toEqual([]);
  });
});
