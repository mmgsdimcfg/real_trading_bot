/** Local multi-PC AutoBot environment inspection, bootstrap, and safe GitHub sync. */

import { execFile } from 'child_process';
import { createHash } from 'crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'fs';
import { homedir } from 'os';
import { join } from 'path';
import type { LocalEnvStatus, LocalSyncOptions, LocalSyncResult, LocalSyncStep } from '../shared/control';

export const DEFAULT_REPO_URL = 'https://github.com/mmgsdimcfg/real_trading_bot.git';
export const DEFAULT_KIS_REPO_URL = 'https://github.com/koreainvestment/open-trading-api.git';
export const DEFAULT_BRANCH = 'main';

export interface CmdOut {
  ok: boolean;
  stdout: string;
  stderr: string;
  code: number | null;
}

export type CmdRunner = (
  file: string,
  args: string[],
  opts?: { cwd?: string; timeoutMs?: number },
) => Promise<CmdOut>;

let inFlight = false;

export const defaultCmdRunner: CmdRunner = (file, args, opts) =>
  new Promise((resolve) => {
    execFile(
      file,
      args,
      {
        cwd: opts?.cwd,
        timeout: opts?.timeoutMs ?? 120_000,
        maxBuffer: 4 * 1024 * 1024,
        windowsHide: true,
      },
      (error, stdout, stderr) => {
        if (!error) {
          resolve({ ok: true, stdout: stdout ?? '', stderr: stderr ?? '', code: 0 });
          return;
        }
        const errObj = error as NodeJS.ErrnoException & { code?: number | string };
        resolve({
          ok: false,
          stdout: stdout ?? '',
          stderr: stderr || error.message || String(error),
          code: typeof errObj.code === 'number' ? errObj.code : null,
        });
      },
    );
  });

/** Remove raw PAT and base64-encoded Basic auth header values from diagnostic strings. */
export function redactToken(text: string, token?: string): string {
  const clean = (token || '').trim();
  if (!clean) return text;
  const b64 = Buffer.from(`x-access-token:${clean}`, 'utf8').toString('base64');
  return text.split(b64).join('[REDACTED]').split(clean).join('[REDACTED]');
}

/** Build transient git -c http.extraheader args only for HTTPS URLs when a token is provided. */
export function buildGitAuthArgs(repoUrl: string, token?: string): string[] {
  const clean = (token || '').trim();
  if (!clean || !repoUrl.trim().toLowerCase().startsWith('https://')) return [];
  const b64 = Buffer.from(`x-access-token:${clean}`, 'utf8').toString('base64');
  return ['-c', `http.extraheader=AUTHORIZATION: basic ${b64}`];
}

export function validateRepoUrl(url: string): string {
  const clean = url.trim();
  if (!clean) throw new Error('저장소 URL이 비어 있습니다.');
  if (clean.startsWith('-') || /[\s\0\r\n]/.test(clean)) {
    throw new Error('저장소 URL에 허용되지 않는 문자가 포함되어 있습니다.');
  }
  const ok = /^(https:\/\/|http:\/\/|ssh:\/\/|git@[^\s:]+:)/i.test(clean);
  if (!ok) throw new Error('지원하지 않는 저장소 URL 형식입니다 (https:// 또는 git@... 필요).');
  return clean;
}

export function validateBranch(branch?: string): string {
  const clean = (branch || DEFAULT_BRANCH).trim();
  if (!clean) return DEFAULT_BRANCH;
  if (clean.startsWith('-') || !/^[A-Za-z0-9._/-]+$/.test(clean) || clean.includes('..')) {
    throw new Error(`올바르지 않은 브랜치 이름입니다: ${clean}`);
  }
  return clean;
}

export function fileSha256(filePath: string): string {
  try {
    return createHash('sha256').update(readFileSync(filePath)).digest('hex');
  } catch {
    return '';
  }
}

interface PythonCandidate {
  file: string;
  args: string[];
  version: string;
}

async function detectPython312(customPython: string | undefined, run: CmdRunner): Promise<PythonCandidate | null> {
  const cands: Array<{ file: string; args: string[] }> = [];
  if (customPython && customPython.trim()) cands.push({ file: customPython.trim(), args: [] });
  cands.push({ file: 'py', args: ['-3.12'] }, { file: 'python', args: [] });
  for (const c of cands) {
    const res = await run(c.file, [...c.args, '-c', "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"], {
      timeoutMs: 15_000,
    });
    if (!res.ok) continue;
    const ver = res.stdout.trim();
    const [maj, min] = ver.split('.').map(Number);
    if (Number.isFinite(maj) && Number.isFinite(min) && (maj > 3 || (maj === 3 && min >= 12))) {
      return { ...c, version: ver };
    }
  }
  return null;
}

function readHostRole(runtimeDir: string): string {
  try {
    const raw = JSON.parse(readFileSync(join(runtimeDir, 'config', 'host_role.json'), 'utf8')) as { role?: string };
    return String(raw?.role || 'unknown');
  } catch {
    return '없음';
  }
}

export function hasRuntimeData(runtimeDir: string): boolean {
  try {
    const dataDir = join(runtimeDir, 'data');
    if (!existsSync(dataDir)) return false;
    return readdirSync(dataDir, { withFileTypes: true }).some((d) => d.isDirectory() && /^\d{8}$/.test(d.name));
  } catch {
    return false;
  }
}

function venvPythonPath(root: string, customPython?: string): string {
  const custom = (customPython || '').trim();
  return custom || join(root, 'venv', 'Scripts', 'python.exe');
}

function normalizeRoot(root: string): string {
  return (root || '').trim().replace(/[\\/]+$/, '');
}

export async function inspectLocalEnv(
  rawRoot: string,
  customPython?: string,
  checkRunning?: () => Promise<boolean>,
  run: CmdRunner = defaultCmdRunner,
): Promise<LocalEnvStatus> {
  const root = normalizeRoot(rawRoot);
  const rootExists = !!root && existsSync(root);
  const repoDir = root ? join(root, 'real_trading_bot') : '';
  const kisDir = root ? join(root, 'open-trading-api') : '';
  const runtimeDir = root ? join(root, 'runtime') : '';
  const venvPy = root ? venvPythonPath(root, customPython) : '';
  const kisYaml = join(homedir(), 'KIS', 'config', 'kis_devlp.yaml');

  const [gitVer, py, r003Running] = await Promise.all([
    run('git', ['--version'], { timeoutMs: 10_000 }),
    detectPython312(customPython, run),
    checkRunning ? checkRunning().catch(() => false) : Promise.resolve(false),
  ]);

  const repoExists = !!repoDir && existsSync(repoDir);
  const isGit = repoExists && existsSync(join(repoDir, '.git'));
  let branch = '';
  let commit = '';
  let dirty = false;
  let remote = '';
  if (isGit && gitVer.ok) {
    const [bRes, cRes, sRes, rRes] = await Promise.all([
      run('git', ['-C', repoDir, 'rev-parse', '--abbrev-ref', 'HEAD'], { timeoutMs: 10_000 }),
      run('git', ['-C', repoDir, 'rev-parse', '--short', 'HEAD'], { timeoutMs: 10_000 }),
      run('git', ['-C', repoDir, 'status', '--porcelain'], { timeoutMs: 10_000 }),
      run('git', ['-C', repoDir, 'remote', 'get-url', 'origin'], { timeoutMs: 10_000 }),
    ]);
    branch = bRes.ok ? bRes.stdout.trim() : '';
    commit = cRes.ok ? cRes.stdout.trim() : '';
    dirty = sRes.ok ? sRes.stdout.trim().length > 0 : false;
    remote = rRes.ok ? rRes.stdout.trim() : '';
  }

  const kisExists = !!kisDir && existsSync(kisDir);
  let kisCommit = '';
  if (kisExists && existsSync(join(kisDir, '.git')) && gitVer.ok) {
    const kRes = await run('git', ['-C', kisDir, 'rev-parse', '--short', 'HEAD'], { timeoutMs: 10_000 });
    kisCommit = kRes.ok ? kRes.stdout.trim() : '';
  }

  const venvExists = !!venvPy && existsSync(venvPy);
  const reqHash = repoExists ? fileSha256(join(repoDir, 'AutoBot', 'requirements.txt')) : '';
  const markerPath = root ? join(root, 'venv', '.autobot-req.sha256') : '';
  let reqSynced = false;
  if (venvExists && reqHash && existsSync(markerPath)) {
    try {
      reqSynced = readFileSync(markerPath, 'utf8').trim().toLowerCase() === reqHash.toLowerCase();
    } catch {
      reqSynced = false;
    }
  }

  return {
    root,
    rootExists,
    gitAvailable: gitVer.ok,
    pythonSpec: py ? `${py.version} (${[py.file, ...py.args].join(' ')})` : '',
    repo: { exists: repoExists, isGit, branch, commit, dirty, remote },
    kisRepo: { exists: kisExists, commit: kisCommit },
    venv: { exists: venvExists, python: venvPy, reqSynced },
    runtime: {
      exists: !!runtimeDir && existsSync(runtimeDir),
      role: runtimeDir ? readHostRole(runtimeDir) : '없음',
      hasData: runtimeDir ? hasRuntimeData(runtimeDir) : false,
    },
    kisConfig: { exists: existsSync(kisYaml), path: kisYaml },
    r003Running,
  };
}

async function syncRequirementsIfNeeded(
  root: string,
  repoDir: string,
  venvPy: string,
  forcePip: boolean,
  run: CmdRunner,
): Promise<{ ran: boolean; step: LocalSyncStep }> {
  const reqFile = join(repoDir, 'AutoBot', 'requirements.txt');
  if (!existsSync(reqFile)) {
    return { ran: false, step: { name: '패키지(requirements.txt)', ok: true, detail: 'requirements.txt 없음 - 건너뜀' } };
  }
  const reqHash = fileSha256(reqFile);
  const markerPath = join(root, 'venv', '.autobot-req.sha256');
  const prevHash = existsSync(markerPath) ? readFileSync(markerPath, 'utf8').trim().toLowerCase() : '';
  if (!forcePip && reqHash && prevHash === reqHash.toLowerCase()) {
    return { ran: false, step: { name: '패키지(requirements.txt)', ok: true, detail: '변경 없음 (설치 생략)' } };
  }
  const pipRes = await run(venvPy, ['-m', 'pip', 'install', '-r', reqFile], { timeoutMs: 600_000 });
  if (!pipRes.ok) {
    return {
      ran: true,
      step: { name: '패키지(requirements.txt)', ok: false, detail: (pipRes.stderr || pipRes.stdout || 'pip install 실패').slice(0, 400) },
    };
  }
  try {
    mkdirSync(join(root, 'venv'), { recursive: true });
    writeFileSync(markerPath, reqHash, 'utf8');
  } catch {
    /* non-fatal */
  }
  return { ran: true, step: { name: '패키지(requirements.txt)', ok: true, detail: '패키지 설치/동기화 완료' } };
}

export async function updateLocalEnv(
  opts: LocalSyncOptions,
  checkRunning: () => Promise<boolean>,
  run: CmdRunner = defaultCmdRunner,
): Promise<LocalSyncResult> {
  if (inFlight) return { ok: false, action: 'update', steps: [], error: '이미 로컬 동기화 작업이 진행 중입니다.' };
  inFlight = true;
  const steps: LocalSyncStep[] = [];
  const token = opts.githubToken;
  try {
    const root = normalizeRoot(opts.root);
    if (!root) return { ok: false, action: 'update', steps, error: '로컬 루트 폴더를 먼저 지정해 주세요.' };
    const branch = validateBranch(opts.branch);
    const status = await inspectLocalEnv(root, opts.python, checkRunning, run);
    if (status.r003Running) {
      return { ok: false, action: 'update', steps, error: '로컬 r003 봇이 실행 중입니다. 먼저 봇을 정지한 뒤 업데이트하세요.', status };
    }
    if (!status.gitAvailable) {
      return { ok: false, action: 'update', steps, error: 'git 이 설치되어 있지 않습니다.', status };
    }
    if (!status.repo.isGit) {
      return { ok: false, action: 'update', steps, error: 'real_trading_bot Git 저장소가 없습니다. 먼저 [로컬 환경 자동 설치]를 실행하세요.', status };
    }
    if (status.repo.dirty) {
      return { ok: false, action: 'update', steps, error: '작업트리에 미커밋 변경 사항이 있어 자동 업데이트를 중단했습니다.', status };
    }

    const repoDir = join(root, 'real_trading_bot');
    const remoteUrl = (opts.repoUrl || '').trim() || status.repo.remote || DEFAULT_REPO_URL;
    const authArgs = buildGitAuthArgs(remoteUrl, token);

    const fetchRes = await run('git', [...authArgs, '-C', repoDir, 'fetch', 'origin', branch], { timeoutMs: 120_000 });
    if (!fetchRes.ok) {
      const msg = redactToken(fetchRes.stderr || fetchRes.stdout || 'git fetch 실패', token);
      steps.push({ name: 'real_trading_bot fetch', ok: false, detail: msg });
      return { ok: false, action: 'update', steps, beforeCommit: status.repo.commit, error: msg, status };
    }
    const pullRes = await run('git', [...authArgs, '-C', repoDir, 'pull', '--ff-only', 'origin', branch], { timeoutMs: 120_000 });
    if (!pullRes.ok) {
      const msg = redactToken(pullRes.stderr || pullRes.stdout || 'git pull 실패', token);
      steps.push({ name: 'real_trading_bot pull', ok: false, detail: msg });
      return { ok: false, action: 'update', steps, beforeCommit: status.repo.commit, error: msg, status };
    }
    steps.push({ name: 'real_trading_bot 동기화', ok: true, detail: `origin/${branch} 반영 완료` });

    if (opts.updateKis && status.kisRepo.exists) {
      const kisDir = join(root, 'open-trading-api');
      const kDirty = await run('git', ['-C', kisDir, 'status', '--porcelain'], { timeoutMs: 10_000 });
      if (kDirty.ok && kDirty.stdout.trim() === '') {
        // Never send private GitHub PAT to the public KIS repository.
        const kPull = await run('git', ['-C', kisDir, 'pull', '--ff-only'], { timeoutMs: 120_000 });
        steps.push({
          name: 'open-trading-api 동기화',
          ok: kPull.ok,
          detail: kPull.ok ? '최신 커밋 반영 완료' : (kPull.stderr || '업데이트 실패').slice(0, 300),
        });
      } else {
        steps.push({ name: 'open-trading-api 동기화', ok: true, detail: '로컬 변경 있음 - 건너뜀' });
      }
    }

    let pipRan = false;
    const venvPy = venvPythonPath(root, opts.python);
    if (existsSync(venvPy)) {
      const pip = await syncRequirementsIfNeeded(root, repoDir, venvPy, !!opts.forcePip, run);
      pipRan = pip.ran;
      steps.push(pip.step);
      if (!pip.step.ok) {
        const after = await inspectLocalEnv(root, opts.python, checkRunning, run);
        return {
          ok: false,
          action: 'update',
          steps,
          beforeCommit: status.repo.commit,
          afterCommit: after.repo.commit,
          pipRan,
          error: pip.step.detail,
          status: after,
        };
      }
    } else {
      steps.push({ name: '패키지(requirements.txt)', ok: true, detail: 'venv 없음 - 패키지 설치 건너뜀' });
    }

    const after = await inspectLocalEnv(root, opts.python, checkRunning, run);
    return {
      ok: true,
      action: 'update',
      steps,
      beforeCommit: status.repo.commit,
      afterCommit: after.repo.commit,
      pipRan,
      status: after,
    };
  } catch (err) {
    return { ok: false, action: 'update', steps, error: redactToken(err instanceof Error ? err.message : String(err), token) };
  } finally {
    inFlight = false;
  }
}

export async function bootstrapLocalEnv(
  opts: LocalSyncOptions,
  checkRunning: () => Promise<boolean>,
  run: CmdRunner = defaultCmdRunner,
): Promise<LocalSyncResult> {
  if (inFlight) return { ok: false, action: 'bootstrap', steps: [], error: '이미 로컬 동기화 작업이 진행 중입니다.' };
  inFlight = true;
  const steps: LocalSyncStep[] = [];
  const token = opts.githubToken;
  try {
    const root = normalizeRoot(opts.root);
    if (!root) return { ok: false, action: 'bootstrap', steps, error: '로컬 루트 폴더를 먼저 지정해 주세요.' };
    const repoUrl = validateRepoUrl(opts.repoUrl || DEFAULT_REPO_URL);
    const kisUrl = validateRepoUrl(opts.kisRepoUrl || DEFAULT_KIS_REPO_URL);
    const branch = validateBranch(opts.branch);

    const status = await inspectLocalEnv(root, opts.python, checkRunning, run);
    if (status.r003Running) {
      return { ok: false, action: 'bootstrap', steps, error: '로컬 r003 봇이 실행 중입니다. 먼저 봇을 정지하세요.', status };
    }
    if (!status.gitAvailable) {
      return { ok: false, action: 'bootstrap', steps, error: 'git 이 설치되어 있지 않습니다 (winget install Git.Git).', status };
    }
    const py = await detectPython312(opts.python, run);
    if (!py) {
      return { ok: false, action: 'bootstrap', steps, error: 'Python 3.12 이상이 필요합니다 (winget install Python.Python.3.12).', status };
    }
    steps.push({ name: '사전 도구 확인', ok: true, detail: `git / Python ${py.version}` });

    const runtimeDir = join(root, 'runtime');
    mkdirSync(root, { recursive: true });
    mkdirSync(join(runtimeDir, 'config'), { recursive: true });
    mkdirSync(join(runtimeDir, 'data'), { recursive: true });
    mkdirSync(join(runtimeDir, 'log'), { recursive: true });
    const roleFile = join(runtimeDir, 'config', 'host_role.json');
    if (!existsSync(roleFile)) {
      writeFileSync(
        roleFile,
        JSON.stringify({ role: 'standby', note: '자동 설치 기본값 - 실거래 PC에서만 주 호스트로 전환' }, null, 2),
        'utf8',
      );
      steps.push({ name: 'runtime 초기화', ok: true, detail: '폴더 생성 + host_role.json(standby)' });
    } else {
      steps.push({ name: 'runtime 초기화', ok: true, detail: '기존 runtime·역할 파일 유지' });
    }

    const repoDir = join(root, 'real_trading_bot');
    const authArgs = buildGitAuthArgs(repoUrl, token);
    if (!existsSync(join(repoDir, '.git'))) {
      if (existsSync(repoDir)) {
        return { ok: false, action: 'bootstrap', steps, error: `${repoDir} 폴더가 이미 있지만 Git 저장소가 아닙니다.`, status };
      }
      const cloneRes = await run('git', [...authArgs, 'clone', '--branch', branch, repoUrl, repoDir], { timeoutMs: 180_000 });
      if (!cloneRes.ok) {
        const msg = redactToken(cloneRes.stderr || cloneRes.stdout || 'real_trading_bot clone 실패', token);
        steps.push({ name: 'real_trading_bot clone', ok: false, detail: msg });
        return { ok: false, action: 'bootstrap', steps, error: msg, status };
      }
      steps.push({ name: 'real_trading_bot clone', ok: true, detail: `${branch} 체크아웃 완료` });
    } else if (status.repo.dirty) {
      steps.push({ name: 'real_trading_bot 동기화', ok: true, detail: '미커밋 변경 있음 - pull 건너뜀' });
    } else {
      const pullAuth = buildGitAuthArgs(status.repo.remote || repoUrl, token);
      const fetchRes = await run('git', [...pullAuth, '-C', repoDir, 'fetch', 'origin', branch], { timeoutMs: 120_000 });
      const pullRes = fetchRes.ok
        ? await run('git', [...pullAuth, '-C', repoDir, 'pull', '--ff-only', 'origin', branch], { timeoutMs: 120_000 })
        : fetchRes;
      if (!pullRes.ok) {
        const msg = redactToken(pullRes.stderr || pullRes.stdout || 'pull 실패', token);
        steps.push({ name: 'real_trading_bot 동기화', ok: false, detail: msg });
        return { ok: false, action: 'bootstrap', steps, error: msg, status };
      }
      steps.push({ name: 'real_trading_bot 동기화', ok: true, detail: `origin/${branch} 최신화 완료` });
    }

    const kisDir = join(root, 'open-trading-api');
    if (!existsSync(join(kisDir, '.git'))) {
      if (!existsSync(kisDir)) {
        const kClone = await run('git', ['clone', kisUrl, kisDir], { timeoutMs: 180_000 });
        if (!kClone.ok) {
          const msg = (kClone.stderr || kClone.stdout || 'open-trading-api clone 실패').slice(0, 300);
          steps.push({ name: 'open-trading-api clone', ok: false, detail: msg });
          return { ok: false, action: 'bootstrap', steps, error: msg, status };
        }
        steps.push({ name: 'open-trading-api clone', ok: true, detail: '클론 완료' });
      } else {
        steps.push({ name: 'open-trading-api', ok: true, detail: '기존 비-Git 폴더 유지' });
      }
    } else if (opts.updateKis) {
      const kDirty = await run('git', ['-C', kisDir, 'status', '--porcelain'], { timeoutMs: 10_000 });
      if (kDirty.ok && kDirty.stdout.trim() === '') {
        const kPull = await run('git', ['-C', kisDir, 'pull', '--ff-only'], { timeoutMs: 120_000 });
        steps.push({ name: 'open-trading-api 동기화', ok: kPull.ok, detail: kPull.ok ? '업데이트 완료' : (kPull.stderr || '실패').slice(0, 200) });
      }
    } else {
      steps.push({ name: 'open-trading-api', ok: true, detail: '기존 저장소 유지' });
    }

    const venvDir = join(root, 'venv');
    const venvPy = venvPythonPath(root, opts.python);
    if (!existsSync(venvPy)) {
      const mkVenv = await run(py.file, [...py.args, '-m', 'venv', venvDir], { timeoutMs: 180_000 });
      if (!mkVenv.ok) {
        const msg = (mkVenv.stderr || mkVenv.stdout || 'venv 생성 실패').slice(0, 300);
        steps.push({ name: 'venv 생성', ok: false, detail: msg });
        return { ok: false, action: 'bootstrap', steps, error: msg, status };
      }
      steps.push({ name: 'venv 생성', ok: true, detail: venvPy });
    } else {
      steps.push({ name: 'venv 확인', ok: true, detail: venvPy });
    }

    const pip = await syncRequirementsIfNeeded(root, repoDir, venvPy, !!opts.forcePip, run);
    steps.push(pip.step);
    const after = await inspectLocalEnv(root, opts.python, checkRunning, run);
    return {
      ok: pip.step.ok,
      action: 'bootstrap',
      steps,
      beforeCommit: status.repo.commit,
      afterCommit: after.repo.commit,
      pipRan: pip.ran,
      error: pip.step.ok ? undefined : pip.step.detail,
      status: after,
    };
  } catch (err) {
    return { ok: false, action: 'bootstrap', steps, error: redactToken(err instanceof Error ? err.message : String(err), token) };
  } finally {
    inFlight = false;
  }
}
