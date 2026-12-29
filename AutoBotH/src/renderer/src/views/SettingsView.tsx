/*
 * Update log
 * - [2026-12-21] type=feat - (user) 매매 방식 설명서 (규칙 · Edge AI · VWAP · VRM = VWAP 회복 모멘텀) 맨 위 (MethodManual)
 * - [2026-12-18] type=feat - (user 2026-12-18) 고급: 전체 설정값 - each key with its description (r001 comment), the search looks in it
 *   too; a trade reason double-clicked in 매매 결과 opens the section at its key (store settingsFocus). New 고급: 적응형 청산 엔진 - the
 *   r024 engine fields of each method (field + description + default / effective), saved as EXIT_ / EDGE_EXIT_ / VWAP_EXIT_ENGINE_CONFIG
 * - [2026-12-13] type=fix - (Codex 14th re-review) the bot running / stopped / not known from botRunningOf (shared/strategy): a status
 *   without its running field beside reported running values is the running bot's, as the cards / the summary (was !!status.running)
 * - [2026-12-09] type=feat - (user 2026-12-09: 설정 창과 제어 창의 중복 정리) 운용 시간: 자동매매 시간 (ENABLE_NXT_TRADING) is no longer
 *   switched here - it shows each method's 매매 시간 (프리 / 정규장 / 애프터) read-only with a link to the control tab, where 적용 derives
 *   ENABLE_NXT_TRADING from them (two writers had overwritten each other and hidden values were wiped on the next 적용). 모니터링 정규장만
 *   while a method trades 프리 / 애프터 asks first and switches those off in the same set (no hidden method values behind a closed
 *   common switch). The list texts follow the current behavior (real new buys of 규칙 / Edge AI only in the regular session).
 *   고급: 전체 설정값: the keys of the control tab / 운용 시간 are read-only there (managedKeyNote)
 * - [2026-12-04] type=docs - 자동매매 시간 = the switch over the three methods' own 매매 시간 (control tab cards, user 2026-12-04)
 * - [2026-12-01] type=perf - 운용 시간 (NXT) change / reset = { quick } (user 2026-12-01): NXT is in the quick re-read (~0.4 s, was ~1.7 s)
 * - [2026-11-23] type=feat - 운용 시간 split in two (user 2026-11-23): 모니터링 시간 (ENABLE_NXT_SESSION) and 자동매매 시간
 *   (ENABLE_NXT_TRADING - 08:00~20:00 only inside the monitoring hours); the list says what each combination does (close
 *   time, paper trading in the NXT sessions, post-close job 20:05)
 * - [2026-11-04] type=feat - Settings / connection: SSH (host, port, user, key file + passphrase or password - stored encrypted by
 *   the main process), remote root, python path, poll interval, session open time, cache retention; date selection (server folders
 *   and local cache), local folder (fixtures), condition JSON refresh, and the list of unknown tags/reasons
 * - [2026-11-05] type=feat - SSH proxy option (same as TermH Add/Edit Host): 프록시 select (사용 안 함 / ProxyCommand / SOCKS5 / HTTP CONNECT)
 *   with the ProxyCommand line + %h/%p/%r hint, or proxy host/port/user/password (password stored encrypted like the SSH secret)
 * - [2026-11-07] type=feat - "매매 시간 (서버 r003)": NXT session toggle (ENABLE_NXT_SESSION via r016 set / unset - back to the r001
 *   value is an unset, so no override is left behind) with the stored / running value and the restart-needed mark. The funnel start
 *   time ("장 시작 (집계 기준)") is automatic by default: it follows the server NXT setting (08:00 / 09:00); unticking it enables
 *   the manual time
 * - [2026-11-07] type=fix - The date select starts at (and follows) the loaded date; "저장 후 연결" opens the selected past date
 * - [2026-11-10] type=feat - "실행 위치" section: 라즈베리파이 (SSH) / 이 PC (로컬), local root + venv Python (checked live), local poll
 *   intervals, automation (tick collector, post-close job + time + Edge AI, watchlist copy to the Pi, keep awake), doctor of both
 *   hosts side by side (version mismatches marked), KIS config import from the Pi and the one-time setup steps
 * - [2026-11-05] type=feat - "고급: 전체 설정값" (collapsed): `schema --all` (~380 r001 constants) with a search box and the same value
 *   editor as the pipeline panel (only changed keys are sent in one `set`); the read-only note now lists the r016 control calls
 * - [2026-11-18] type=perf - "고급: 전체 설정값": the last key list (dataCache) is shown while the fresh one loads
 * - [2026-11-19] type=fix - 장 마감 작업 자동 실행 label uses the jobs-tab step names: 데이터 수집(g001) → 종목 선별(g002) → 감시목록 반영(r004)
 * - [2026-11-20] type=feat - 운용 시간 (user 2026-11-20): the 매매 시간 checkbox became a 정규장만 / 프리·애프터 포함 switch (same r001
 *   ENABLE_NXT_SESSION) that lists what follows it (trading, tick collector, post-close job time, chart axes; paper trading stays regular).
 *   Post-close job: one start time per mode (postcloseTimeRegular 15:40 / postcloseTime 20:10); the collector line shows its window
 */

import { Fragment, useEffect, useMemo, useState } from 'react';
import { useStore } from '../store';
import { peek, put } from '../dataCache';
import type { Settings } from '../../../shared/types';
import { fmtInt } from '../lib';
import { ymdDash } from '../../../shared/time';
import { botRunningOf } from '../../../shared/strategy';
import {
  localManualNotices,
  localSetupPrereqs,
  managedKeyNote,
  methodSessionsOf,
  NXT_KEY,
  NXT_METHOD_KEYS,
  NXT_PRE_KEYS,
  NXT_TRADE_KEY,
  nxtSessionOn,
  resolveSessionOpen,
  sessionsKo,
  type DoctorReport,
  type LocalEnvStatus,
  type LocalSyncResult,
  type NxtFlag,
  type NxtMethod,
  type SchemaDoc,
} from '../../../shared/control';
import { MethodManual } from '../components/MethodManual';
import { EditorActions, focusValueRow, useValueEditing, ValuesEditor, type EditItem } from '../components/ValuesEditor';
import { ColGrip, ColGroup, ColTr, colTable, useColWidths } from '../components/useColWidths';

export function SettingsView() {
  const unknownCols = useColWidths('autoboth.cols.unknownCols', 3);   // [2026-12-08] (user) move / resize columns
  const stored = useStore((s) => s.settings);
  const status = useStore((s) => s.status);
  const snap = useStore((s) => s.snapshot);
  const conditions = useStore((s) => s.conditions);
  const [form, setForm] = useState<Settings | null>(stored);
  const [secret, setSecret] = useState('');
  const [proxySecret, setProxySecret] = useState('');
  const [msg, setMsg] = useState('');
  const [dates, setDates] = useState<{ remote: string[]; cached: string[] }>({ remote: [], cached: [] });
  // the date select shows the loaded day (kept when the tab is left and re-entered)
  const [date, setDate] = useState(status.date || '');
  useEffect(() => setDate(status.date || ''), [status.date]);
  const nxt = useStore((s) => s.control.nxt);

  const [connecting, setConnecting] = useState(false);
  useEffect(() => setForm(stored), [stored]);
  const loadDates = () =>
    window.api
      .listDates()
      .then((d) => setDates({ remote: d?.remote || [], cached: d?.cached || [] }))
      .catch(() => undefined);
  useEffect(() => {
    void loadDates();
  }, [status.conn]);

  if (!form) return null;
  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => setForm({ ...form, [k]: v });

  const save = async (): Promise<boolean> => {
    try {
      const r = await window.api.saveSettings({ ...form, ...(secret ? { secret } : {}), ...(proxySecret ? { proxySecret } : {}) });
      if (!r.ok) {
        setMsg(r.error);
        return false;
      }
      useStore.setState({ settings: r.settings });
      setSecret('');
      setProxySecret('');
      setMsg('저장했습니다.');
      return true;
    } catch (e) {
      setMsg(`저장 실패: ${e instanceof Error ? e.message : String(e)}`);
      return false;
    }
  };
  const connect = async () => {
    if (connecting) return;
    setConnecting(true);
    try {
      if (!(await save())) return;
      setMsg('연결 중…');
      const r = await window.api.connect(date && date !== status.serverDate ? date : undefined);
      setMsg(r.ok ? '연결했습니다.' : `연결 실패: ${r.error}`);
    } catch (e) {
      setMsg(`연결 실패: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setConnecting(false);
    }
  };
  const allDates = [...new Set([...dates.remote, ...dates.cached])].sort().reverse();

  return (
    <div className="settings">
      {/* [2026-12-21] (user) the trading-method manual (규칙 · Edge AI · VWAP · VRM) */}
      <MethodManual />
      <RunModeSection form={form} set={set} onConnect={connect} onSave={save} msg={msg} connecting={connecting} />

      <section>
        <h3>라즈베리파이 SSH 연결 {form.runMode === 'local' ? '(예비 호스트 - 상태 확인 / standby 전환 / 감시목록 복사용)' : ''}</h3>
        <div className="form">
          <label>호스트</label>
          <input value={form.host} onChange={(e) => set('host', e.target.value)} placeholder="raspberrypi.local / 192.168.0.x" />
          <label>포트</label>
          <input type="number" value={form.port} onChange={(e) => set('port', Number(e.target.value))} />
          <label>사용자</label>
          <input value={form.username} onChange={(e) => set('username', e.target.value)} />
          <label>인증</label>
          <div className="seg">
            <button className={form.authMethod === 'key' ? 'on' : ''} onClick={() => set('authMethod', 'key')}>
              개인키 (PEM)
            </button>
            <button className={form.authMethod === 'password' ? 'on' : ''} onClick={() => set('authMethod', 'password')}>
              비밀번호
            </button>
          </div>
          {form.authMethod === 'key' && (
            <>
              <label>개인키 파일</label>
              <div className="row">
                <input value={form.keyPath} onChange={(e) => set('keyPath', e.target.value)} />
                <button onClick={async () => { const p = await window.api.pickKey(); if (p) set('keyPath', p); }}>찾기…</button>
              </div>
            </>
          )}
          <label>{form.authMethod === 'key' ? '키 암호 (선택)' : '비밀번호'}</label>
          <div className="row">
            <input type="password" value={secret} onChange={(e) => setSecret(e.target.value)} placeholder={form.hasSecret ? '저장됨 (바꾸려면 입력)' : '없음'} />
            {form.hasSecret && (
              <button onClick={async () => { const r = await window.api.saveSettings({ ...form, secret: '' }); if (r.ok) useStore.setState({ settings: r.settings }); }}>지우기</button>
            )}
          </div>
          <label>프록시</label>
          <select value={form.proxyType || ''} onChange={(e) => set('proxyType', e.target.value as Settings['proxyType'])}>
            <option value="">사용 안 함 (직접 연결)</option>
            <option value="command">ProxyCommand</option>
            <option value="socks5">SOCKS5</option>
            <option value="http">HTTP CONNECT</option>
          </select>
          {form.proxyType === 'command' && (
            <>
              <label>ProxyCommand</label>
              <div className="field-col">
                <input
                  className="mono"
                  spellCheck={false}
                  value={form.proxyCommand || ''}
                  onChange={(e) => set('proxyCommand', e.target.value)}
                  placeholder="cloudflared access ssh --hostname %h"
                />
                <p className="muted small">
                  %h = 호스트, %p = 포트, %r = 사용자명, %% = %<br />
                  예: <code>cloudflared access ssh --hostname %h</code>
                  <br />
                  예: <code>ssh -W %h:%p user@jumphost</code>
                </p>
              </div>
            </>
          )}
          {(form.proxyType === 'socks5' || form.proxyType === 'http') && (
            <>
              <label>프록시 호스트</label>
              <input spellCheck={false} value={form.proxyHost || ''} onChange={(e) => set('proxyHost', e.target.value)} />
              <label>프록시 포트</label>
              <input
                type="number"
                value={form.proxyPort || ''}
                onChange={(e) => set('proxyPort', Number(e.target.value) || 0)}
                placeholder={form.proxyType === 'socks5' ? '1080' : '8080'}
              />
              <label>프록시 사용자 (선택)</label>
              <input value={form.proxyUser || ''} onChange={(e) => set('proxyUser', e.target.value)} />
              <label>프록시 비밀번호 (선택)</label>
              <div className="row">
                <input
                  type="password"
                  value={proxySecret}
                  onChange={(e) => setProxySecret(e.target.value)}
                  placeholder={form.hasProxySecret ? '저장됨 (바꾸려면 입력)' : '없음'}
                />
                {form.hasProxySecret && (
                  <button onClick={async () => { const r = await window.api.saveSettings({ ...form, proxySecret: '' }); if (r.ok) useStore.setState({ settings: r.settings }); }}>지우기</button>
                )}
              </div>
            </>
          )}
          <label>원격 루트</label>
          <input value={form.remoteRoot} onChange={(e) => set('remoteRoot', e.target.value)} />
          <label>Python</label>
          <input value={form.pythonPath} onChange={(e) => set('pythonPath', e.target.value)} />
          <label>폴링 주기 (초)</label>
          <input type="number" min={3} value={form.pollSec} onChange={(e) => set('pollSec', Number(e.target.value))} />
          <label>봇 상태 확인 주기 (초)</label>
          <input type="number" min={15} value={form.statusPollSec} onChange={(e) => set('statusPollSec', Number(e.target.value))} title="r016 status 호출 주기 - 호출마다 서버(라즈베리파이)에서 Python이 실행되므로 15초 이상. 창을 최소화하면 120초" />
          <label>장 시작 (집계 기준)</label>
          <div className="inline-row" title="이 시각 전의 반려는 '개장 전'으로 따로 집계합니다 (깔때기에서 제외). r003의 매매 시간과는 무관합니다.">
            <label className="check">
              <input type="checkbox" checked={form.sessionOpenAuto} onChange={(e) => set('sessionOpenAuto', e.target.checked)} /> 자동 (서버 NXT 설정)
            </label>
            {form.sessionOpenAuto ? (
              <span className="muted">
                {resolveSessionOpen(true, form.sessionOpen, nxt)}
                {nxt ? (nxt.running ?? nxt.effective ? ' - NXT 운용' : ' - 정규장만') : ' - 서버 값 모름, 수동 값 사용'}
              </span>
            ) : (
              <input value={form.sessionOpen} onChange={(e) => set('sessionOpen', e.target.value)} placeholder="09:00" style={{ width: 90 }} />
            )}
          </div>
          <label>로컬 캐시 보관 (일)</label>
          <input type="number" min={1} value={form.retentionDays} onChange={(e) => set('retentionDays', Number(e.target.value))} />
        </div>
        <div className="actions">
          <button disabled={connecting} onClick={save}>저장</button>
          <button disabled={connecting} className="primary" onClick={connect}>
            저장 후 연결
          </button>
          <button onClick={() => window.api.disconnect()} disabled={connecting || status.conn === 'idle' || status.conn === 'local'}>
            연결 해제
          </button>
          <span className="muted">{msg}</span>
        </div>
        <p className="muted small">
          로그는 SFTP로 읽기만 합니다. 서버 변경(봇 실행/정지, 설정값, 감시목록)은 모두 <code>live_trading/r016_control.py</code>를 통해서만 하며, 주문 API와 계좌 정보에는 접근하지 않습니다. 비밀번호/키 암호/프록시 비밀번호는 Windows 사용자 계정으로 암호화(safeStorage)해 저장합니다.
          장 시작(집계 기준) 시각이 바뀌면 열려 있는 날짜를 다시 집계합니다.
        </p>
      </section>

      <NxtSection />

      <section>
        <h3>날짜 / 데이터 소스</h3>
        <div className="actions">
          <select value={date} onChange={(e) => setDate(e.target.value)}>
            <option value="">날짜 선택…</option>
            {allDates.map((d) => (
              <option key={d} value={d}>
                {ymdDash(d)} {dates.remote.includes(d) ? '' : '(캐시)'}
                {d === status.serverDate ? ' - 오늘' : ''}
              </option>
            ))}
          </select>
          <button disabled={!date} onClick={async () => { const r = await window.api.openDay(date); setMsg(r.ok ? `${ymdDash(date)} 로드` : r.error); }}>
            열기
          </button>
          <button onClick={loadDates}>목록 새로고침</button>
          <button
            onClick={async () => {
              const d = await window.api.pickFolder();
              if (!d) return;
              const r = await window.api.openLocal(d);
              setMsg(r.ok ? `로컬 폴더: ${d}` : r.error);
            }}
          >
            로컬 폴더 열기…
          </button>
        </div>
        <p className="muted small">오늘(서버 날짜)은 {form.pollSec}초마다 증분 수신(봇 상태는 {form.statusPollSec}초마다, 창 최소화 시 120초), 지난 날짜는 폴링 없이 1회 로드합니다. 로컬 폴더는 runtime/log/YYYYMMDD 복사본(픽스처)을 SSH 없이 엽니다.</p>
      </section>

      <section>
        <h3>조건 목록</h3>
        <p>
          출처: <b>{conditions?.source === 'server' ? '서버' : conditions?.source === 'cache' ? '마지막 성공본 (캐시)' : '앱 내장 스냅샷'}</b> · 생성 {conditions?.generated_at || '-'} · 매수{' '}
          {conditions?.buy.length || 0} / 매도 {conditions?.sell.length || 0} · entry_trigger_mode={conditions?.entry_trigger_mode || '-'} · trading_strategy_mode=
          {conditions?.trading_strategy_mode || '-'}
        </p>
        <div className="actions">
          <button
            onClick={async () => {
              setMsg('조건 JSON 받는 중…');
              const r = await window.api.refreshConditions();
              setMsg(r.ok ? '조건 JSON을 새로 받았습니다.' : `실패: ${r.error}`);
            }}
          >
            조건 JSON 새로고침
          </button>
        </div>
      </section>

      <AdvancedValues />

      <section>
        <h3>알 수 없는 태그 / 사유 ({fmtInt(snap?.warnings || 0)}줄)</h3>
        <p className="muted small">매핑 표에 없는 줄은 버리지 않고 여기에 모읍니다 (숫자는 # 로 묶음). 새 조건이 추가되면 이 목록에 나타납니다.</p>
        <div className="table-wrap short">
          <table {...colTable(unknownCols, 'grid compact')}>
            <ColGroup cols={unknownCols} />
            <thead>
              <ColTr cols={unknownCols} head>
                <th>태그 | 사유 형태<ColGrip cols={unknownCols} i={0} /></th>
                <th className="num">건수<ColGrip cols={unknownCols} i={1} /></th>
                <th>예시 원문<ColGrip cols={unknownCols} i={2} /></th>
              </ColTr>
            </thead>
            <tbody>
              {(snap?.unknown || []).map((u) => (
                <ColTr cols={unknownCols} key={u.key}>
                  <td className="mono">{u.key}</td>
                  <td className="num">{fmtInt(u.count)}</td>
                  <td className="mono raw-cell" title={u.sample}>
                    {u.sample}
                  </td>
                </ColTr>
              ))}
              {!snap?.unknown.length && (
                <ColTr cols={unknownCols}>
                  <td colSpan={3} className="muted center">
                    없음
                  </td>
                </ColTr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

type SetFn = <K extends keyof Settings>(k: K, v: Settings[K]) => void;

/** [2026-11-10] where r003 runs + local mode paths + automation + environment check */
function RunModeSection({ form, set, onConnect, onSave, msg, connecting }: { form: Settings; set: SetFn; onConnect: () => void; onSave: () => Promise<boolean>; msg: string; connecting: boolean }) {
  const nxtOn = useStore((s) => nxtSessionOn(s.control.nxt));
  const status = useStore((s) => s.status);
  const [check, setCheck] = useState<{ problem: string; paths: { python: string; r016: string; runtime: string } } | null>(null);
  const [envStatus, setEnvStatus] = useState<LocalEnvStatus | null>(null);
  const [syncBusy, setSyncBusy] = useState(false);
  const [syncRes, setSyncRes] = useState<LocalSyncResult | null>(null);
  const [repoUrl, setRepoUrl] = useState('https://github.com/mmgsdimcfg/real_trading_bot.git');
  const [githubToken, setGithubToken] = useState('');
  const [updateKis, setUpdateKis] = useState(false);
  const [doc, setDoc] = useState<{ self?: DoctorReport | null; peer?: DoctorReport | null; selfErr?: string; peerErr?: string; peerLabel?: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [kisMsg, setKisMsg] = useState('');
  const [copiedId, setCopiedId] = useState('');
  const local = form.runMode === 'local';
  const prereqs = envStatus ? localSetupPrereqs(envStatus) : [];
  const manualNotices = envStatus ? localManualNotices(envStatus) : [];

  const copyText = (id: string, text: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedId(id);
      setTimeout(() => setCopiedId((cur) => (cur === id ? '' : cur)), 1500);
    }).catch(() => undefined);
  };

  const refreshLocalStatus = async (aliveCheck?: () => boolean) => {
    try {
      const [chk, env] = await Promise.all([
        window.api.localCheck(form),
        local ? window.api.localEnvStatus(form) : Promise.resolve(null),
      ]);
      if (aliveCheck && !aliveCheck()) return;
      setCheck(chk);
      if (env) setEnvStatus(env);
    } catch {
      // ignore transient local check errors
    }
  };

  useEffect(() => {
    let alive = true;
    void refreshLocalStatus(() => alive);
    return () => {
      alive = false;
    };
  }, [form.localRoot, form.localPython, form.runMode]); // eslint-disable-line react-hooks/exhaustive-deps

  const runLocalSync = async (kind: 'update' | 'bootstrap') => {
    const title = kind === 'update' ? 'GitHub에서 AutoBot을 최신 커밋으로 업데이트할까요?' : '지정한 로컬 폴더에 AutoBot 실행 환경을 자동 설치/보완할까요?';
    if (!window.confirm(title)) return;
    setSyncBusy(true);
    setSyncRes(null);
    const token = githubToken;
    setGithubToken('');
    try {
      const opts = {
        root: form.localRoot,
        python: form.localPython || undefined,
        repoUrl: repoUrl.trim() || undefined,
        githubToken: token || undefined,
        updateKis,
      };
      const res = kind === 'update' ? await window.api.localUpdate(opts) : await window.api.localBootstrap(opts);
      setSyncRes(res);
      if (res.status) setEnvStatus(res.status);
      setCheck(await window.api.localCheck(form));
      if (kind === 'bootstrap' && res.ok && res.status) {
        const postNotices = localManualNotices(res.status).filter((n) => n.id === 'kis_config' || n.id === 'runtime_data');
        if (postNotices.length > 0) {
          window.alert(
            '로컬 환경 설치가 완료되었습니다.\n\n보안상 자동 복사되지 않는 항목을 확인해 주세요:\n'
            + postNotices.map((n) => `- ${n.title}${n.path ? ` (${n.path})` : ''}`).join('\n'),
          );
        }
      }
    } catch (err) {
      setSyncRes({ ok: false, action: kind, steps: [], error: String(err) });
    } finally {
      setSyncBusy(false);
    }
  };

  const runDoctor = async () => {
    setBusy(true);
    setDoc(null);
    const [a, info, b] = await Promise.all([window.api.ctlDoctor(), window.api.peerInfo(), window.api.peerDoctor()]);
    setDoc({ self: a.data, selfErr: a.ok ? undefined : a.error, peer: b.data, peerErr: b.ok ? undefined : b.error, peerLabel: info.label });
    setBusy(false);
  };
  const importKis = async () => {
    setKisMsg('가져오는 중…');
    const r = await window.api.peerImportKis();
    setKisMsg(r.cancelled ? '' : r.ok ? `저장했습니다: ${r.path}` : `실패: ${r.error}`);
  };

  return (
    <section>
      <h3>실행 위치 (r003 자동매매)</h3>
      <div className="actions">
        <div className="seg">
          <button className={!local ? 'on' : ''} onClick={() => set('runMode', 'remote')}>
            라즈베리파이 (SSH)
          </button>
          <button className={local ? 'on' : ''} onClick={() => set('runMode', 'local')}>
            이 PC (로컬)
          </button>
        </div>
        <span className="muted small">
          현재 연결: {status.conn === 'connected' ? (status.mode === 'local' ? '이 PC' : '라즈베리파이') : '없음'} - 바꾼 뒤 [저장 후 연결]을 누르면 적용됩니다. 제어 탭 맨 위 "매매 실행 위치"에서 [여기서 실행]으로도 바꿀 수 있습니다.
        </span>
      </div>
      {local && (
        <>
          <div className="form">
            <label>로컬 루트 폴더</label>
            <div className="row">
              <input value={form.localRoot} onChange={(e) => set('localRoot', e.target.value)} placeholder="D:\make_utils\Trading (real_trading_bot / runtime / venv 가 있는 폴더)" />
              <button
                onClick={async () => {
                  const p = await window.api.pickFolderTitled('로컬 루트 폴더 (real_trading_bot 이 있는 폴더)');
                  if (p) set('localRoot', p);
                }}
              >
                찾기…
              </button>
            </div>
            <label>Python (venv)</label>
            <div className="row">
              <input value={form.localPython} onChange={(e) => set('localPython', e.target.value)} placeholder={check?.paths.python || '<루트>\\venv\\Scripts\\python.exe'} />
              <button
                onClick={async () => {
                  const p = await window.api.pickFile('venv 의 python.exe');
                  if (p) set('localPython', p);
                }}
              >
                찾기…
              </button>
            </div>
            <label>로그 폴링 (초)</label>
            <input type="number" min={1} value={form.localPollSec} onChange={(e) => set('localPollSec', Number(e.target.value))} />
            <label>봇 상태 확인 (초)</label>
            <input type="number" min={3} value={form.localStatusPollSec} onChange={(e) => set('localStatusPollSec', Number(e.target.value))} />
          </div>
          {check?.problem ? <p className="err-text small">{check.problem}</p> : <p className="muted small">로컬 실행 준비됨 · 런타임 {check?.paths.runtime}</p>}

          <h3>로컬 AutoBot · GitHub 동기화</h3>
          {prereqs.length > 0 && (
            <div className="small" role="alert" style={{ border: '1px solid #d97706', borderRadius: 6, padding: '8px 10px', margin: '6px 0' }}>
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <b className="err-text">사전 필수 도구 설치 필요 (최초 1회)</b>
                <button disabled={syncBusy} onClick={() => void refreshLocalStatus()}>다시 확인</button>
              </div>
              <ul style={{ margin: '4px 0 0 18px' }}>
                {prereqs.map((p) => (
                  <li key={p.id}>
                    <b>{p.label}</b> — {p.detail}{' '}
                    <code>{p.installCmd}</code>{' '}
                    <button onClick={() => copyText(p.id, p.installCmd)}>
                      {copiedId === p.id ? '복사됨' : '명령 복사'}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {envStatus && (
            <p className="small muted">
              AutoBot: <b>{envStatus.repo.isGit ? `${envStatus.repo.branch || 'HEAD'}@${envStatus.repo.commit || '-'}` : '미설치'}</b>
              {envStatus.repo.dirty && <span className="err-text"> (미커밋 변경 있음)</span>}
              {' · '}KIS코드: <b>{envStatus.kisRepo.exists ? envStatus.kisRepo.commit || '있음' : '없음'}</b>
              {' · '}venv: <b>{envStatus.venv.exists ? (envStatus.venv.reqSynced ? '최신' : '패키지 갱신 필요') : '없음'}</b>
              {' · '}KIS설정: <b>{envStatus.kisConfig.exists ? '있음' : '없음'}</b>
              {' · '}역할: <b>{envStatus.runtime.role}</b>
              {' · '}로컬 봇: <b>{envStatus.r003Running ? '실행 중 (업데이트 불가)' : '정지'}</b>
            </p>
          )}
          <div className="actions">
            <button disabled={syncBusy} onClick={() => void refreshLocalStatus()}>
              상태 새로고침
            </button>
            <button
              disabled={syncBusy || !envStatus?.repo.isGit || envStatus.repo.dirty || envStatus.r003Running}
              onClick={() => void runLocalSync('update')}
            >
              GitHub에서 AutoBot 업데이트
            </button>
            <button
              disabled={syncBusy || !form.localRoot.trim() || !!envStatus?.r003Running || prereqs.length > 0}
              title={prereqs.length > 0 ? `사전 도구(${prereqs.map((p) => p.label).join(', ')})를 먼저 설치하세요` : undefined}
              onClick={() => void runLocalSync('bootstrap')}
            >
              로컬 환경 자동 설치 / 보완
            </button>
            {syncBusy && <i className="spinner" />}
          </div>
          {manualNotices.length > 0 && (
            <div
              className="small"
              role="alert"
              style={{
                border: `1px solid ${manualNotices.some((n) => n.severity === 'warn') ? '#d97706' : '#3b82f6'}`,
                borderRadius: 6,
                padding: '8px 10px',
                margin: '6px 0',
              }}
            >
              <b>보안 · 수동 준비 알림</b>
              <ul style={{ margin: '4px 0 0 18px' }}>
                {manualNotices.map((n) => (
                  <li key={n.id} className={n.severity === 'warn' ? undefined : 'muted'}>
                    <b>[{n.severity === 'warn' ? '!' : 'i'}] {n.title}</b> — {n.detail}
                    {n.path && (
                      <>
                        {' '}<code>{n.path}</code>{' '}
                        <button onClick={() => copyText(n.id, n.path!)}>
                          {copiedId === n.id ? '복사됨' : '경로 복사'}
                        </button>
                      </>
                    )}
                    {n.id === 'kis_config' && form.host && (
                      <>
                        {' '}
                        <button onClick={() => void importKis()}>KIS 설정 가져오기</button>
                      </>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}
          <details className="small">
            <summary>GitHub 연동 옵션 (Private 저장소 · 선택)</summary>
            <div className="form" style={{ marginTop: 6 }}>
              <label>저장소 URL</label>
              <input value={repoUrl} onChange={(e) => setRepoUrl(e.target.value)} placeholder="https://github.com/mmgsdimcfg/real_trading_bot.git" />
              <label>일회성 Read-only PAT</label>
              <input
                type="password"
                value={githubToken}
                onChange={(e) => setGithubToken(e.target.value)}
                placeholder="비공개 저장소 HTTPS 접속 시만 입력 (저장 안 함)"
              />
              <label className="check" style={{ gridColumn: '1 / -1' }}>
                <input type="checkbox" checked={updateKis} onChange={(e) => setUpdateKis(e.target.checked)} /> open-trading-api도 함께 업데이트
              </label>
            </div>
          </details>
          {syncRes && (
            <div className="small" style={{ marginTop: 6 }}>
              {syncRes.error && <p className="err-text">{syncRes.error}</p>}
              {syncRes.steps.length > 0 && (
                <ul>
                  {syncRes.steps.map((st, idx) => (
                    <li key={idx} className={st.ok ? 'muted' : 'err-text'}>
                      {st.ok ? '✓' : '✗'} {st.name}: {st.detail}
                    </li>
                  ))}
                </ul>
              )}
              {syncRes.ok && (
                <p className="muted">
                  완료 ({syncRes.beforeCommit || '-'} → {syncRes.afterCommit || '-'})
                  {syncRes.pipRan ? ' · pip 패키지 동기화됨' : ''}
                </p>
              )}
            </div>
          )}

          <h3>자동 실행 (앱이 켜져 있을 때)</h3>
          <div className="checks">
            <label className="check">
              <input type="checkbox" checked={form.autoCollector} onChange={(e) => set('autoCollector', e.target.checked)} /> 평일 틱 수집기(g011) 자동 시작 ({nxtOn ? '07:55~19:55 5분마다 확인 - KRX 정규장 + NXT 08:00~20:00' : '08:45~15:35 5분마다 확인 - KRX 정규장만'})
            </label>
            <label className="check">
              <input type="checkbox" checked={form.autoPostclose} onChange={(e) => set('autoPostclose', e.target.checked)} /> 장 마감 작업 자동 실행 (데이터 수집(g001) → 종목 선별(g002) → 감시목록 반영(r004))
            </label>
            <span className="small" style={{ marginLeft: 24 }} title="운용 시간(매매 시간 설정)에 따라 둘 중 하나로 시작합니다">
              시작 시각: 정규장만{' '}
              <input value={form.postcloseTimeRegular} style={{ width: 64 }} onChange={(e) => set('postcloseTimeRegular', e.target.value)} placeholder="15:40" /> · 프리/애프터 포함{' '}
              <input value={form.postcloseTime} style={{ width: 64 }} onChange={(e) => set('postcloseTime', e.target.value)} placeholder="20:05" /> 이후{' '}
              <span className="muted">(지금: {nxtOn ? '프리/애프터 포함' : '정규장만'})</span>
            </span>
            <label className="check">
              <input type="checkbox" checked={form.postcloseEdgeAi} disabled={!form.autoPostclose} onChange={(e) => set('postcloseEdgeAi', e.target.checked)} /> 장 마감 작업에 Edge AI 재학습 포함
            </label>
            <label className="check" title="g002 --notify-email: 선별 종목(본문)과 리포트 파일(첨부) · 이 PC의 ~/.mail/mail_config.json 설정 필요 · 카카오톡으로는 종목코드와 종목명만, 이 PC에 ~/.kakao 로그인 파일이 있을 때만 (없으면 메일만)">
              <input type="checkbox" checked={form.postcloseEmail} disabled={!form.autoPostclose} onChange={(e) => set('postcloseEmail', e.target.checked)} /> 장 마감 작업의 선별 결과를 이메일과 카카오톡으로 전송
            </label>
            <label className="check">
              <input type="checkbox" checked={form.syncWatchlistToPeer} onChange={(e) => set('syncWatchlistToPeer', e.target.checked)} /> 장 마감 작업이 끝나면 새 감시목록을 라즈베리파이로 복사 (예비 실행 대비)
            </label>
            <label className="check">
              <input type="checkbox" checked={form.keepAwake} onChange={(e) => set('keepAwake', e.target.checked)} /> 이 PC의 r003이나 틱 수집기가 실행 중이면 절전 방지 (화면도 켜 둠)
            </label>
          </div>
          <p className="muted small">
            NXT 운용 시 r003은 20:00까지 돌므로 장 마감 작업은 r003이 끝난 뒤 시작합니다. 덮개 닫힘·Windows 업데이트 재부팅은 절전 방지로 막을 수 없으니 전원 설정에서 "덮개를 닫을 때: 아무 것도
            안 함"과 업데이트 사용 시간(장 시간 포함)을 설정하세요.
          </p>
        </>
      )}
      <div className="actions">
        <button disabled={connecting} onClick={() => void onSave()}>저장</button>
        <button disabled={connecting} className="primary" onClick={onConnect}>
          저장 후 연결
        </button>
        <span className="muted">{msg}</span>
      </div>

      <h3>환경 점검 / 설정 가져오기</h3>
      <div className="actions">
        <button disabled={busy || status.conn !== 'connected'} onClick={() => void runDoctor()}>
          두 호스트 환경 비교 (doctor)
        </button>
        <button disabled={!form.host} onClick={() => void importKis()} title="라즈베리파이 ~/KIS/config/kis_devlp.yaml -> %USERPROFILE%\KIS\config">
          KIS 설정 가져오기 (라즈베리파이 → 이 PC)
        </button>
        {busy && <i className="spinner" />}
        <span className="muted small">{kisMsg}</span>
      </div>
      {doc && <DoctorTable a={doc.self} b={doc.peer} aErr={doc.selfErr} bErr={doc.peerErr} aLabel={status.mode === 'local' ? '이 PC' : '라즈베리파이'} bLabel={doc.peerLabel || '다른 호스트'} />}
      {local && (
        <details className="small">
          <summary>이 PC 처음 준비 (한 번만)</summary>
          <ol>
            <li>
              자동 스크립트(권장): Python 3.12 · Git 설치 후{' '}
              <code>powershell -ExecutionPolicy Bypass -File AutoBot\scripts\bootstrap_local.ps1 -Root {form.localRoot || 'D:\\Trading'}</code>
              {' '}또는 위 [로컬 환경 자동 설치 / 보완] 실행 (새 PC 기본 역할은 <code>standby</code>로 생성됨)
            </li>
            <li>Python 3.12 설치 (r003 은 3.12 문법을 씁니다): <code>winget install Python.Python.3.12</code></li>
            <li>
              venv: <code>py -3.12 -m venv {form.localRoot || 'D:\\make_utils\\Trading'}\venv</code> → <code>venv\Scripts\python -m pip install -r {form.localRoot || 'D:\\make_utils\\Trading'}\real_trading_bot\AutoBot\requirements.txt</code>
            </li>
            <li>
              KIS 공식 코드: <code>git clone https://github.com/koreainvestment/open-trading-api {form.localRoot || 'D:\\make_utils\\Trading'}\open-trading-api</code> (라즈베리파이와 같은 커밋인지 환경 비교로 확인)
            </li>
            <li>KIS 설정: 위 [KIS 설정 가져오기] (앱키/시크릿/계좌가 든 kis_devlp.yaml)</li>
            <li>데이터: 선별(g002)은 지난 거래일들의 runtime/data 가 필요합니다 - 첫날은 [데이터 작업] 탭에서 며칠치를 수집하거나 라즈베리파이의 runtime/data 를 복사하세요.</li>
          </ol>
        </details>
      )}
    </section>
  );
}

function DoctorTable({ a, b, aErr, bErr, aLabel, bLabel }: { a?: DoctorReport | null; b?: DoctorReport | null; aErr?: string; bErr?: string; aLabel: string; bLabel: string }) {
  const doctorCols = useColWidths('autoboth.cols.doctorCols', 3);   // [2026-12-08] (user) move / resize columns
  const rows: [string, (d: DoctorReport) => string][] = [
    ['호스트', (d) => `${d.host.hostname} (${d.host.platform})`],
    ['역할', (d) => d.host.role.role + (d.host.role.set ? '' : ' (파일 없음)')],
    ['Python', (d) => d.python],
    ['코드 커밋', (d) => d.code.commit || '-'],
    ['open-trading-api', (d) => (d.open_trading_api.exists ? d.open_trading_api.commit || '(git 아님)' : '없음')],
    ['KIS 설정', (d) => (d.kis_config.devlp_yaml ? '있음' : '없음') + (d.kis_config.token_today ? ' · 오늘 토큰 있음' : '')],
    ...Object.keys({ ...(a?.packages || {}), ...(b?.packages || {}) }).map((k): [string, (d: DoctorReport) => string] => [k, (d) => d.packages[k] || '없음']),
  ];
  const major = (v: string) => v.split('.').slice(0, 2).join('.');
  return (
    <>
      <table {...colTable(doctorCols, 'grid compact')}>
        <ColGroup cols={doctorCols} />
        <thead>
          <ColTr cols={doctorCols} head>
            <th>항목<ColGrip cols={doctorCols} i={0} /></th>
            <th>{aLabel}<ColGrip cols={doctorCols} i={1} /></th>
            <th>{bLabel}<ColGrip cols={doctorCols} i={2} /></th>
          </ColTr>
        </thead>
        <tbody>
          {rows.map(([k, f]) => {
            const va = a ? f(a) : aErr || '-';
            const vb = b ? f(b) : bErr || '-';
            const diff = !!a && !!b && k !== '호스트' && k !== '역할' && k !== 'KIS 설정' && major(va) !== major(vb);
            return (
              <ColTr cols={doctorCols} key={k} className={diff ? 'nohover warn-row' : 'nohover'}>
                <td>{k}</td>
                <td className="mono">{va}</td>
                <td className="mono">{vb}</td>
              </ColTr>
            );
          })}
        </tbody>
      </table>
      {[a, b].map((d, i) =>
        d?.problems?.length ? (
          <p key={i} className="err-text small">
            {i === 0 ? aLabel : bLabel}: {d.problems.join(' / ')}
          </p>
        ) : null,
      )}
      <p className="muted small">노란 줄 = 두 호스트의 버전(앞 두 자리)이 다름. 전략 결과가 같으려면 코드 커밋과 pandas/numpy 버전을 맞추는 것이 좋습니다.</p>
    </>
  );
}

/** [2026-12-09] the three methods of 매매 시간 (the control tab's order) */
const HOURS_METHODS: NxtMethod[] = ['rule', 'edge', 'vwap'];
const HOURS_METHOD_KO: Record<NxtMethod, string> = { rule: '규칙 매매', edge: 'Edge AI 매매', vwap: 'VWAP 매매' };

/** "운용 시간" - 모니터링 시간 (ENABLE_NXT_SESSION). [2026-12-09] 자동매매 시간 is shown only: the control tab's 매매 시간 stores it */
function NxtSection() {
  const connected = useStore((s) => s.status.conn === 'connected');
  const nxt = useStore((s) => s.control.nxt);
  const botRun = useStore((s) => botRunningOf(s.control));
  const running = botRun === true;
  const bumpHistory = useStore((s) => s.bumpHistory);
  const setTab = useStore((s) => s.setTab);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');

  const store = async (call: () => Promise<{ ok: boolean; error?: string; data?: unknown }>) => {
    setBusy(true);
    setMsg('저장 중…');
    const r = await call();
    setBusy(false);
    bumpHistory();
    const rej = Object.values((r.data as { rejected?: Record<string, string> } | null | undefined)?.rejected || {})[0];
    setMsg(r.ok && !rej ? `저장했습니다.${running ? ' r003을 재시작하면 반영됩니다.' : ' 다음 r003 실행부터 적용됩니다.'}` : `실패: ${rej || r.error}`);
  };
  // back to the r001 value = remove the override (no leftover key); otherwise store the override
  const change = (key: string, on: boolean, base: boolean) =>
    store(() => (on === base ? window.api.ctlUnset([key], { quick: true }) : window.api.ctlSet({ [key]: on }, { quick: true }))); // [2026-12-01] NXT is in the quick re-read

  // [2026-12-09] each method's stored 프리 / 정규장 / 애프터 (as the bot uses them - closed common switches count)
  const sessions = nxt ? HOURS_METHODS.map((m) => ({ m, s: methodSessionsOf(nxt, m) })) : [];
  const nxtMethods = sessions.filter(({ s }) => s.pre || s.after);
  const sameAll = sessions.length > 0 && sessions.every(({ s }) => sessionsKo(s) === sessionsKo(sessions[0].s));
  const hoursText = !nxt
    ? '-'
    : sameAll
      ? `세 방식 ${sessionsKo(sessions[0].s)}`
      : sessions.map(({ m, s }) => `${HOURS_METHOD_KO[m]} ${sessionsKo(s)}`).join(' · ');
  const flags: (NxtFlag | undefined)[] = nxt ? [nxt.trade, ...Object.values(nxt.methods || {}), ...Object.values(nxt.pre || {}), ...Object.values(nxt.regular || {})] : [];
  const hoursPending = running && flags.some((f) => f?.pending);

  /** [2026-12-09] 정규장만: the methods' 프리 / 애프터 go off with it (asked first), so no method value hides behind the closed switch */
  const regularOnly = () => {
    if (!nxt?.effective || busy) return;
    if (!nxtMethods.length) return void change(NXT_KEY, false, nxt.base);
    const list = nxtMethods.map(({ m, s }) => `${HOURS_METHOD_KO[m]}: ${sessionsKo(s)}`).join('\n');
    if (
      !window.confirm(
        `모니터링 시간을 정규장만 (09:00~15:30) 으로 바꿉니다.\n\n지금 NXT 시간에도 매매하는 방식:\n${list}\n\n` +
          '이 방식들의 프리 · 애프터도 함께 끕니다 (제어 탭 매매 시간이 정규장만으로 바뀝니다). 당일 청산은 15:20 기준이 됩니다.\n' +
          '다시 NXT 시간에 매매하려면 제어 탭 매매 시간에서 켜세요 (모니터링 시간도 함께 켜집니다).\n\n' +
          `${running ? 'r003 재시작 후부터 적용됩니다.\n\n' : ''}바꿀까요?`,
      )
    )
      return;
    const changes: Record<string, boolean> = { [NXT_KEY]: false };
    if (nxt.trade) changes[NXT_TRADE_KEY] = false;
    for (const m of HOURS_METHODS) {
      if (nxt.methods) changes[NXT_METHOD_KEYS[m]] = false;
      if (nxt.pre) changes[NXT_PRE_KEYS[m]] = false;
    }
    void store(() => window.api.ctlSet(changes, { quick: true }));
  };

  const onOff = (v: boolean | null | undefined) => (v === true ? '켬' : v === false ? '끔' : '-');
  const note = (f: NxtFlag) => (
    <span className="muted small">
      저장값 {onOff(f.effective)}
      {f.has_override ? ` (r001 기본 ${onOff(f.base)}에서 변경)` : ' (r001 기본값)'} · 실행 중 r003 {running ? onOff(f.running) : botRun === null ? '확인 안 됨' : '정지'}
      {f.pending && running && <b className="pill pend">재시작 필요</b>}
    </span>
  );

  return (
    <section>
      <h3>운용 시간</h3>
      {!connected && <p className="muted">서버에 연결되어 있을 때만 바꿀 수 있습니다.{nxt ? ` (마지막으로 읽은 값: ${onOff(nxt.effective)})` : ''}</p>}
      <div className="actions">
        <b style={{ minWidth: 96 }}>모니터링 시간</b>
        <span className="seg" title="r001 ENABLE_NXT_SESSION">
          <button className={nxt && !nxt.effective ? 'on' : ''} disabled={!connected || !nxt || busy} onClick={regularOnly}>
            정규장만 (09:00~15:30)
          </button>
          <button className={nxt?.effective ? 'on' : ''} disabled={!connected || !nxt || busy} onClick={() => nxt && !nxt.effective && void change(NXT_KEY, true, nxt.base)}>
            프리/애프터 포함 (08:00~20:00)
          </button>
        </span>
        {nxt && note(nxt)}
      </div>
      <div className="actions">
        <b style={{ minWidth: 96 }}>자동매매 시간</b>
        <span className="muted small" title="방식별 프리 / 정규장 / 애프터 (r001 *_NXT_PRE_TRADING / *_REGULAR_TRADING / *_NXT_TRADING) - 공통 스위치 ENABLE_NXT_TRADING 은 제어 탭에서 적용할 때 이 값으로 정해집니다">
          {hoursText}
        </span>
        {hoursPending && <b className="pill pend">재시작 필요</b>}
        <button className="mini" onClick={() => setTab('control')} title="제어 탭의 매매 시간 (일괄) 또는 각 매매 방식 카드 (개별) 에서 바꿉니다">
          제어 탭 매매 시간에서 바꾸기
        </button>
      </div>
      <p className="muted small">{msg}</p>
      <ul className="muted small">
        <li>
          <b>모니터링 정규장만</b>: 봇·차트·타임라인 09:00~15:30, 틱 수집기 KRX만, 장 마감 작업(데이터 수집 → 선별 → AI 학습 → r004 반영 → 메일) 15:40. 세 방식 모두
          정규장에서만 매매합니다 - 15:20 신규 진입 마감, 당일 청산이 켜져 있으면 당일 매수분 15:20 시장가 청산. 이쪽으로 바꾸면 방식별 프리 · 애프터도 함께 꺼집니다.
        </li>
        <li>
          <b>모니터링 08:00~20:00</b>: 봇·차트·타임라인·틱 수집기(KRX + NXT)가 NXT 오전 08:00~08:50, 오후 15:30~20:00 도 돕니다. 장 마감 작업 20:05. 어느 방식이
          NXT 시간에 매매할지는 제어 탭의 매매 시간(방식별 프리 / 정규장 / 애프터)이 정합니다.
        </li>
        <li>
          <b>방식의 프리 / 애프터 켬</b>: 그 방식은 NXT 시간에 보유분 매도 · 청산을 합니다. 규칙 매매와 Edge AI 의 실제 신규 매수는 정규장에서만 하고(Edge AI 는 NXT
          시간에 가상 판정 - 모델은 정규장 데이터로 학습된 것), VWAP 은 NXT 종목을 장후 15:35~19:30 에도 삽니다. 당일 청산이 켜져 있으면 NXT 거래 가능 종목은
          19:59:50 에 매수호가보다 3틱 낮은 지정가(NXT는 시장가 없음 - 즉시 체결용)로, NXT 불가 종목은 15:20 시장가로 청산합니다.
        </li>
        <li>
          <b>방식의 프리 / 애프터 끔</b> (모니터링은 08:00~20:00): 그 방식은 NXT 시간에 주문을 전혀 내지 않고 보기만 합니다 - 당일 청산이 켜져 있으면 NXT 가능 종목도
          15:20 에 시장가 청산. 15:20 에 청산되지 않고 남은 보유분은 NXT 시간에 손절도 나가지 않으니 직접 처리해야 합니다.
        </li>
        <li>
          종목 선별(g002)은 어느 설정이든 정규장(09:00~15:30) 데이터만으로 계산합니다. 데이터 수집(g001)은 NXT 가능 종목이면 08:00~20:00, 아니면 정규장만
          받습니다.
        </li>
        <li>
          서버 <code>live_overrides.json</code>에 저장됩니다. r003·틱 수집기는 다시 시작해야 반영되고, 앱 화면과 이 PC의 자동 실행 시각은 모니터링 시간을 바로
          따라갑니다. 장 마감 작업 시각은 "실행 위치 / 자동 실행"에서 바꿉니다.
        </li>
      </ul>
    </section>
  );
}

/** "고급: 전체 설정값" - every editable r001 constant (`schema --all`), collapsed by default. [2026-12-18] each key with its
 *  description (r001 comment), the search also looks in it; "고급: 적응형 청산 엔진" - the r024 engine fields per method (user
 *  2026-12-18). A trade reason double-clicked in 매매 결과 (store settingsFocus) opens the section and scrolls to its setting */
/** [2026-12-18] the last settingsFocus request handled */
let consumedFocus = 0;

function AdvancedValues() {
  const connected = useStore((s) => s.status.conn === 'connected');
  const historyRev = useStore((s) => s.historyRev);
  const focus = useStore((s) => s.settingsFocus);
  const [open, setOpen] = useState(false);
  const [engOpen, setEngOpen] = useState(false);
  const [doc, setDoc] = useState<SchemaDoc | null>(null);
  const [err, setErr] = useState('');
  const [q, setQ] = useState('');
  const [onlyOverride, setOnlyOverride] = useState(false);
  const [rev, setRev] = useState(0);
  /** the key to scroll to once its row is on screen */
  const [want, setWant] = useState<string | null>(null);
  const [engWant, setEngWant] = useState<{ strategy: EngineStrat; field: string; n: number } | null>(null);

  useEffect(() => {
    if (!focus || focus.n <= consumedFocus) return; // a window opened again later does not jump to an old request
    consumedFocus = focus.n;
    const t = focus.target;
    if (t.kind === 'key') {
      setOpen(true);
      setOnlyOverride(false);
      setQ(t.key);
      setWant(t.key);
    } else {
      setEngOpen(true);
      setEngWant({ strategy: t.strategy, field: t.field, n: focus.n });
    }
  }, [focus]);

  const loading = open || engOpen;
  useEffect(() => {
    if (!loading || !connected) return;
    let alive = true;
    // [2026-11-18] the last list (dataCache) is shown while the fresh one loads (each read starts Python on the server)
    const kept = peek<SchemaDoc>('settings:schema');
    if (kept) setDoc(kept);
    setErr(kept ? '최근 목록 표시 중 - 새로 불러오는 중…' : '불러오는 중…');
    void window.api.ctlSchema(true).then((r) => {
      if (!alive) return;
      if (r.ok && r.data) {
        setDoc(put('settings:schema', r.data));
        setErr('');
      } else setErr(`불러오기 실패: ${r.error}`);
    });
    return () => {
      alive = false;
    };
  }, [loading, connected, historyRev, rev]);

  // [2026-12-09] the control tab / 운용 시간 keys are read-only here (their own screens confirm, lock while r003 runs, keep the hours whole)
  const all: EditItem[] = useMemo(
    () =>
      (doc?.keys || []).map((k) => {
        const lock = managedKeyNote(k.key);
        return { ...k, editable: k.editable !== false && !lock, current: k.effective, ...(lock ? { readonlyNote: lock } : {}) };
      }),
    [doc],
  );
  const items = useMemo(() => {
    const words = q.trim().toUpperCase().split(/\s+/).filter(Boolean);
    const exact = all.find((k) => k.key === q.trim());
    if (exact) return [exact];
    return all.filter((k) => (!onlyOverride || k.has_override) && words.every((w) => k.key.includes(w) || (k.doc || '').toUpperCase().includes(w)));
  }, [all, q, onlyOverride]);
  const ed = useValueEditing(all);
  const shown = items.slice(0, 200);

  useEffect(() => {
    if (!want || !open || !shown.some((k) => k.key === want)) return;
    const key = want;
    setWant(null);
    setTimeout(() => {
      focusValueRow(key);
      const row = document.getElementById(`vrow-${key}`);
      row?.classList.add('flash');
      setTimeout(() => row?.classList.remove('flash'), 1600);
    }, 80);
  }, [want, open, shown]);

  const missing = want && doc && !all.some((k) => k.key === want) ? want : '';

  return (
    <>
      <section>
        <details open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
          <summary>
            <h3 className="inline">고급: 전체 설정값 (r001 상수{doc ? ` ${doc.keys.length}개` : ''})</h3>
          </summary>
          {!connected && <p className="muted">서버에 연결되어 있을 때만 볼 수 있습니다.</p>}
          {connected && (
            <>
              <div className="actions">
                <input className="search" placeholder="키 또는 설명 검색 (예: PROFIT LOCK, 손절)" value={q} onChange={(e) => setQ(e.target.value)} />
                <label className="check">
                  <input type="checkbox" checked={onlyOverride} onChange={(e) => setOnlyOverride(e.target.checked)} /> 오버라이드된 키만
                </label>
                <span className="muted small">
                  {items.length}개{items.length > shown.length ? ` 중 ${shown.length}개 표시 - 검색어로 좁히세요` : ''} {err}
                </span>
              </div>
              {missing && <p className="err-text small">{missing}: 이 서버의 설정 목록에 없는 키입니다 (서버 AutoBot 업데이트 필요).</p>}
              {(doc?.errors?.length || 0) > 0 && <p className="err-text small">{doc!.errors!.join(' / ')}</p>}
              <div className="adv-table">
                <ValuesEditor items={shown} ed={ed} disabled={!connected} />
              </div>
              <EditorActions ed={ed} disabled={!connected} />
              <p className="muted small">
                값은 서버 <code>{doc?.overrides_file || 'runtime/config/live_overrides.json'}</code>에 저장되고, r003을 재시작해야 반영됩니다. 매매 방식 · 매매 시간 · 청산 방식 ·
                실제 주문 한도처럼 제어 탭(또는 위 운용 시간)에서 확인 창과 함께 바꾸는 키는 여기서 읽기 전용입니다. 퍼센트 상수(*_PCT)는 비율로
                입력합니다 (0.004 = 0.4%).
              </p>
            </>
          )}
        </details>
      </section>
      <EngineValues
        open={engOpen}
        setOpen={setEngOpen}
        doc={doc}
        connected={connected}
        err={err}
        want={engWant}
        onSaved={() => setRev((n) => n + 1)}
        openKey={(key) => {
          setOpen(true);
          setOnlyOverride(false);
          setQ(key);
          setWant(key);
        }}
      />
    </>
  );
}

type EngineStrat = 'rule' | 'edge' | 'vwap';
const ENGINE_STRATS: EngineStrat[] = ['rule', 'edge', 'vwap'];
const ENGINE_STRAT_KO: Record<EngineStrat, string> = { rule: '규칙 매매', edge: 'Edge AI', vwap: 'VWAP' };

const engineText = (v: unknown) => (v === undefined || v === null ? '' : String(v));

/** "고급: 적응형 청산 엔진" (user 2026-12-18: r001 상수 외의 설정값) - the r024 ExitConfig fields of one method: field name + what it
 *  does + default / effective, a box per field; saved as the method's r001 dict (EXIT_ENGINE_CONFIG / EDGE_ / VWAP_EXIT_ENGINE_CONFIG,
 *  r016 set checks it with r024). An empty box = the default (the field is left out of the dict). Fields an r001 key decides are
 *  read-only here with a link to that key */
function EngineValues({ open, setOpen, doc, connected, err, want, onSaved, openKey }: {
  open: boolean;
  setOpen: (v: boolean) => void;
  doc: SchemaDoc | null;
  connected: boolean;
  err: string;
  want: { strategy: EngineStrat; field: string; n: number } | null;
  onSaved: () => void;
  openKey: (key: string) => void;
}) {
  const bumpHistory = useStore((s) => s.bumpHistory);
  const [strat, setStrat] = useState<EngineStrat>('vwap');
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [msg, setMsg] = useState('');
  const [saving, setSaving] = useState(false);
  const eng = doc?.engine;
  const st = eng?.strategies?.[strat];
  const fields = eng?.fields || [];

  useEffect(() => {
    if (!want) return;
    setStrat(want.strategy);
    setDrafts({});
    setMsg('');
  }, [want]);
  useEffect(() => {
    if (!want || !open || !fields.length || strat !== want.strategy) return;
    const id = setTimeout(() => {
      const row = document.getElementById(`erow-${want.field}`);
      if (!row) return;
      row.scrollIntoView({ block: 'center', behavior: 'smooth' });
      row.classList.add('flash');
      setTimeout(() => row.classList.remove('flash'), 1600);
      const box = row.querySelector<HTMLInputElement | HTMLSelectElement>('input, select');
      if (box && !box.disabled) setTimeout(() => box.focus(), 250);
    }, 80);
    return () => clearTimeout(id);
  }, [want, open, fields.length, strat]);

  const stored = st?.overrides || {};
  const textOf = (f: string) => (f in drafts ? drafts[f] : engineText(stored[f]));
  const parse = (f: (typeof fields)[number], text: string): { ok: true; value?: unknown } | { ok: false; error: string } => {
    const s = text.trim();
    if (!s) return { ok: true };
    if (f.type === 'str') return f.choices && !f.choices.includes(s) ? { ok: false, error: `${f.choices.join(' / ')} 중 하나` } : { ok: true, value: s };
    if (f.type === 'bool') return s === 'true' || s === 'false' ? { ok: true, value: s === 'true' } : { ok: false, error: 'true / false' };
    const n = Number(s);
    if (!Number.isFinite(n) || n < 0) return { ok: false, error: '0 이상의 숫자' };
    if (f.type === 'int' && !Number.isInteger(n)) return { ok: false, error: '정수' };
    return { ok: true, value: n };
  };
  const errors: Record<string, string> = {};
  for (const f of fields) {
    if (!(f.field in drafts)) continue;
    const p = parse(f, drafts[f.field]);
    if (!p.ok) errors[f.field] = p.error;
  }
  const changed = Object.keys(drafts).filter((f) => drafts[f].trim() !== engineText(stored[f]));

  async function save() {
    if (!st || Object.keys(errors).length || !changed.length) return;
    const next: Record<string, unknown> = { ...stored };
    for (const f of fields) {
      if (!(f.field in drafts)) continue;
      const p = parse(f, drafts[f.field]);
      if (p.ok && p.value !== undefined) next[f.field] = p.value;
      else delete next[f.field];
    }
    setSaving(true);
    setMsg('저장 중…');
    const r = Object.keys(next).length ? await window.api.ctlSet({ [st.key]: next }) : await window.api.ctlUnset([st.key]);
    setSaving(false);
    const rej = (r.data as { rejected?: Record<string, string> } | undefined)?.rejected?.[st.key];
    if (!r.ok || rej) {
      setMsg(`저장 실패: ${rej || r.error || '알 수 없는 오류'}`);
      return;
    }
    setDrafts({});
    setMsg(`${st.key} 저장됨 - r003을 재시작해야 반영됩니다.`);
    bumpHistory();
    onSaved();
  }

  const groups: string[] = [];
  for (const f of fields) if (!groups.includes(f.group)) groups.push(f.group);

  return (
    <section>
      <details open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
        <summary>
          <h3 className="inline">고급: 적응형 청산 엔진 (r024 · r001 상수 외 설정값)</h3>
        </summary>
        {!connected && <p className="muted">서버에 연결되어 있을 때만 볼 수 있습니다.</p>}
        {connected && (
          <>
            <div className="actions">
              <div className="seg">
                {ENGINE_STRATS.map((s) => (
                  <button type="button" key={s} className={strat === s ? 'on' : ''} aria-pressed={strat === s} onClick={() => (setStrat(s), setDrafts({}), setMsg(''))}>
                    {ENGINE_STRAT_KO[s]}
                  </button>
                ))}
              </div>
              <span className="muted small">
                저장 키 <code>{st?.key || '-'}</code> {err}
              </span>
            </div>
            {doc && !eng && <p className="err-text small">이 서버는 엔진 설정 목록을 보내지 않습니다 - 서버의 AutoBot 을 업데이트하세요.</p>}
            {(eng?.error || st?.error) && <p className="err-text small">{eng?.error || st?.error}</p>}
            {st && (
              <div className="adv-table">
                <table className="values edit engine">
                  <tbody>
                    {groups.map((g) => (
                      <Fragment key={g}>
                        <tr className="egroup">
                          <td colSpan={3}>{g}</td>
                        </tr>
                        {fields
                          .filter((f) => f.group === g)
                          .map((f) => {
                            const r001Key = st.r001_fields[f.field];
                            const has = f.field in stored;
                            const e = errors[f.field];
                            const isChanged = changed.includes(f.field);
                            return (
                              <Fragment key={f.field}>
                                <tr id={`erow-${f.field}`} className={`${e ? 'verr-row' : ''} ${isChanged ? 'changed' : ''} ${r001Key ? 'readonly' : ''}`}>
                                  <td>
                                    <div className="vk mono">{f.field}</div>
                                    <div className="vdoc">{f.doc}</div>
                                    <div className="vb">
                                      기본 {engineText(f.default)} · 현재 {engineText(st.effective?.[f.field])}
                                      {has && <b> · 저장값 {engineText(stored[f.field])}</b>}
                                      {r001Key && (
                                        <>
                                          {' · '}
                                          <button type="button" className="linklike" onClick={() => openKey(r001Key)} title="고급: 전체 설정값에서 이 키를 엽니다">
                                            {r001Key}
                                          </button>
                                          {' 로 설정'}
                                        </>
                                      )}
                                    </div>
                                  </td>
                                  <td className="vw">
                                    {r001Key ? null : f.choices ? (
                                      <select disabled={!connected || saving} value={textOf(f.field)} onChange={(ev) => setDrafts((d) => ({ ...d, [f.field]: ev.target.value }))}>
                                        <option value="">(기본 {engineText(f.default)})</option>
                                        {f.choices.map((c) => (
                                          <option key={c} value={c}>
                                            {c}
                                          </option>
                                        ))}
                                      </select>
                                    ) : (
                                      <div className="vinput">
                                        <input
                                          className="mono"
                                          spellCheck={false}
                                          disabled={!connected || saving}
                                          placeholder={engineText(f.default)}
                                          inputMode={f.type === 'str' ? 'text' : 'decimal'}
                                          value={textOf(f.field)}
                                          onChange={(ev) => setDrafts((d) => ({ ...d, [f.field]: ev.target.value }))}
                                        />
                                      </div>
                                    )}
                                  </td>
                                  <td className="va">
                                    {!r001Key && (has || f.field in drafts) && (
                                      <button className="mini" disabled={!connected || saving} onClick={() => setDrafts((d) => ({ ...d, [f.field]: '' }))} title="저장값을 지우고 기본값으로">
                                        기본값
                                      </button>
                                    )}
                                  </td>
                                </tr>
                                {e && (
                                  <tr className="verr">
                                    <td colSpan={3}>{e}</td>
                                  </tr>
                                )}
                              </Fragment>
                            );
                          })}
                      </Fragment>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <div className="actions">
              <button className="primary" disabled={!connected || saving || !changed.length || Object.keys(errors).length > 0} onClick={() => void save()}>
                저장{changed.length ? ` (${changed.length})` : ''}
              </button>
              <button disabled={saving || !Object.keys(drafts).length} onClick={() => (setDrafts({}), setMsg(''))}>
                취소
              </button>
              <span className="small">{msg}</span>
            </div>
            <p className="muted small">
              빈 칸 = 엔진 기본값. 저장하면 서버 <code>live_overrides.json</code>의 <code>{st?.key || '*_EXIT_ENGINE_CONFIG'}</code>에 바뀐 필드만 들어가고(r016 이 r024 로
              검사), r003을 재시작해야 반영됩니다. 익절 사다리 · 손절 폭 최소/최대(및 VWAP 시간 청산)는 r001 키(<code>*_ADAPTIVE_*</code>)가 정하므로 링크를 눌러
              전체 설정값에서 바꿉니다. 퍼센트 필드는 % 숫자로 입력합니다 (1.5 = 1.5%).
            </p>
          </>
        )}
      </details>
    </section>
  );
}
