import { useEffect, useState } from 'react';
import { vwapTrailStatus, type VwapTrailResponse } from '../../../shared/vwapTrail';
import { PAPER_EXIT_KO } from '../../../bot/shared/paper';

const fmt = (x: number | undefined, decimals = 1) => x === undefined ? '—' : x.toLocaleString('ko-KR', { maximumFractionDigits: decimals });
const time = (x?: string) => x ? x.slice(11, 19) : '—';
const today = () => new Date(Date.now() + 9 * 3600000).toISOString().slice(0, 10).replaceAll('-', '');

export function VwapTrailPanel({ day, code }: { day: string; code: string }) {
  const [result, setResult] = useState<VwapTrailResponse>();
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      try {
        const response = await window.hts.reboundVwapTrail(day, code);
        if (alive) setResult(response);
      } catch {
        if (alive) setResult({ ok: false, position: null, error: 'VWAP 가상매매 장부를 불러올 수 없습니다.' });
      }
      if (alive && day === today()) timer = setTimeout(() => void load(), 15000);
    };
    void load();
    return () => { alive = false; clearTimeout(timer); };
  }, [day, code]);
  return <VwapTrailDetails result={result} />;
}

export function VwapTrailDetails({ result }: { result?: VwapTrailResponse }) {
  const pos = result?.position ?? null;
  const check = pos?.check;
  const state = result ? vwapTrailStatus(pos) : '불러오는 중';
  const target = pos?.entry === undefined ? undefined : pos.entry * 1.02;
  const gain = check?.peak === undefined || !pos?.entry ? undefined : (check.peak / pos.entry - 1) * 100;
  const checks = [
    { label: 'MA5 하향 돌파', ok: check?.ma5Ok, note: `직전 종가/MA5 ${fmt(check?.prevClose)}/${fmt(check?.prevMa5)} · 현재 ${fmt(check?.close)}/${fmt(check?.ma5)}` },
    { label: 'MACD 히스토그램 감소', ok: check?.macdOk, note: (check?.hist ?? [undefined, undefined, undefined]).map((v) => fmt(v, 2)).join(' → ') },
    { label: 'OBV 저점 이탈', ok: check?.obvOk, note: `현재 ${fmt(check?.obv)} · 직전 5봉 최저 ${fmt(check?.obvLow)}` },
  ];
  const waiting = checks.filter((c) => !c.ok).map((c) => c.label).join(' · ');
  const reason = !result ? undefined : !result.ok ? result.error : !pos ? '선택 날짜의 VWAP 가상 매수 기록이 없습니다.'
    : pos.excluded ? 'NXT로 분류된 가상 보유입니다.'
    : pos.carried && !pos.exit ? '이월된 보유입니다.'
    : !check ? '저장된 완료 봉 판정이 없습니다.'
    : !check.ready && !pos.exit ? '지표 계산에 필요한 완료 봉이 부족합니다.'
    : undefined;
  const exit = state === '적용 대상 아님' ? undefined : pos?.exit;
  return (
    <section aria-label="트레일링 청산 판단">
      <h4>트레일링 청산 판단</h4>
      <p><b>{state}</b>{pos && <span className="muted"> · 같은 날짜의 최근 VWAP 가상 매수 {time(pos.entryAt)}</span>}
        {check?.bar && <span className="muted"> · 판단 봉 {time(check.bar)}</span>}</p>
      {reason && <p className="muted">{reason}</p>}
      <ul>
        <li className={check?.activatedAt ? 'ok' : 'no'}>
          <b>{check?.activatedAt ? '✓' : '·'}</b> +2% 활성화{' '}
          <span className="muted">매수가 {fmt(pos?.entry)} · 기준가 {fmt(target)} · 최고가 {fmt(check?.peak)} · 최고 수익률 {gain === undefined ? '—' : `${fmt(gain, 2)}%`} · 최초 활성 {time(check?.activatedAt)}</span>
        </li>
        {checks.map(({ label, ok, note }) => <li className={ok ? 'ok' : 'no'} key={label}>
          <b>{ok ? '✓' : '·'}</b> {label} <span className="muted">{note}</span>
        </li>)}
        {/* [2026-12-14] (user) the label is not in the 14px ✓ column (it wrapped one letter per line) */}
        <li className="final"><span className="final-label">최종 판단</span> {check?.ready ? `${checks.filter((c) => c.ok).length}/3` : '—'}
          {exit ? ` · ${exit.reason ? (PAPER_EXIT_KO[exit.reason] ?? exit.reason) : '청산'} · 신호 ${time(check?.signalAt)} · 가상 체결 ${time(exit.at)} / ${fmt(exit.price)}원`
            : check?.signalAt ? ` · 신호 ${time(check.signalAt)} · 가상 체결 대기`
            : state === '대기' ? ' · +2% 도달 대기'
            : state === '활성' ? (waiting ? ` · 대기 조건 ${waiting}` : ' · 기존 청산 조건 확인 중') : ''}
        </li>
      </ul>
    </section>
  );
}
