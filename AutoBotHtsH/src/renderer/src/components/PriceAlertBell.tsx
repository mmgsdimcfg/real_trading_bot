/*
 * Update log
 * - [2026-12-12] type=feat - Target price alert bell button & FloatPop manager (#7)
 */

import { useEffect, useState } from 'react';
import { useOutsideClose } from '../hooks';
import { FloatPop } from './FloatPop';
import { fmtInt } from '../lib';
import type { PriceAlertDir, PriceAlertRule } from '../../../shared/priceAlerts';

const digits = (s: string) => s.replace(/[^\d]/g, '');

export function PriceAlertBell({ code, name, price }: { code: string; name: string; price?: number }) {
  const [open, setOpen] = useState(false);
  const [rules, setRules] = useState<PriceAlertRule[]>([]);
  const [dir, setDir] = useState<PriceAlertDir>('above');
  const [target, setTarget] = useState('');
  const [err, setErr] = useState('');
  const ref = useOutsideClose<HTMLSpanElement>(open, () => setOpen(false));

  useEffect(() => {
    if (!window.hts?.priceAlertList) return;
    let alive = true;
    void window.hts.priceAlertList().then((r) => alive && setRules(r)).catch(() => undefined);
    const off = window.hts.onPriceAlertUpdated?.((r) => setRules(r));
    return () => {
      alive = false;
      off?.();
    };
  }, []);

  useEffect(() => {
    if (open && price && price > 0 && !target) {
      setTarget(String(price));
    }
  }, [open, price, target]);

  const symRules = rules.filter((r) => r.code === code);
  const hasActive = symRules.some((r) => r.enabled && !r.triggeredAt);
  const otherActiveCount = rules.filter((r) => r.code !== code && r.enabled && !r.triggeredAt).length;

  const add = async () => {
    const val = Number(digits(target));
    if (!(val > 0)) {
      setErr('목표가를 입력하세요.');
      return;
    }
    setErr('');
    try {
      const next = await window.hts.priceAlertAdd({ code, name, dir, target: val });
      setRules(next);
      setTarget('');
    } catch (e) {
      setErr((e as Error).message || '추가 실패');
    }
  };

  return (
    <span className="dropdown" ref={ref}>
      <button
        type="button"
        className={`mini star ${hasActive ? 'in' : ''}`}
        title="목표가 알림 (설정 가격 도달 시 팝업/카카오 알림 — 자동 주문 없음)"
        onClick={() => setOpen(!open)}
      >
        🔔
      </button>
      {open && (
        <FloatPop className="dd-menu" style={{ minWidth: 268, padding: 10 }} onMouseDown={(e) => e.stopPropagation()}>
          <div style={{ fontWeight: 700, marginBottom: 6 }}>
            목표가 알림 · {name || code}
          </div>
          <div style={{ display: 'flex', gap: 4, alignItems: 'center', marginBottom: 6 }}>
            <span className="seg">
              <button type="button" className={dir === 'above' ? 'on' : ''} onClick={() => setDir('above')}>
                이상 (≥)
              </button>
              <button type="button" className={dir === 'below' ? 'on' : ''} onClick={() => setDir('below')}>
                이하 (≤)
              </button>
            </span>
            <input
              type="text"
              inputMode="numeric"
              value={target ? Number(target).toLocaleString('ko-KR') : ''}
              placeholder={price ? fmtInt(price) : '목표가'}
              onChange={(e) => setTarget(digits(e.target.value))}
              onKeyDown={(e) => e.key === 'Enter' && void add()}
              style={{ width: 92, textAlign: 'right' }}
            />
            <button type="button" className="mini primary" onClick={() => void add()}>
              추가
            </button>
          </div>
          {err && <p className="down small" style={{ margin: '0 0 6px' }}>{err}</p>}
          {symRules.length ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 160, overflowY: 'auto' }}>
              {symRules.map((r) => (
                <div key={r.id} style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, fontSize: 12 }}>
                  <label className="check" style={{ gap: 4 }}>
                    <input
                      type="checkbox"
                      checked={r.enabled}
                      onChange={(e) => void window.hts.priceAlertToggle(r.id, e.target.checked).then(setRules)}
                    />
                    <span>
                      {fmtInt(r.target)}원 {r.dir === 'above' ? '이상' : '이하'}
                    </span>
                    {r.triggeredAt ? <small className="muted">(도달)</small> : null}
                  </label>
                  <button
                    type="button"
                    className="mini"
                    title="삭제"
                    onClick={() => void window.hts.priceAlertRemove(r.id).then(setRules)}
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <p className="muted small" style={{ margin: 0 }}>이 종목에 등록된 알림이 없습니다.</p>
          )}
          <p className="muted small" style={{ margin: '6px 0 0' }}>
            알림 전용 (자동 주문 없음){otherActiveCount > 0 ? ` · 다른 종목 활성 ${otherActiveCount}건` : ''}
          </p>
        </FloatPop>
      )}
    </span>
  );
}
