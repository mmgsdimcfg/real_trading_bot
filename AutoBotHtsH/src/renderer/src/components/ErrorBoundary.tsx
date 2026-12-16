import React from 'react';

interface State {
  error: Error | null;
}

/** Top-level fallback UI so a renderer exception never leaves a blank unclosable frameless window. */
export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error('[ErrorBoundary]', error, info.componentStack);
  }

  render(): React.ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;
    const closeWindow = () => {
      (window as { winCtl?: { close?: () => void } }).winCtl?.close?.();
    };
    return (
      <div
        style={{
          minHeight: '100vh',
          display: 'flex',
          flexDirection: 'column',
          background: 'var(--bg, #1b1b1b)',
          color: 'var(--fg, #e6e6e6)',
          fontFamily: 'system-ui, sans-serif',
        }}
      >
        <div
          style={{
            height: 34,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: '0 12px',
            borderBottom: '1px solid var(--border, #333)',
            WebkitAppRegion: 'drag',
          } as React.CSSProperties}
        >
          <span style={{ fontSize: 12, fontWeight: 600 }}>화면 오류 복구</span>
          <button
            type="button"
            onClick={closeWindow}
            style={{ WebkitAppRegion: 'no-drag' } as React.CSSProperties}
          >
            창 닫기
          </button>
        </div>
        <div style={{ padding: 20, maxWidth: 760 }}>
          <h3 style={{ margin: '0 0 8px' }}>화면 렌더링 중 오류가 발생했습니다</h3>
          <p style={{ margin: '0 0 12px', fontSize: 13 }}>{error.message || String(error)}</p>
          <div style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
            <button type="button" className="primary" onClick={() => window.location.reload()}>
              다시 불러오기
            </button>
            <button type="button" onClick={closeWindow}>
              창 닫기
            </button>
          </div>
          {error.stack && (
            <pre
              style={{
                padding: 12,
                borderRadius: 6,
                background: 'rgba(128,128,128,0.12)',
                overflow: 'auto',
                maxHeight: 260,
                fontSize: 11,
                whiteSpace: 'pre-wrap',
              }}
            >
              {error.stack}
            </pre>
          )}
        </div>
      </div>
    );
  }
}
