/*
 * Update log
 * - [2026-12-12] type=feat - Built-in and custom MDI workspace layout presets (#8)
 */

export interface PresetWin {
  type: string;
  x: number;
  y: number;
  w: number;
  h: number;
  link?: number;
  min?: boolean;
  max?: boolean;
}

export interface LayoutPreset {
  id: string;
  name: string;
  builtIn?: boolean;
  wins: PresetWin[];
}

export const PRESET_MAX = 8;

export function builtInPresets(area: { w: number; h: number }): LayoutPreset[] {
  const AW = area.w > 300 ? area.w : 1440;
  const AH = area.h > 240 ? area.h : 820;
  const leftW = Math.round(AW * 0.56);
  const rightW = AW - leftW;
  const chartH = Math.round(AH * 0.62);
  const watchH = AH - chartH;
  const quoteH = Math.round(AH * 0.48);
  const orderH = AH - quoteH;
  const halfW = Math.round(AW * 0.5);
  const halfH = Math.round(AH * 0.5);
  const topBotH = Math.round(AH * 0.58);

  return [
    {
      id: 'builtin:trade',
      name: '매매 기본',
      builtIn: true,
      wins: [
        { type: 'chart', x: 0, y: 0, w: leftW, h: chartH, link: 1 },
        { type: 'watch', x: 0, y: chartH, w: leftW, h: watchH, link: 1 },
        { type: 'quote', x: leftW, y: 0, w: rightW, h: quoteH, link: 1 },
        { type: 'order', x: leftW, y: quoteH, w: rightW, h: orderH, link: 1 },
      ],
    },
    {
      id: 'builtin:analysis',
      name: '차트 · 현재가 분석',
      builtIn: true,
      wins: [
        { type: 'chart', x: 0, y: 0, w: Math.round(AW * 0.62), h: AH, link: 1 },
        { type: 'quote', x: Math.round(AW * 0.62), y: 0, w: AW - Math.round(AW * 0.62), h: Math.round(AH * 0.56), link: 1 },
        { type: 'watch', x: Math.round(AW * 0.62), y: Math.round(AH * 0.56), w: AW - Math.round(AW * 0.62), h: AH - Math.round(AH * 0.56), link: 1 },
      ],
    },
    {
      id: 'builtin:bot',
      name: '봇 모니터링',
      builtIn: true,
      wins: [
        { type: 'bot-control', x: 0, y: 0, w: halfW, h: topBotH },
        { type: 'bot-positions', x: halfW, y: 0, w: AW - halfW, h: halfH },
        { type: 'bot-trades', x: halfW, y: halfH, w: AW - halfW, h: AH - halfH },
        { type: 'bot-paper', x: 0, y: topBotH, w: halfW, h: AH - topBotH },
      ],
    },
  ];
}

export function normalizeCustomPresets(raw: unknown): LayoutPreset[] {
  if (!Array.isArray(raw)) return [];
  const out: LayoutPreset[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const r = item as Record<string, unknown>;
    const id = String(r.id || '').trim();
    const name = String(r.name || '').trim().slice(0, 32);
    if (!id || !name || !Array.isArray(r.wins)) continue;
    const wins: PresetWin[] = [];
    for (const w of r.wins) {
      if (!w || typeof w !== 'object') continue;
      const wr = w as Record<string, unknown>;
      const type = String(wr.type || '').trim();
      if (!type) continue;
      wins.push({
        type,
        x: Math.round(Number(wr.x) || 0),
        y: Math.round(Number(wr.y) || 0),
        w: Math.max(260, Math.round(Number(wr.w) || 640)),
        h: Math.max(160, Math.round(Number(wr.h) || 480)),
        ...(Number.isInteger(wr.link) ? { link: Number(wr.link) } : {}),
        ...(wr.min ? { min: true } : {}),
        ...(wr.max ? { max: true } : {}),
      });
    }
    if (!wins.length) continue;
    out.push({ id, name, wins });
    if (out.length >= PRESET_MAX) break;
  }
  return out;
}
