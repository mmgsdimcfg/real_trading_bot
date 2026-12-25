/*
 * Update log
 * - [2026-12-25] type=test - (dual-basis step 3, agy7 P1) PriceService reads the 1-minute Edge AI book (edge_only_1m_<date>.jsonl /
 *   edge_only_1m_status_<date>.json): the prefix check allows digits, and still refuses path characters
 */

import { describe, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { getPath: () => '.' }, dialog: {}, ipcMain: { handle: () => undefined, on: () => undefined } }));

import { PriceService } from '../../src/bot/main/prices';
import type { FileHost } from '../../src/bot/main/host';

const files: Record<string, string> = {
  '/root/runtime/data/live_runtime/edge_only_1m_20261228.jsonl': '{"type":"ENTRY"}\n',
  '/root/runtime/data/live_runtime/edge_only_1m_status_20261228.json': '{"symbols":[]}',
};
const host: FileHost = {
  kind: 'local',
  connected: true,
  readdir: async () => [],
  stat: async (p) => (p in files ? { size: Buffer.byteLength(files[p]), mtime: 0 } : null),
  readRange: async (p, s, e) => Buffer.from(files[p] || '').subarray(s, e),
  listPrefix: async () => [],
};

describe('PriceService: the 1-minute Edge AI book', () => {
  it('reads edge_only_1m log and status', async () => {
    const svc = new PriceService(host, () => '/root');
    expect(await svc.paperLog('20261228', 'edge_only_1m')).toBe('{"type":"ENTRY"}\n');
    expect(await svc.paperStatus('20261228', 'edge_only_1m')).toBe('{"symbols":[]}');
  });

  it('still refuses a prefix with path characters', async () => {
    const svc = new PriceService(host, () => '/root');
    expect(await svc.paperLog('20261228', '../edge_only_1m')).toBeNull();
    expect(await svc.paperStatus('20261228', 'edge-only')).toBeNull();
  });
});
