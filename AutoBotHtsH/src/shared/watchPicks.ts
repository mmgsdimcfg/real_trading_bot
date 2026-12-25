// Update log
// - [2026-12-25] type=feat (user dual-basis-swing-20261225 step 7) the fixed "스윙가상" tab = the symbols of the bot's paper swing book
//   (r016 selection.swing_open.book: r042 09:30 picks, newest entry first) - syncSwingPaperTab(); made with the first position, kept
//   while the server sends the book, not a method list (an edit is not saved on the bot and the next change of the book replaces it)
// - [2026-12-24] type=feat (user 2026-12-24: 4개 방식 공통 40종목) an r004 written by the unified composition (header
//   "# target_mode=unified") makes the date tab of the r004 codes (data job 20 + Edge AI 20), not the g002 picks only
// - [2026-12-21] type=feat (user 2026-12-21: "VRM 탭 고정") the fixed "VRM" tab = the VWAP 회복 모멘텀 target list of the bot (r016
//   selection.vrm = r031 include.vrm): always there (made again when deleted), refreshed whenever the bot's list changes; adding a code
//   = include_add, removing = include_remove (not an always-exclude) - syncVrmTab(), SELECTION_METHOD 'sel:VRM'.
//   (user: VRM follows the VWAP list) the tab = the stored VWAP targets + VRM includes - VRM excludes; removing = always-exclude
// - [2026-12-21] type=feat (user: 각 매매 방식의 대상 종목은 관심종목의 각 탭에) Select / EdgeAI / VWAP = the bot's stored target lists
//   (r016 selection.targets, versioned by their codes like VRM: they change with 구성 적용 / the 09:30 re-evaluation); a method without
//   a stored list keeps the scan's selection list as before
// - [2026-12-14] type=feat (user 2026-12-14) "SWING" tab: the g065 swing picks of the last 20 trading days (r016 selection.swing,
//   newest first, one per code - the server keeps the 20-day window), after the VWAP tab; refreshed with every new scan; no
//   selection list of the bot behind it (an edit of the tab is not saved as a method target)
// - [2026-11-19] type=feat (Selection files "<...>YYYYMMDD_picks.txt" in the watchlist folder become watchlist tabs named MMDD (user
//   2026-11-19). A new or changed file (mtime) makes / refreshes its tab; a tab the user deleted is not made again until the file
//   changes; codes are capped at the group limit)
// - [2026-11-23] type=feat (user 2026-11-23: the bot watchlist r004 written by the 종목 선별 -> 감시목록 반영 job becomes a tab named
//   MMDD of the trading day it is for (header "# for_trading_day=YYYYMMDD", e.g. 11/23 data -> 1124) at the front of the watchlist -
//   r004Entry(); mergePicks(..., front) puts a new tab first)
// - [2026-11-30] type=feat (user 2026-11-30: each trading method watches its own symbols) with the scan's selection lists (r016
//   `watchlist get` selection) the date tab shows the g002 picks (not r004, which is now the union of the three methods), and three
//   fixed tabs follow it, replaced at every new scan: "Select" (the g002 picks = the rule trade), "EdgeAI", "VWAP" (g060) -
//   selectionEntries(); PicksEntry.name names a tab that is not a date
// - [2026-11-30] type=feat (user 2026-11-30: a symbol added to / removed from the Select / EdgeAI / VWAP tab is saved as the trading
//   method's always-include / always-exclude on the bot) selectionEdits() / SELECTION_METHOD - the store's setWatch sends them
// - [2026-12-07] type=feat (user 2026-12-07: 오늘 알림 울린 종목 ALARM 탭에 자동으로) syncAlarmTab(): the tab named ALARM (made when
//   missing and there are alerts) holds today's rebound alert symbols, the latest alert first; a new day empties it

export interface PickGroup {
  id: string;
  name: string;
  codes: string[];
  src?: string;
}
export interface PicksEntry {
  file: string;
  date: string;
  mtime: number;
  codes: string[];
  /** [2026-11-30] tab name when it is not the MM/DD of `date` (the Select / EdgeAI / VWAP tabs) */
  name?: string;
  /** [2026-12-14] (Codex 42nd re-review) the version is the list itself (the codes the tab takes, in order), not `mtime` */
  byCodes?: boolean;
  /** [2026-12-14] (Codex 42nd re-review) a new tab goes right after the first existing tab whose src is one of these (in this order of
   *  preference; an entry ending in ':' is a prefix), before the front / end rule */
  after?: string[];
}

/** [2026-11-30] the fixed tabs of the scan's selection: [selection key, tab name] */
export const SELECTION_TABS = [
  ['select', 'Select'],
  ['edge', 'EdgeAI'],
  ['vwap', 'VWAP'],
] as const;
type SelectionDoc = {
  /** null: (Codex 42nd re-review) r004 has no scan date - only the swing list is given */
  scan_date: string | null;
  select: { code: string }[] | null;
  vwap: { code: string }[] | null;
  edge: { code: string }[] | null;
  /** [2026-12-14] g065 swing picks of the last 20 trading days (null: none written yet; missing: older server) */
  swing?: { code: string; name?: string; picked?: string }[] | null;
  /** [2026-12-21] the VWAP 회복 모멘텀 target list ([] = every watched symbol; missing: older server / config not readable) */
  vrm?: { code: string; name?: string }[];
  /** [2026-12-21] the VRM list follows the VWAP list (r031 vrm_follow_vwap) */
  vrm_follow_vwap?: boolean;
  /** [2026-12-21] the stored target lists of the bot per tab (a key missing = no stored list) */
  targets?: { select?: { code: string; name?: string }[]; edge?: { code: string; name?: string }[]; vwap?: { code: string; name?: string }[] };
  mtime: string | null;
} | null | undefined;

/** [2026-12-14] the SWING tab (g065 swing picks, cumulative over 20 trading days) */
export const SWING_TAB = 'SWING';
export const SWING_SRC = 'sel:SWING';

/** [2026-12-14] (Codex 41st / 42nd re-review) the SWING tab is versioned by its own list (PicksEntry.byCodes, not the selection's
 *  mtime): a pick that leaves the 20-day window without a new scan still refreshes the tab. The tab, like every watchlist group, keeps
 *  the newest WATCH_MAX codes (the server list is newest first; the full list stays in r016 `watchlist get` selection.swing).
 *  A new SWING tab goes after the VWAP / EdgeAI / Select tab, else after the date tab */
export const SWING_AFTER = ['sel:VWAP', 'sel:EdgeAI', 'sel:Select', 'r004:'];

/** [2026-12-14] (Codex 43rd re-review) the number 1.1.69_004 stored as the SWING version (a hash of the server's full list): read only
 *  to carry an unchanged list over to the list version without touching the tab (a user edit / deleted tab stays).
 *  (Codex 44th re-review) decided priority: keeping the user's edit / deletion wins - a 32-bit collision with a different list (about
 *  1 in 4 x 10^9, only for a build that ran 2026-12-14 02:00..02:35 KST) keeps the old codes until the server list changes again (the
 *  next scan) */
export function legacySwingHash(codes: string[]): number {
  let h = 5381;
  for (const ch of codes.join(',')) h = ((h * 33) ^ ch.charCodeAt(0)) >>> 0;
  return h + 1;
}

/** [2026-12-21] the fixed VRM tab (VWAP 회복 모멘텀 target list) */
export const VRM_TAB = 'VRM';
export const VRM_SRC = 'sel:VRM';
/** a new VRM tab goes after these (first found), else at the end */
export const VRM_AFTER = [SWING_SRC, 'sel:VWAP', 'sel:EdgeAI', 'sel:Select', 'r004:'];

export type SelectionMethod = 'rule' | 'edge' | 'vwap' | 'vrm';
/** [2026-11-30] trading method of a selection tab (PickGroup.src) - the bot's target lists r001 RULE_ / EDGE_ / VWAP_TARGET_CODES;
 *  [2026-12-21] + VRM_TARGET_CODES */
export const SELECTION_METHOD: Record<string, SelectionMethod> = { 'sel:Select': 'rule', 'sel:EdgeAI': 'edge', 'sel:VWAP': 'vwap', [VRM_SRC]: 'vrm' };

/** [2026-11-30] (user 2026-11-30) what the user added to / removed from the Select / EdgeAI / VWAP tabs between two group lists:
 *  one entry per tab that changed (a tab deleted or created as a whole, renamed or reordered gives nothing) */
export function selectionEdits(prev: PickGroup[], next: PickGroup[]): { method: SelectionMethod; id: string; tab: string; add: string[]; remove: string[] }[] {
  const out: { method: SelectionMethod; id: string; tab: string; add: string[]; remove: string[] }[] = [];
  for (const g of next) {
    const method = g.src ? SELECTION_METHOD[g.src] : undefined;
    if (!method) continue;
    const before = prev.find((p) => p.id === g.id);
    if (!before) continue;
    const was = new Set(before.codes);
    const now = new Set(g.codes);
    const add = g.codes.filter((c) => !was.has(c));
    const remove = before.codes.filter((c) => !now.has(c));
    if (add.length || remove.length) out.push({ method, id: g.id, tab: g.name, add, remove });
  }
  return out;
}

/** [2026-12-01 Codex review] undo exactly these edits in the current tabs (a later edit of the same tab stays): the added codes
 *  leave, the removed ones come back at the end; an unchanged group keeps its identity */
export function undoSelectionEdits<G extends { id: string; codes: string[] }>(groups: G[], bad: { id: string; add: string[]; remove: string[] }[]): G[] {
  return groups.map((g) => {
    const es = bad.filter((e) => e.id === g.id);
    if (!es.length) return g;
    const drop = new Set(es.flatMap((e) => e.add));
    let codes = g.codes.filter((c) => !drop.has(c));
    for (const c of es.flatMap((e) => e.remove)) if (!codes.includes(c)) codes = [...codes, c];
    return codes.length === g.codes.length && codes.every((c, i) => c === g.codes[i]) ? g : { ...g, codes };
  });
}

/** [2026-11-30] the Select / EdgeAI / VWAP tabs (one entry each, the same key every day so the tab is replaced); [] without a selection */
export function selectionEntries(sel: SelectionDoc): PicksEntry[] {
  if (!sel) return [];
  const mtime = sel.mtime ? Date.parse(sel.mtime) || 1 : 1;
  const out: PicksEntry[] = [];
  // [2026-12-14] the cumulative swing list does not depend on the picks (g065 reads the daily bars) - shown whenever the server has one
  // (Codex 41st re-review) versioned by its own codes; null (every swing file left the window) empties the tab, a missing key (an
  // older server) leaves it alone
  const swingCodes = sel.swing === undefined ? null : (sel.swing || []).map((c) => c.code);
  const swing = swingCodes
    ? [{ file: SWING_SRC, date: sel.scan_date ?? '', mtime, codes: swingCodes, name: SWING_TAB, byCodes: true, after: SWING_AFTER }]
    : [];
  // [2026-12-01 Codex review] with a selection (the Select list is there) an EdgeAI / VWAP list the bot does not give (missing,
  // empty, or made from older picks - null) empties its tab instead of leaving the previous scan's symbols in it
  // [2026-12-21] (user) a stored target list wins: the tab shows what the method buys (versioned by its codes)
  const hasSel = !!(sel.scan_date && sel.select && sel.select.length);
  for (const [k, name] of SELECTION_TABS) {
    const t = sel.targets?.[k];
    if (t && t.length) {
      out.push({ file: `sel:${name}`, date: sel.scan_date ?? '', mtime, codes: t.map((c) => c.code), name, byCodes: true });
      continue;
    }
    if (!hasSel) continue;
    const list = sel[k];
    out.push({ file: `sel:${name}`, date: sel.scan_date!, mtime, codes: (list || []).map((c) => c.code), name });
  }
  return [...out, ...swing];
}

/** tab name of a picks file / r004: MM/DD of its date ([2026-11-24] was MMDD) */
export const picksTabName = (date: string) => `${date.slice(4, 6)}/${date.slice(6, 8)}`;

/** [2026-11-24] tabs made from a picks file / r004 under the old MMDD name get the MM/DD name (user tabs are left alone) */
export function renamePickTabs<G extends PickGroup>(groups: G[]): { groups: G[]; changed: boolean } {
  let changed = false;
  const out = groups.map((g) => {
    if (!g.src || !/^\d{4}$/.test(g.name)) return g;
    changed = true;
    return { ...g, name: `${g.name.slice(0, 2)}/${g.name.slice(2)}` };
  });
  return { groups: changed ? out : groups, changed };
}

/** [2026-11-23] key of the r004 tab of a trading day (PickGroup.src / imported) */
export const r004Src = (day: string) => `r004:${day}`;

/** [2026-11-23] r004 (r016 `watchlist get`: header lines + codes) as a picks entry of the trading day it is for; null when the header
 *  has no for_trading_day (an r004 not written by the selection job) or the file is empty */
export function r004Entry(
  doc: { mtime: string | null; header: string[]; codes: { code: string }[]; selection?: SelectionDoc } | null | undefined,
): PicksEntry | null {
  if (!doc || !doc.codes?.length) return null;
  const line = doc.header.find((h) => /^#\s*for_trading_day=/.test(h));
  const day = line ? /for_trading_day=(\d{8})/.exec(line)?.[1] : undefined;
  if (!day) return null;
  const mtime = doc.mtime ? Date.parse(doc.mtime) || 1 : 1;
  // [2026-11-30] with the scan's selection the date tab is the g002 picks (r004 = the three methods' union)
  // [2026-12-24] (user) the unified composition: r004 = the common list of the four methods -> the date tab holds it
  const unified = doc.header.some((h) => /^#\s*target_mode=unified\b/.test(h));
  const sel = doc.selection?.select;
  if (!unified && sel && sel.length) {
    const sm = doc.selection?.mtime ? Date.parse(doc.selection.mtime) || 1 : 1;
    return { file: r004Src(day), date: day, mtime: Math.max(mtime, sm), codes: sel.map((c) => c.code) };
  }
  return { file: r004Src(day), date: day, mtime, codes: doc.codes.map((c) => c.code) };
}

export function mergePicks(
  groups: PickGroup[],
  imported: Record<string, number | string>,
  picks: PicksEntry[],
  newId: () => string,
  max: number,
  /** [2026-11-23] a new tab goes first instead of last */
  front = false,
): { groups: PickGroup[]; imported: Record<string, number | string>; changed: boolean; added: string[] } {
  let out = groups;
  const imp = { ...imported };
  let changed = false;
  const added: string[] = [];
  // (Codex 43rd re-review) an entry placed after another tab goes once every other tab of the same call is made
  const ordered = [...picks.filter((p) => !p.after), ...picks.filter((p) => p.after)];
  for (const p of ordered) {
    const version = p.byCodes ? `codes:${p.codes.slice(0, max).join(',')}` : p.mtime;
    if (imp[p.file] === version) continue;
    // (Codex 43rd re-review) a list version stored as a number by an older build: the same list (1.1.69_004 hash) or the tab already
    // holding it -> only the version is converted
    const old = imp[p.file];
    const tab = out.find((g) => g.src === p.file);
    const listCodes = p.codes.slice(0, max);
    if (p.byCodes && typeof old === 'number' && (old === legacySwingHash(p.codes) || (tab && tab.codes.length === listCodes.length && tab.codes.every((c, i) => c === listCodes[i])))) {
      imp[p.file] = version;
      changed = true;
      continue;
    }
    imp[p.file] = version;
    changed = true;
    if (!p.codes.length) {
      // [2026-12-01] a selection tab (sel:) the new scan has no list for is emptied (kept, so the user can still fill it)
      if (p.file.startsWith('sel:')) out = out.map((g) => (g.src === p.file && g.codes.length ? { ...g, codes: [] } : g));
      continue;
    }
    const codes = p.codes.slice(0, max);
    const name = p.name ?? picksTabName(p.date);
    // the tab made from this file before (else one with the same MMDD name that no other file owns)
    const at = out.findIndex((g) => g.src === p.file) >= 0 ? out.findIndex((g) => g.src === p.file) : out.findIndex((g) => g.name === name && !g.src);
    if (at >= 0) out = out.map((g, i) => (i === at ? { ...g, codes, src: p.file } : g));
    else {
      const g = { id: newId(), name, codes, src: p.file };
      const match = (src: string | undefined, a: string) => !!src && (a.endsWith(':') ? src.startsWith(a) : src === a);
      const prev = (p.after || []).map((a) => out.findIndex((x) => match(x.src, a))).find((i) => i >= 0);
      if (prev !== undefined) out = [...out.slice(0, prev + 1), g, ...out.slice(prev + 1)];
      else out = front ? [g, ...out] : [...out, g];
      added.push(name);
    }
  }
  return { groups: out, imported: imp, changed, added };
}

/** [2026-12-21] (user: "VRM 탭 고정") the VRM tab = the bot's VWAP 회복 모멘텀 list (`list`, r016 selection.vrm). The tab is always
 *  there: made (after SWING / VWAP / EdgeAI / Select / the date tab, else last) when missing - also after the user deleted it - and its
 *  codes follow the bot's list whenever that list changes (versioned in `imported` by its codes, so a tab edit the user did not save on
 *  the bot stays until the bot's list changes). `list` undefined (an older server, a config the bot cannot read): nothing changes */
export function syncVrmTab<G extends PickGroup>(
  groups: G[],
  imported: Record<string, number | string>,
  list: { code: string }[] | undefined,
  newId: () => string,
  max: number,
): { groups: G[]; imported: Record<string, number | string>; changed: boolean } {
  if (!Array.isArray(list)) return { groups, imported, changed: false };
  const codes = list.map((c) => c.code).slice(0, max);
  const version = `codes:${codes.join(',')}`;
  const at = groups.findIndex((g) => g.src === VRM_SRC);
  if (at < 0) {
    const g = { id: newId(), name: VRM_TAB, codes, src: VRM_SRC } as G;
    const match = (src: string | undefined, a: string) => !!src && (a.endsWith(':') ? src.startsWith(a) : src === a);
    const prev = VRM_AFTER.map((a) => groups.findIndex((x) => match(x.src, a))).find((i) => i >= 0);
    const out = prev !== undefined ? [...groups.slice(0, prev + 1), g, ...groups.slice(prev + 1)] : [...groups, g];
    return { groups: out, imported: { ...imported, [VRM_SRC]: version }, changed: true };
  }
  if (imported[VRM_SRC] === version) return { groups, imported, changed: false };
  const tab = groups[at];
  const same = tab.codes.length === codes.length && tab.codes.every((c, i) => c === codes[i]);
  return {
    groups: same ? groups : groups.map((x, i) => (i === at ? { ...x, codes } : x)),
    imported: { ...imported, [VRM_SRC]: version },
    changed: true,
  };
}

/** [2026-12-25] the fixed paper swing book tab (r042 positions, server order = newest entry first) */
export const SWING_PAPER_TAB = '스윙가상';
export const SWING_PAPER_SRC = 'swing:paper';
/** a new 스윙가상 tab goes after these (first found), else at the end */
export const SWING_PAPER_AFTER = [VRM_SRC, SWING_SRC, 'sel:VWAP', 'sel:EdgeAI', 'sel:Select', 'r004:'];

export function syncSwingPaperTab<G extends PickGroup>(
  groups: G[],
  imported: Record<string, number | string>,
  book: { code?: string | null }[] | undefined,
  newId: () => string,
  max: number,
): { groups: G[]; imported: Record<string, number | string>; changed: boolean } {
  if (!Array.isArray(book)) return { groups, imported, changed: false }; // older server / book not readable: keep the tab
  const codes = [...new Set(book.map((p) => p?.code).filter((c): c is string => typeof c === 'string' && /^[0-9A-Z]{6}$/.test(c)))].slice(0, max);
  const version = `codes:${codes.join(',')}`;
  const at = groups.findIndex((g) => g.src === SWING_PAPER_SRC);
  if (at < 0) {
    if (!codes.length) return { groups, imported, changed: false }; // no tab before the first paper buy
    const g = { id: newId(), name: SWING_PAPER_TAB, codes, src: SWING_PAPER_SRC } as G;
    const match = (src: string | undefined, a: string) => !!src && (a.endsWith(':') ? src.startsWith(a) : src === a);
    const prev = SWING_PAPER_AFTER.map((a) => groups.findIndex((x) => match(x.src, a))).find((i) => i >= 0);
    const out = prev !== undefined ? [...groups.slice(0, prev + 1), g, ...groups.slice(prev + 1)] : [...groups, g];
    return { groups: out, imported: { ...imported, [SWING_PAPER_SRC]: version }, changed: true };
  }
  if (imported[SWING_PAPER_SRC] === version) return { groups, imported, changed: false };
  const tab = groups[at];
  const same = tab.codes.length === codes.length && tab.codes.every((c, i) => c === codes[i]);
  return {
    groups: same ? groups : groups.map((x, i) => (i === at ? { ...x, codes } : x)),
    imported: { ...imported, [SWING_PAPER_SRC]: version },
    changed: true,
  };
}

/** [2026-12-07] key of the ALARM tab (PickGroup.src) - today's rebound alert symbols */
export const ALARM_SRC = 'alarm:today';
export const ALARM_TAB = 'ALARM';

/** [2026-12-07] (user 2026-12-07) the ALARM tab = `codes` (today's alerted symbols, in order): the tab that holds ALARM_SRC, else a
 *  user tab named ALARM (taken over), else a new one at the end - only when there is something to show */
export function syncAlarmTab<G extends PickGroup>(groups: G[], codes: string[], newId: () => string, max: number): { groups: G[]; changed: boolean } {
  const want = codes.slice(0, max);
  let at = groups.findIndex((g) => g.src === ALARM_SRC);
  if (at < 0) at = groups.findIndex((g) => !g.src && g.name.trim().toUpperCase() === ALARM_TAB);
  if (at < 0) {
    if (!want.length) return { groups, changed: false };
    return { groups: [...groups, { id: newId(), name: ALARM_TAB, codes: want, src: ALARM_SRC } as G], changed: true };
  }
  const g = groups[at];
  if (g.src === ALARM_SRC && g.codes.length === want.length && g.codes.every((c, i) => c === want[i])) return { groups, changed: false };
  return { groups: groups.map((x, i) => (i === at ? { ...x, codes: want, src: ALARM_SRC } : x)), changed: true };
}
