/*
 * Update log
 * - [2026-12-29] type=feat owner=claude - NXT tick files (ticks/<date>/nxt/<code>.csv): their found rows are in live_fill/nxt/
 * - [2026-12-29] type=feat owner=claude - (user: holes of today's tick chart filled when it is looked at) FillMerge: the rows AutoBot
 *   g075 --live found for the holes of a tick file (ticks/<date>/live_fill/<code>.csv, missing executions only) put between the
 *   lines of the collected file while that file is read forward, in the order of the day's accumulated volume (acml_vol).
 */

/** path of the rows found for a tick file during the day */
export const liveFillPath = (path: string): string => path.replace(/\/((?:nxt\/)?[^/]+)$/, '/live_fill/$1');

export class FillMerge {
  private rows: { a: number; line: string }[] = [];
  private i = 0;
  private iA: number;
  /** highest accumulated volume handed out */
  private last = 0;
  /** tail(): the last collected execution before it, the found ones it handed out */
  private tailFrom = 0;
  private tailed = new Set<number>();
  /** the collector wrote an execution that belongs before found rows already handed out: read the file again from its start */
  conflict = false;
  /** executed volume missing in what was handed out so far */
  missing = 0;
  private iQ: number;

  constructor(
    text: string,
    /** the header line of the collected file: other columns = the rows are not used */
    header: string,
  ) {
    const cols = header.trim().split(',');
    this.iA = cols.indexOf('acml_vol');
    this.iQ = cols.indexOf('cntg_vol');
    const nl = text.lastIndexOf('\n');
    const lines = (nl < 0 ? '' : text.slice(0, nl)).split('\n').map((l) => (l.endsWith('\r') ? l.slice(0, -1) : l));
    if (this.iA < 0 || lines[0].replace(/^\uFEFF/, '').trim() !== header.replace(/^\uFEFF/, '').trim()) return;
    for (const line of lines.slice(1)) {
      const f = line.split(',');
      const a = Number(f[this.iA]);
      if (f.length === cols.length && a > 0) this.rows.push({ a, line });
    }
    this.rows.sort((x, y) => x.a - y.a);
  }

  /** collected lines (header not among them) -> the same with the found rows before the first later execution */
  push(lines: string[]): string[] {
    if (this.iA < 0) return lines;
    const out: string[] = [];
    for (const line of lines) {
      const f = line.split(',');
      const a = Number(f[this.iA]);
      if (!(a > 0)) {
        out.push(line);
        continue;
      }
      while (this.i < this.rows.length && this.rows[this.i].a <= a) {
        const r = this.rows[this.i++];
        if (r.a < a && r.a > this.last) {
          this.count(r.a, r.line.split(','));
          out.push(r.line);
        }
      }
      if (a <= this.last) {
        // a duplicate / late print goes on (the readers skip it as before); one handed out by tail() is dropped
        if (this.tailed.has(a)) continue;
        if (this.tailed.size && a > this.tailFrom) this.conflict = true;
        out.push(line);
        continue;
      }
      this.count(a, f);
      out.push(line);
    }
    return out;
  }

  private count(a: number, f: string[]): void {
    const q = Number(f[this.iQ]);
    if (q > 0) this.missing += Math.max(0, a - this.last - q);
    this.last = a;
  }

  /** every collected line so far was pushed: the rows found after the last of them (the collector is down) */
  tail(): string[] {
    const out = this.rows.slice(this.i).filter((r) => r.a > this.last);
    this.i = this.rows.length;
    if (out.length) this.tailFrom = this.last;
    for (const r of out) {
      this.tailed.add(r.a);
      this.count(r.a, r.line.split(','));
    }
    return out.map((r) => r.line);
  }
}
