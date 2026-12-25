// (Codex VRM live review 27 / 52) one VRM / VWAP switch write at a time: the VRM board / detail cards and the VWAP switches of the
// method board share it - a confirm is never built from the other method's setting while that one is being written (the write's
// ctl:set resolves after the control state was read again, so the next confirm sees the new values).
import { useSyncExternalStore } from 'react';

let writing = false;
const subs = new Set<() => void>();
const setWriting = (v: boolean) => {
  writing = v;
  subs.forEach((f) => f());
};
export function methodWriteBusy(): boolean {
  return writing;
}
/** runs write under the lock; false = another write holds it (nothing run). The lock is freed when write settles. */
export async function runMethodWrite(write: () => Promise<void>): Promise<boolean> {
  if (writing) return false;
  setWriting(true);
  try {
    await write();
    return true;
  } finally {
    setWriting(false);
  }
}
const subscribe = (f: () => void) => {
  subs.add(f);
  return () => subs.delete(f);
};
/** the lock as React state (cards disable their switches while it is held) */
export function useMethodWriteBusy(): boolean {
  return useSyncExternalStore(subscribe, methodWriteBusy);
}
