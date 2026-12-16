from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'live_trading'))
from r036_rule_tick_priority import RuleTickPriority


class RulePriorityTests(unittest.TestCase):
    now = datetime(2026, 12, 14, 10)

    @staticmethod
    def probe(code, now):
        return SimpleNamespace(ok=code in 'DE')

    def test_preserves_holds_non_targets_and_once_per_turn(self):
        queue = deque('ABCDE')
        priority = RuleTickPriority(15)
        priority.promote(queue, self.now, set('ACDE'), lambda code: code == 'C', self.probe)
        self.assertEqual(''.join(queue), 'DBCEA')

    def test_no_probes_when_disabled_or_blocked(self):
        for seconds, targets, blocked in [(0, 'AD', False), (1, 'AD', False), (15, '', False),
                                          (30, 'D', False), (15, 'AD', True)]:
            queue = deque('AD')
            RuleTickPriority(seconds).promote(queue, self.now, targets, lambda _: blocked,
                                              lambda *_: self.fail('unexpected probe'))
            self.assertEqual(''.join(queue), 'AD')

    def test_clock_between_turns(self):
        priority = RuleTickPriority(30)
        for delta, order in [(0, 'DA'), (29, 'AD'), (30, 'DA')]:
            queue = deque('AD')
            priority.promote(queue, self.now + timedelta(seconds=delta), 'AD', lambda _: False, self.probe)
            self.assertEqual(''.join(queue), order)

    def test_feed_error_never_partially_reorders(self):
        def fail(code, now):
            if code == 'E':
                raise OSError()
            return self.probe(code, now)

        queue = deque('ADE')
        with self.assertRaises(OSError):
            RuleTickPriority(15).promote(queue, self.now, 'ADE', lambda _: False, fail)
        self.assertEqual(''.join(queue), 'ADE')

