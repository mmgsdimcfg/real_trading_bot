"""Local tick screening for the normal rule scan. Never creates a new visit."""
from datetime import timedelta


class RuleTickPriority:
    def __init__(self, seconds):
        self.enabled = seconds in (15, 30)
        self.delay = timedelta(seconds=seconds if self.enabled else 0)
        self.next_at = None

    def promote(self, queue, now, targets, blocked, evaluate):
        """Preserve every non-rule/held slot and the relative order of non-signals."""
        if not self.enabled or not targets or not queue or (self.next_at and now < self.next_at):
            return
        if queue[0] not in targets or blocked(queue[0]):
            return
        self.next_at = now + self.delay
        slots = [i for i, code in enumerate(queue) if code in targets and not blocked(code)]
        ready, rest = [], []
        for i in slots:
            code = queue[i]
            (ready if evaluate(code, now).ok else rest).append(code)
        if ready and rest:
            for i, code in zip(slots, ready + rest):
                queue[i] = code

