"""Model-independent invariants for the experimental greedy block drafter."""
from dataclasses import dataclass


def draft_cache_indices(n_pre, n_core, n_coda, depth, deep):
    if min(n_pre, n_core, n_coda, depth) < 1:
        raise ValueError("invalid layer counts or depth")
    start = n_pre + (depth - 1 if deep else 0) * n_core
    return (list(range(n_pre)) + list(range(start, start + n_core))
            + list(range(n_pre + depth * n_core, n_pre + depth * n_core + n_coda)))


@dataclass(frozen=True)
class Decision:
    emitted: tuple[int, ...]
    accepted: int
    rejected: bool
    stopped: bool


def verify_block(draft, predictions, remaining, eos=()):
    """Predictions are target argmax at pending, draft[0], ..., draft[-1].

    Emit matching prefix then first target correction (or all-match bonus).
    Never emit after EOS or budget. Only accepted draft tokens can be replayed.
    """
    if remaining < 1 or len(predictions) != len(draft) + 1:
        raise ValueError("invalid verification shape or token budget")
    out = []
    accepted = 0
    for j, proposal in enumerate(draft):
        token = int(predictions[j])
        out.append(token)
        match = token == proposal
        accepted += int(match)
        stopped = token in eos or len(out) == remaining
        if stopped or not match:
            return Decision(tuple(out), accepted, not match, stopped)
    token = int(predictions[-1])
    out.append(token)
    return Decision(tuple(out), accepted, False, token in eos or len(out) == remaining)


def self_test():
    import itertools
    import unittest

    class ProtocolTests(unittest.TestCase):
        def test_mapping(self):
            for t in (1, 2, 3, 8):
                for deep in (False, True):
                    idx = draft_cache_indices(24, 16, 24, t, deep)
                    self.assertEqual(len(idx), 64)
                    self.assertEqual(len(set(idx)), 64)
                    self.assertEqual(idx[:24], list(range(24)))
                    self.assertEqual(idx[24], 24 + (t - 1 if deep else 0) * 16)
                    self.assertEqual(idx[40], 24 + t * 16)
            with self.assertRaises(ValueError):
                draft_cache_indices(24, 16, 24, 0, True)

        def test_correction_and_bonus(self):
            self.assertEqual(verify_block([1, 2], [1, 3, 9], 8), Decision((1, 3), 1, True, False))
            self.assertEqual(verify_block([1, 2], [1, 2, 9], 8), Decision((1, 2, 9), 2, False, False))
            self.assertEqual(verify_block([1, 2], [3, 2, 9], 8), Decision((3,), 0, True, False))

        def test_eos_budget_and_shape(self):
            self.assertEqual(verify_block([1, 2], [1, 2, 9], 1), Decision((1,), 1, False, True))
            self.assertEqual(verify_block([1, 2], [1, 2, 9], 8, {2}), Decision((1, 2), 2, False, True))
            self.assertEqual(verify_block([1], [7, 9], 8, {7}), Decision((7,), 0, True, True))
            with self.assertRaises(ValueError):
                verify_block([1], [1], 2)
            with self.assertRaises(ValueError):
                verify_block([1], [1, 2], 0)

        def test_exhaustive_stateful_oracle(self):
            # A history-sensitive deterministic target. Exercise all rejection
            # patterns, bonus tokens, EOS, budget, and replay of accepted prefix.
            def nxt(history):
                return (sum((i + 3) * v for i, v in enumerate(history)) + len(history)) % 4
            for draft in itertools.product(range(4), repeat=3):
                for cap in range(1, 5):
                    for eos in (set(), {0}, {2}):
                        prefix = [2, 1]
                        pending = nxt(prefix)
                        speculative = prefix + [pending] + list(draft)
                        predictions = [nxt(speculative[:len(prefix) + 1 + j]) for j in range(4)]
                        d = verify_block(draft, predictions, cap, eos)
                        serial = prefix + [pending]
                        for token in d.emitted:
                            self.assertEqual(token, nxt(serial))
                            serial.append(token)
                        self.assertEqual(d.stopped, len(d.emitted) == cap or d.emitted[-1] in eos)
                        if not d.stopped:
                            cache = prefix + [pending] + list(draft[:d.accepted])
                            self.assertEqual(cache + [d.emitted[-1]], serial)
                        self.assertEqual(d.emitted[:d.accepted], draft[:d.accepted])

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolTests))
    return result.wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(0 if self_test() else 1)
