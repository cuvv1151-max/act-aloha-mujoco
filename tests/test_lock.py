import json
import unittest

import numpy as np

from act import lock
from act.demos import POSITIONS


class LockTest(unittest.TestCase):
    def test_positions(self):
        parts = json.loads(POSITIONS.read_text())
        self.assertEqual({k: len(v) for k, v in parts.items()}, lock.COUNTS)
        self.assertEqual(parts, lock.draw())
        every = [tuple(p) for v in parts.values() for p in v]
        self.assertEqual(len(set(every)), len(every))
        low, high = np.array(lock.SQUARE)
        for part, rows in parts.items():
            inside = ((low <= rows) & (np.array(rows) <= high)).all(1)
            self.assertEqual(inside.mean(), part != "outside", part)
            self.assertTrue(((low-lock.MARGIN <= rows) & (np.array(rows) <= high+lock.MARGIN)).all())

    @unittest.skipUnless(lock.LOCK.exists(), "not locked yet")
    def test_nothing_changed_since_the_lock(self):
        self.assertEqual(lock.check(), [])


if __name__ == "__main__":
    unittest.main()
