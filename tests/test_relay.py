import unittest
import numpy as np
from scrub_relay.scene import build, TOOLS, DROP
from scrub_relay.relay import cycle
from scrub_relay.vision import locate, detect


class RelayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.initial = build()

    def test_all_tools(self):
        import copy
        for name in TOOLS:
            with self.subTest(name=name):
                m, d = self.model, copy.copy(self.initial)
                idx = m.body(name).mocapid[0]
                target = locate(m, d, name)
                self.assertLess(np.linalg.norm(target-d.mocap_pos[idx]), .01)
                expected = d.mocap_pos.copy()
                expected[idx] = DROP
                stages = list(dict.fromkeys(cycle(m, d, name, target)))
                self.assertEqual(stages, "approach lower close lift transfer place release retreat home".split())
                np.testing.assert_allclose(d.mocap_pos, expected, atol=.006)
                np.testing.assert_allclose(d.qpos, self.initial.qpos, atol=1e-8)

    def test_missing_target(self):
        with self.assertRaises(RuntimeError):
            detect(np.zeros((32, 32, 3), dtype=np.uint8), "forceps")

    def test_refuse_mismatch(self):
        import copy
        m, d = self.model, copy.copy(self.initial)
        with self.assertRaisesRegex(RuntimeError, "missed"):
            list(cycle(m, d, "scissors", d.mocap_pos[m.body("forceps").mocapid[0]].copy()))
        np.testing.assert_array_equal(d.mocap_pos, self.initial.mocap_pos)
