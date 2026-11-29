import importlib.util
import unittest

import numpy as np

from vla_council.causalforge.paired_experiments import PairedExperiments


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo optional")
class TestPairedExperiments(unittest.TestCase):
    def setUp(self):
        import mujoco
        # Minimal contact fixture, not a robot-arm or insertion benchmark.
        xml = """<mujoco>
          <option timestep="0.002" gravity="0 0 0"/>
          <worldbody>
            <geom type="box" pos=".12 0 0" size=".02 .1 .1"/>
            <body>
              <joint name="slide" type="slide" axis="1 0 0" damping="1"/>
              <geom type="sphere" size=".02" mass="1"/>
            </body>
          </worldbody>
          <actuator>
            <motor joint="slide" ctrllimited="true" ctrlrange="-10 10"/>
          </actuator>
        </mujoco>"""
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.runner = PairedExperiments(self.model)

    def test_replay_and_order_invariance(self):
        initial = self.runner.snapshot()
        forward = np.full((200, 1), 5.0)
        reverse = -forward
        a = self.runner.compare(initial, {"f": forward, "r": reverse})
        b = self.runner.compare(initial, {"r": reverse, "f": forward})
        self.assertEqual(a, b)
        self.assertEqual(self.runner.snapshot(), initial)
        self.assertNotEqual(a["f"].qpos, a["r"].qpos)
        self.assertGreater(a["f"].contact_frames, 0)
        self.assertEqual(a["r"].contact_frames, 0)
        self.assertEqual(a["f"].steps, a["r"].steps)
        self.assertAlmostEqual(a["f"].time, a["r"].time)

    def test_snapshot_restores_input_and_warmstart(self):
        self.runner.data.ctrl[:] = 2
        self.runner.data.qacc_warmstart[:] = 0.4
        self.runner.data.qfrc_applied[:] = 0.5
        snap = self.runner.snapshot()
        self.runner.data.ctrl[:] = -1
        self.runner.data.qacc_warmstart[:] = -2
        self.runner.data.qfrc_applied[:] = 0
        self.runner.restore(snap)
        self.assertEqual(self.runner.snapshot(), snap)

    def test_rejects_foreign_snapshot_and_invalid_controls(self):
        snap = self.runner.snapshot()
        other = PairedExperiments(self.model)
        with self.assertRaises(ValueError):
            other.restore(snap)
        for controls in (np.array([[np.nan]]), np.array([[11.0]]),
                         np.zeros((0, 1)), np.zeros((2, 2))):
            with self.assertRaises(ValueError):
                self.runner.compare(snap, {"bad": controls})
        with self.assertRaises(ValueError):
            self.runner.compare(snap, {"a": np.zeros((1, 1)),
                                       "b": np.zeros((2, 1))})
        self.assertEqual(self.runner.snapshot(), snap)


if __name__ == "__main__":
    unittest.main()
