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

    def test_replay_matches_native_step_from_noninitial_contact_state(self):
        """Compare against independent MjData, not another replay branch."""
        import mujoco

        for _ in range(200):
            self.runner.data.ctrl[:] = 5.0
            mujoco.mj_step(self.model, self.runner.data)
        mujoco.mj_forward(self.model, self.runner.data)
        self.assertGreater(self.runner.data.ncon, 0)
        self.runner.data.qfrc_applied[:] = 0.3
        initial = self.runner.snapshot()
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        for control in (5.0, -5.0):
            actions = np.full((80, 1), control)
            native = mujoco.MjData(self.model)
            mujoco.mj_setState(self.model, native, np.asarray(initial.state), spec)
            from unittest.mock import patch
            expected = []
            for action in actions:
                native.ctrl[:] = action
                mujoco.mj_step(self.model, native)
                state = np.empty(mujoco.mj_stateSize(self.model, spec))
                mujoco.mj_getState(self.model, native, state, spec)
                expected.append(state.copy())

            actual = []
            native_step = mujoco.mj_step

            def record_step(model, data):
                native_step(model, data)
                state = np.empty(mujoco.mj_stateSize(model, spec))
                mujoco.mj_getState(model, data, state, spec)
                actual.append(state.copy())

            with patch.object(mujoco, "mj_step", side_effect=record_step):
                outcome = self.runner.compare(initial, {"candidate": actions})["candidate"]
            self.assertEqual(len(actual), len(expected))
            for step, (observed, reference) in enumerate(zip(actual, expected)):
                np.testing.assert_allclose(
                    observed, reference, rtol=0, atol=1e-12,
                    err_msg=f"Integration state differs at step {step + 1}")
            np.testing.assert_allclose(outcome.qpos, native.qpos, rtol=0, atol=1e-12)
            np.testing.assert_allclose(outcome.qvel, native.qvel, rtol=0, atol=1e-12)
            self.assertAlmostEqual(outcome.time, native.time, places=12)
            self.assertEqual(self.runner.snapshot(), initial)

    def test_rejects_injected_reset_and_restores_snapshot(self):
        import mujoco
        from unittest.mock import patch

        initial = self.runner.snapshot()
        native_step = mujoco.mj_step
        calls = 0

        def reset_after_second_step(model, data):
            nonlocal calls
            calls += 1
            native_step(model, data)
            if calls == 2:
                mujoco.mj_resetData(model, data)

        with patch.object(mujoco, "mj_step", side_effect=reset_after_second_step):
            with self.assertRaisesRegex(RuntimeError, "clock discontinuity/reset"):
                self.runner.compare(initial, {"reset": np.ones((4, 1))})
        self.assertEqual(calls, 2)
        self.assertEqual(self.runner.snapshot(), initial)
        self.assertEqual(self.runner.compare(initial, {"valid": np.ones((4, 1))})["valid"].steps, 4)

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
