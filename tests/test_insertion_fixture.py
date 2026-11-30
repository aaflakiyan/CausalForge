"""Exploratory CPU insertion fixture: no robot arm or hardware safety claim.

The square peg translates along world X (insertion) and Y (alignment).
Two rigid rails define a slot. Forces are solver contact forces, not a
wrist sensor. See MuJoCo 3.9 simulation documentation, Contacts section:
https://mujoco.readthedocs.io/en/3.9.0/programming/simulation.html
"""
import importlib.util
import unittest

import numpy as np

from vla_council.causalforge.paired_experiments import PairedExperiments


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo optional")
class TestInsertionFixture(unittest.TestCase):
    def test_aligned_and_blocked_insertion(self):
        import mujoco

        # SI units. Slot half-width 12 mm; peg half-width 10 mm.
        # Rails start at x=40 mm. Offset of 8 mm blocks the peg.
        xml = """<mujoco>
          <option timestep="0.001" gravity="0 0 0"/>
          <worldbody>
            <geom name="upper" type="box" pos=".09 .032 0" size=".05 .02 .03"/>
            <geom name="lower" type="box" pos=".09 -.032 0" size=".05 .02 .03"/>
            <body name="peg">
              <joint name="insert" type="slide" axis="1 0 0" damping="20"/>
              <joint name="align" type="slide" axis="0 1 0" damping="20"/>
              <geom name="tip" type="box" size=".01 .01 .01" mass=".1"/>
            </body>
          </worldbody>
          <actuator>
            <motor joint="insert" ctrllimited="true" ctrlrange="-5 5"/>
            <motor joint="align" ctrllimited="true" ctrlrange="-5 5"/>
          </actuator>
        </mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        runner = PairedExperiments(model)
        controls = np.tile([2.0, 0.0], (800, 1))
        tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tip")
        results = []
        for offset in (0.0, 0.008):
            mujoco.mj_resetData(model, runner.data)
            runner.data.qpos[1] = offset
            mujoco.mj_forward(model, runner.data)
            snapshot = runner.snapshot()
            self.assertEqual(runner.data.ncon, 0)
            outcome = runner.compare(snapshot, {"insert": controls})["insert"]
            self.assertEqual(runner.snapshot(), snapshot)
            # Independent native rollout: no extra forward calls between steps.
            # Contact forces are the solver outputs of the native step, not
            # a refreshed post-integration configuration.
            native = mujoco.MjData(model)
            mujoco.mj_setState(model, native, np.asarray(snapshot.state),
                               mujoco.mjtState.mjSTATE_INTEGRATION)
            peak = 0.0
            for action in controls:
                native.ctrl[:] = action
                mujoco.mj_step(model, native)
                for i in range(native.ncon):
                    c = native.contact[i]
                    if tip not in (c.geom1, c.geom2) or c.efc_address < 0:
                        continue
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(model, native, i, wrench)
                    self.assertTrue(np.isfinite(wrench).all())
                    # Norm is frame invariant; no summation of different
                    # contact frames and no claim of net tool wrench.
                    peak = max(peak, float(np.linalg.norm(wrench[:3])))
            np.testing.assert_allclose(outcome.qpos, native.qpos, atol=1e-9, rtol=0)
            self.assertAlmostEqual(outcome.time, 0.8, places=10)
            results.append((outcome, peak))
        aligned, blocked = results
        self.assertGreater(aligned[0].qpos[0], 0.06)
        self.assertEqual(aligned[0].contact_frames, 0)
        self.assertEqual(aligned[1], 0.0)
        self.assertGreater(blocked[0].contact_frames, 0)
        self.assertGreater(blocked[1], 0.0)
        self.assertLess(blocked[0].qpos[0], aligned[0].qpos[0])


if __name__ == "__main__":
    unittest.main()
