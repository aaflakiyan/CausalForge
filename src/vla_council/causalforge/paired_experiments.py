"""Matched-state MuJoCo rollouts for physical experiment comparisons.

Snapshots are in-process and tied to one runner and an unchanged MjModel.
They are not portable checkpoints, hardware safety checks, or controller state.
"""
from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class Snapshot:
    _owner: object
    state: tuple[float, ...]


@dataclass(frozen=True)
class Outcome:
    time: float
    qpos: tuple[float, ...]
    qvel: tuple[float, ...]
    contact_frames: int
    steps: int


class PairedExperiments:
    """Own MjData; compare equal-length open-loop controls on the same model.

    Model parameters must remain unchanged between capture and restore.
    Stateful external controllers, callbacks and random generators are out
    of scope: future integrations must explicitly snapshot their state too.
    """

    def __init__(self, model):
        import mujoco

        self._mj = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        self._owner = object()
        self._spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._size = mujoco.mj_stateSize(model, self._spec)
        mujoco.mj_forward(model, self.data)

    def snapshot(self) -> Snapshot:
        state = np.empty(self._size, dtype=np.float64)
        self._mj.mj_getState(self.model, self.data, state, self._spec)
        if not np.isfinite(state).all():
            raise ValueError("Cannot snapshot non-finite integration state")
        return Snapshot(self._owner, tuple(state))

    def restore(self, snapshot: Snapshot) -> None:
        if snapshot._owner is not self._owner:
            raise ValueError("Snapshot belongs to a different runner")
        state = np.asarray(snapshot.state, dtype=np.float64)
        if state.shape != (self._size,) or not np.isfinite(state).all():
            raise ValueError("Invalid snapshot state")
        self._mj.mj_setState(self.model, self.data, state, self._spec)
        self._mj.mj_forward(self.model, self.data)
        # Forward recomputes derived quantities; restore the integration state
        # again so solver warm-start and other integration fields are exact.
        self._mj.mj_setState(self.model, self.data, state, self._spec)

    def compare(self, snapshot: Snapshot,
                candidates: Mapping[str, np.ndarray]) -> dict[str, Outcome]:
        """Evaluate alternatives for identical numbers of physics steps.

        Controls use the model's native actuator units, one row per step.
        Reject invalid inputs before modifying the simulator. Return the
        simulator to the supplied snapshot even after an execution error.
        """
        if not candidates:
            raise ValueError("At least one candidate is required")
        validated = {}
        steps = None
        limited = np.asarray(self.model.actuator_ctrllimited, dtype=bool)
        limits = np.asarray(self.model.actuator_ctrlrange)
        for name, controls in candidates.items():
            actions = np.array(controls, dtype=np.float64, copy=True)
            if (actions.ndim != 2 or actions.shape[1] != self.model.nu
                    or actions.shape[0] == 0 or not np.isfinite(actions).all()):
                raise ValueError(f"Invalid controls for {name}")
            if steps is not None and actions.shape[0] != steps:
                raise ValueError("Candidates must have equal step budgets")
            steps = actions.shape[0]
            if (np.any(actions[:, limited] < limits[limited, 0])
                    or np.any(actions[:, limited] > limits[limited, 1])):
                raise ValueError(f"Actuator control limit exceeded: {name}")
            validated[name] = actions

        self.restore(snapshot)
        outcomes = {}
        try:
            for name, actions in validated.items():
                self.restore(snapshot)
                contacts = 0
                integration = np.empty(self._size, dtype=np.float64)
                dt = float(self.model.opt.timestep)
                if not np.isfinite(dt) or dt <= 0:
                    raise RuntimeError("Invalid simulator timestep")
                for action in actions:
                    before = float(self.data.time)
                    warnings = np.array(self.data.warning.number, copy=True)
                    self.data.ctrl[:] = action
                    self._mj.mj_step(self.model, self.data)
                    # Contacts are those evaluated by native mj_step, not a
                    # refreshed post-integration configuration. Never insert
                    # mj_forward into the integration trajectory.
                    contacts += int(self.data.ncon > 0)
                    self._mj.mj_getState(self.model, self.data, integration, self._spec)
                    if not np.isfinite(integration).all():
                        raise RuntimeError("Non-finite simulation trajectory")
                    if not np.isclose(float(self.data.time), before + dt,
                                      rtol=0, atol=dt * 1e-6):
                        raise RuntimeError("Unexpected simulator clock discontinuity/reset")
                    if np.any(np.asarray(self.data.warning.number) != warnings):
                        raise RuntimeError("Simulator warning counters changed during step")
                outcomes[name] = Outcome(
                    float(self.data.time), tuple(self.data.qpos),
                    tuple(self.data.qvel), contacts, len(actions))
            return outcomes
        finally:
            self.restore(snapshot)
