"""Exploratory matched-budget information-only insertion study (CPU MuJoCo).

This is a 2-DOF translating peg, NOT a UR5e or real robot. Every candidate
starts at the same integration state; offline counterfactual enumeration is
for evaluation, not information available to the deployed selector.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform

import mujoco
import numpy as np

from vla_council.causalforge.paired_experiments import PairedExperiments

DT = 0.001
PROBE_STEPS = 500
TASK_STEPS = 800
TARGETS = (-0.008, 0.0, 0.008)
GROUPS = [(s, f) for s in (-1, 1) for f in (0.2, 0.8)]
NOBS = 12
METHODS = ("decision", "information", "fixed", "random", "no_probe", "group_oracle")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_hash(snapshot):
    return hashlib.sha256(np.asarray(snapshot.state, dtype="<f8").tobytes()).hexdigest()


def scenario(split, group, index):
    sign, friction = GROUPS[group]
    rng = np.random.default_rng(np.random.SeedSequence(
        [1000 if split == "calibration" else 2000, group, index]))
    centre = sign * rng.uniform(0.007, 0.009)
    halfwidth = rng.uniform(0.0115, 0.0125)
    mu = friction * rng.uniform(0.9, 1.1)
    damping = rng.uniform(18, 22)
    xml = f"""<mujoco>
      <option timestep="{DT}" gravity="0 0 0"/>
      <worldbody>
        <geom name="upper" type="box" pos=".09 {centre+halfwidth+0.02} 0"
          size=".05 .02 .03" friction="{mu} .005 .0001"/>
        <geom name="lower" type="box" pos=".09 {centre-halfwidth-0.02} 0"
          size=".05 .02 .03" friction="{mu} .005 .0001"/>
        <body name="peg">
          <joint name="insert" type="slide" axis="1 0 0" damping="{damping}"/>
          <joint name="align" type="slide" axis="0 1 0" damping="20"/>
          <geom name="tip" type="box" size=".01 .01 .01" mass=".1"
            friction="{mu} .005 .0001"/>
        </body>
      </worldbody>
      <actuator>
        <position joint="insert" kp="500" ctrllimited="true" ctrlrange="0 .09"
          forcelimited="true" forcerange="-5 5"/>
        <position joint="align" kp="500" ctrllimited="true" ctrlrange="-.015 .015"
          forcelimited="true" forcerange="-5 5"/>
      </actuator>
    </mujoco>"""
    return dict(id=f"{split}-{group}-{index}", split=split, group=group,
                index=index, centre=centre, halfwidth=halfwidth, friction=mu,
                damping=damping, xml=xml)


def rollout(runner, initial, target, steps, writer, sid, phase, action):
    runner.restore(initial)
    assert runner.snapshot() == initial
    m, d = runner.model, runner.data
    tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tip")
    warning0 = np.array(d.warning.number, copy=True)
    start = float(d.time)
    peak = 0.0
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(m, spec))
    try:
        for i in range(steps):
            d.ctrl[:] = target
            mujoco.mj_step(m, d)
            mujoco.mj_getState(m, d, integration, spec)
            if (not np.isfinite(integration).all()
                    or abs(float(d.time) - (start + (i+1)*DT)) > 1e-9
                    or np.any(np.asarray(d.warning.number) != warning0)):
                raise RuntimeError(f"Invalid/reset trajectory: {sid}/{phase}/{action}/{i}")
            force = 0.0
            for j in range(d.ncon):
                c = d.contact[j]
                if tip not in (c.geom1, c.geom2) or c.efc_address < 0:
                    continue
                wrench = np.zeros(6)
                mujoco.mj_contactForce(m, d, j, wrench)
                if not np.isfinite(wrench).all():
                    raise RuntimeError("Nonfinite contact wrench")
                force = max(force, float(np.linalg.norm(wrench[:3])))
            peak = max(peak, force)
            writer.writerow([sid, phase, action, i+1, float(d.time),
                             *map(float, d.qpos), *map(float, d.qvel),
                             *target, force, int(d.ncon)])
        return dict(x=float(d.qpos[0]), y=float(d.qpos[1]), peak=peak, steps=steps)
    finally:
        runner.restore(initial)
        assert runner.snapshot() == initial


def observation(r):
    # Four peak-force bins, three displacement bins, fixed before execution.
    return int(np.searchsorted([0.1, 2.0, 5.0], r["peak"])) * 3 + int(
        np.searchsorted([0.032, 0.041], r["x"]))


def collect(split, n, writer):
    rows = []
    for g in range(len(GROUPS)):
        for i in range(n):
            s = scenario(split, g, i)
            m = mujoco.MjModel.from_xml_string(s["xml"])
            runner = PairedExperiments(m)
            initial = runner.snapshot()
            s["initial_hash"] = state_hash(initial)
            s["probes"] = [rollout(runner, initial, (0.045, y), PROBE_STEPS,
                                  writer, s["id"], "probe", a)
                           for a, y in enumerate(TARGETS)]
            s["idle"] = rollout(runner, initial, (0., 0.), PROBE_STEPS,
                                writer, s["id"], "idle", 0)
            s["tasks"] = [rollout(runner, initial, (0.08, y), TASK_STEPS,
                                 writer, s["id"], "task", a)
                          for a, y in enumerate(TARGETS)]
            for p in s["probes"]:
                p["obs"] = observation(p)
            for t in s["tasks"]:
                t["success"] = int(t["x"] >= .075 and
                    abs(t["y"]-s["centre"]) <= s["halfwidth"]-.01)
            rows.append(s)
    return rows


def calibrate(rows):
    likelihood = np.ones((3, len(GROUPS), NOBS))  # Laplace smoothing
    utility = np.zeros((len(GROUPS), 3))
    count = np.zeros(len(GROUPS))
    for s in rows:
        g = s["group"]
        count[g] += 1
        for a in range(3):
            likelihood[a,g,s["probes"][a]["obs"]] += 1
            utility[g,a] += s["tasks"][a]["success"]
    return likelihood/likelihood.sum(axis=2, keepdims=True), utility/count[:,None]


def acquisitions(likelihood, utility):
    prior = np.full(len(GROUPS), 1/len(GROUPS))
    joint = likelihood * prior[None,:,None]
    marginal = joint.sum(axis=1)
    posterior = joint / marginal[:,None,:]
    # Expected max posterior utility, minus the common no-observation value.
    decisions = np.einsum("pgo,ga->poa", posterior, utility)
    dg = (marginal * decisions.max(axis=2)).sum(axis=1) - (prior @ utility).max()
    ig = (joint * np.log2(likelihood/marginal[:,None,:])).sum(axis=(1,2))
    return prior, posterior, dg, ig


def evaluate(rows, likelihood, utility):
    prior, posterior, dg, ig = acquisitions(likelihood, utility)
    # Tie-break by fixed index. Each method sees at most one probe observation.
    selected = {"decision": int(np.argmax(dg)), "information": int(np.argmax(ig)), "fixed": 1}
    records = []
    for s in rows:
        rng = np.random.default_rng(np.random.SeedSequence([3000,s["group"],s["index"]]))
        for method in METHODS:
            p = selected.get(method)
            if method == "random":
                p = int(rng.integers(3))
            if method == "group_oracle":
                a = int(np.argmax(utility[s["group"]]))
            elif method == "no_probe":
                a = int(np.argmax(prior @ utility))
            else:
                a = int(np.argmax(posterior[p,:,s["probes"][p]["obs"]] @ utility))
            probe = s["idle"] if p is None else s["probes"][p]
            task = s["tasks"][a]
            records.append(dict(id=s["id"], group=s["group"], method=method,
                                probe=p, action=a, success=task["success"],
                                task_x=task["x"], task_y=task["y"],
                                peak_contact_N=max(probe["peak"],task["peak"]),
                                steps=probe["steps"]+task["steps"],
                                initial_hash=s["initial_hash"]))
    assert all(r["steps"]==PROBE_STEPS+TASK_STEPS for r in records)
    outcomes = np.array([[r["success"] for r in records if r["method"] == m]
                         for m in METHODS])
    rng = np.random.default_rng(4000)
    # Stratified paired bootstrap; equal strata, independent scenario draws.
    groups = np.array([s["group"] for s in rows])
    draws = np.concatenate([rng.choice(np.flatnonzero(groups==g),
                     size=(2000,int((groups==g).sum())), replace=True)
                             for g in range(len(GROUPS))],axis=1)
    summary = {}
    for i,m in enumerate(METHODS):
        delta = outcomes[0]-outcomes[i]
        summary[m] = dict(successes=int(outcomes[i].sum()), n=len(rows),
                          success_rate=float(outcomes[i].mean()),
                          decision_minus_method=float(delta.mean()),
                          paired_bootstrap_95=np.quantile(delta[draws].mean(axis=1),
                                                         [.025,.975]).tolist(),
                          mean_peak_contact_N=float(np.mean([r["peak_contact_N"]
                                           for r in records if r["method"]==m])))
    return records, dict(decision_scores=dg.tolist(), information_bits=ig.tolist(),
                         selected_probes=selected, calibration_utility=utility.tolist(),
                         likelihood=likelihood.tolist(), methods=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    trajectory = args.out/"trajectories.csv.gz"
    with gzip.open(trajectory,"wt",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["scenario","phase","action","step","time_s","x_m","y_m",
                         "vx_m_s","vy_m_s","target_x_m","target_y_m",
                         "peak_single_contact_N","contacts"])
        train=collect("calibration",8,writer)
        likelihood, utility=calibrate(train)
        test=collect("heldout",12,writer)
    records, summary=evaluate(test,likelihood,utility)
    for name,obj in [("scenarios.json",train+test),("outcomes.json",records),
                     ("summary.json",summary)]:
        (args.out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    manifest=dict(study="exploratory-reset-controlled-2dof-insertion-v1",
                  commit=os.environ.get("GITHUB_SHA","local-unverified"),
                  python=platform.python_version(),mujoco=mujoco.__version__,
                  numpy=np.__version__,calibration_seed_namespace=1000,
                  heldout_seed_namespace=2000,calibration_per_group=8,
                  heldout_per_group=12,probe_steps=PROBE_STEPS,task_steps=TASK_STEPS,
                  dt_s=DT,files={p.name:digest(p) for p in sorted(args.out.iterdir())
                                 if p.is_file() and p.name!="manifest.json"})
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
