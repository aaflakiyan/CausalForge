# Exploratory insertion comparison v1 (frozen before first execution)

This CPU-only study isolates information value with a two-axis translating peg.
It is not an articulated robot, hardware trial, or confirmatory study. A reset
between probe and terminal execution removes mechanical progress; physical
reset cost is not measured. All methods are charged 500 probe/idle + 800 task
steps at 1 ms. Offline enumeration of all alternatives is explicitly an
evaluation cost, not an online policy budget. The model parameters are hidden
from the selector; the group oracle alone gets the discretised latent group.
Calibration and held-out seeds use separate namespaces. Four equal strata
(slot offset sign × friction), 8 calibration and 12 held-out per stratum.
Fixed action grid and observation bins are in the script. No-probe uses idle
and discards its observations. Fixed, random, expected information gain and
expected terminal success improvement all use the same calibrated posterior
and task decision rule. The group oracle is not a perfect-state oracle.
Primary endpoint: held-out terminal insertion success (x >= 75 mm and peg
centre within slot clearance). Secondary: maximum single-contact force norm
across probe and task, not net wrist wrench. Report paired differences and
stratified bootstrap intervals (descriptive, no confirmatory significance).
A tie or negative decision-guided result must be retained. No optimisation
on held-out results. Hidden distributions, XML, raw trajectories, outcomes,
scores and SHA-256 manifest are saved. CI must reject invalid state, warning
increments, clock discontinuities and failure to restore the initial snapshot.
Acceptance: successful job, nonempty raw trajectory archive, verified manifest,
48 paired held-out outcomes per method; no claim of superiority until inspected.
Next independent review: probe recovery costs, observation calibration,
stronger task-oriented and dual-control baselines, actual articulated UR5e.
