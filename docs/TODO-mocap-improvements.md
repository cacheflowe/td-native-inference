# Mocap improvements (from the toyxyz_RGBMocap review, Nov 24, 2026)

Ideas taken from github.com/toyxyz/toyxyz_RGBMocap (MIT for its own code; its models and SMPL-X /
FLAME data are not: borrow the ideas, write our own code). Order is the agreed one. Each step has
a measurable finish line so we know when to stop.

## 1. Foot contact lock in the Puppet CHOP

Reference: `mocap/pear/foot_lock.py` (causal, no lookahead). The recipe worth copying:

- **Evidence comes from the uncorrected input**, never from the locked result (no feedback loop).
- **Lock** when the sole is within about -6 to +4.5 cm of the floor and its speed is under
  0.18 m/s for 75 ms. **Unlock** when higher than 6.5 cm, faster than 0.30 m/s, or 12 cm from the
  anchor. The gap between the two sets is the hysteresis. Speed is low-passed (45 ms).
- **Anchor** = the foot position at lock time, snapped to the floor height.
- **No pop on lock / unlock:** a cubic Hermite blend (160 ms) that inherits the offset *and its
  velocity*. A separate critically damped "strength" (omega 24) hands pelvis displacement back.
- **Pelvis drop** to reach a locked foot: bounded (never lower than -4 cm), critically damped
  (omega 12).
- **Two-bone IK to the anchor**, but near full extension keep the source knee bend: the knee
  displacement goes as a square root of the height error there and manufactures a crouch. Ramp
  the correction in over 6 to 18 degrees of flex. Remember the knee pole when the leg is straight.
- **dt == 0 holds the last result; dt > 0.25 s resets.**

Needs a floor height and metric scale. Open question: where our world gets them (MediaPipe world
landmarks are hip-centred; Over Image placement is a depth guess). Candidates: the lowest ankle
over a window, the calibrated floor plane (step 4), or a manual `Floor` parameter first.

**Finding (Nov 25, 2026): on monocular Over Image placement the lock never engages.** Wired into
the Puppet CHOP (Foot Lock / Auto Floor / Floor Height, off by default; lock_l, lock_r, floor_y
channels) and replayed on the full 300-frame dancer recording (`scripts/lab/footlock_replay.py`,
`build/tracking/holistic_gpu_dancer.jsonl.gz`): zero locked frames. Placed-space feet are dominated
by the placement's depth noise: median toe speed 2.5 m/s, toe height over the "floor" wandering
0.1 to 0.95 m, because y = v * depth scales with the noisy z. The synthetic metric walk passes
(`tests/test_foot_lock.py`), so the lock itself is fine: it needs a trustworthy world frame. Options:
evidence from image-space ankle / toe speed (observed, no depth) with the correction still applied in
placed space; or run it where the root is metric (the Center / FBX path with a second camera,
OptiTrack, or a floor plane plus metric scale). The dancer clip also loses the ankles (confidence 0)
for roughly a third of its frames.

**Update (Nov 25): a good clip changes it.** `IMG_6560_web_export.mp4` (one person, fixed phone camera,
feet in frame, 60 fps; the projected-skeleton test; 1340 frames recorded to
`build/tracking/holistic_gpu_img6560.jsonl.gz`, 42 MB, not for git) places sensibly: toe height 8 to
12 cm over the floor. With the floor as the 10th percentile of the lowest sole over 10 s (a single low
frame set it before) and a Lock Speed of 0.3 m/s (placed feet jitter ~2 cm per 0.1 s), the lock
engages on 56% / 45% of frames (left / right) and slide while locked drops 411 -> 197 and
350 -> 163 cm of path (about half). The root is moved at most 10 cm and root steps don't grow.
The other half is the ceiling of root-only correction: two planted feet can't both reach their
anchors without leg IK (step 2).

Finish line: a replay fixture of a walking clip (`tests/data/puppet/`) with foot slide while
planted measured before and after; no new pop at lock / unlock frames; golden regenerated and
reviewed.

## 2. Knee two-bone IK with a hinge and a limit

Reference: `mocap/anatomical_ik.py`. Knee as a one-axis hinge, flex limit 160 degrees, flex from
the hip-to-target distance (law of cosines), the hinge axis calibrated once from the rest pose
(`align(down, upper-leg)` applied to X) so rest-pose curvature cannot flip the bend. Shares the IK
routine with step 1. Elbow limits are listed under Known limits in `docs/PUPPETS.md`; the same
routine covers them.

Finish line: no backward knee or elbow across the replay fixtures.

## 3. Rotation One Euro filter on SO(3)

Reference: `mocap/pear/temporal_filter.py`. Per-bone rotation filter: geodesic interpolation;
angular velocity compared in the parent frame; a paused frame (dt 0) returns the held value; a
gap (dt > 0.25 s) reseeds. One "strength" knob (1 to 100) mapping exponentially
(`2 ** ((s - 50) / 25)`) onto min cutoff / beta, as an alternative to our per-stage Hz parameters.
Our landmark filter and hand-roll filter stay.

Finish line: body lag against a centred (zero-lag) reference no worse than the current 4.5 degrees
at equal jitter (`docs/PUPPETS.md`, Smoothing and limits).

**Done (Nov 25, 2026): the filter is in the Puppet CHOP** (`RotationFilter`; Rotation Cutoff / Speed Coefficient / Slope Cutoff on
the Smoothing page, defaults 1.5 / 2 / 1; `scripts/lab/rotfilter_sweep.py`, `tests/test_rotation_filter.py`).
Jitter is geodesic angular acceleration (median over 21 bones, deg/frame^2); error is the RMS angle to a
centred 9-frame mean of the unfiltered rotations. On IMG_6560, frames 100-700, with the landmark filter
already on (off: jitter 0.192, error 0.54 deg):

| cutoff / speed | jitter | error |
|---|---|---|
| 0.5 / 0 | 0.011 | 4.45 |
| 1 / 3 | 0.052 | 0.73 |
| 2 / 3 | 0.060 | 0.68 |
| 4 / 8 | 0.090 | 0.53 |

A speed coefficient of 0 is what costs lag (error 1.8 to 4.5 deg); 1 to 3 recovers it. On the dancer
clip (fast, with dropouts) the same settings halve jitter at no extra error. **Goal to keep working on:
fast but smooth** (low lag and low jitter together). Next levers: filter the landmarks' depth
harder than their x/y (depth is the noisy axis), a per-bone cutoff (spine and hips slower, hands
faster), and predicting ahead by the measured latency.

**Depth-axis filtering (Nov 25, 2026): modest.** Raw world landmarks on IMG_6560 have 2 to 4 times more
high-frequency noise in depth than in x or y (shoulder 11.5 vs 2.7 / 3.2 mm, nose 13 vs 3 / 6, ankle
8.5 vs 4.6 / 3.4, hip 1.4 vs 0.7 / 0.5). A **Depth Cutoff Scale** (default 0.5) on the landmark filter
lowers rotation jitter by 18% (0.192 -> 0.158) for 0.2 deg more error against a centred mean, and Foot
Lock engages on 5 to 12% more frames; slide while locked is about the same (118 / 130 cm against 138 /
117). The rotation filter does most of the smoothing; depth scaling is a small extra. Still open: the
placement's own depth (root z), a per-bone cutoff, a prediction lead.

**Prediction lead (Nov 25, 2026): in the Puppet CHOP as Lead (ms), default 0.** Rotations are turned ahead by the
bone's smoothed angular velocity times the lead (velocity low-passed at 5 Hz, ramped in between 0.2 and 1 rad/s,
capped at 0.12 rad), and the placed root by its velocity (capped at 15 cm). Measured against the pose
that really came `lead` ms later (zero-lag centred mean; IMG_6560, rotation filter 1.5 / 2): error 1.24 -> 1.05
deg at 17 ms, 1.70 -> 1.35 at 33, 2.59 -> 2.11 at 67, 3.42 -> 2.93 at 100 (15 to 20% closer), jitter 0.050 ->
0.052 / 0.056 (17 / 100 ms). On the fast dancer clip with tracker dropouts it is neutral against the future
pose and raises jitter (0.60 -> 0.96 at 33 ms): the extrapolation amplifies velocity noise, so keep it at
the measured latency, not above. Foot Lock decides contacts on the pose without the lead and holds the
planted feet against it (slide while locked 138 / 117 -> 142 / 120 cm at 33 ms; with Foot Lock off the lead
makes sliding feet worse, 411 -> 667 cm). Not yet tried with the real latency: measure it with the Latency Loop and
set Lead to that.

## 4. Floor plane and gravity (also a standalone AR feature)

Options, cheapest first. Each gives a gravity direction and a floor height in the camera frame:

1. **A flat marker on the floor** (ChArUco, OpenCV `solvePnP`): metric, exact, one-off for a fixed
   install. Do this first as the ground truth the others are measured against.
2. **Monocular depth + RANSAC plane** on the lower part of the image. Needs a metric depth model
   to give metres; a relative one gives the plane's normal only. Check which depth models we have
   in `models/onnx/`.
3. **GeoCalib** (gravity and field of view from one image; Apache-2.0 code, CC BY 4.0 weights; about
   11 MiB with Kornia). Gives the horizon, not a floor height.
4. **VGGT** (camera and depth; heavy, and check its licence before depending on it). RGB MoCap
   masks the actor and uses VGGT + GeoCalib together.
5. **The performer's own planted feet** from step 1: every lock is a floor sample. Free, but only
   once someone is standing.

Deliverable: a component outputting a plane (normal + offset, a 4x4 matrix) as CHOP channels, plus
a debug overlay (a grid on the floor over the video). That component is the AR piece.

Finish line: the plane within 1 degree and 2 cm of the ChArUco solve on the desk test setup.

**Parked (Nov 25, 2026)**: not on the projection show's critical path (the plan uses one stage
plane), and the foot lock can start from a manual `Floor` parameter. Worth coming back to for AR
and other projects.

Spike done: `scripts/lab/floor_plane_spike.py` (Depth Anything 3 Base, already in `models/onnx/`;
needs onnxruntime + opencv, so run it from a scratch venv). It samples frames, backprojects with the
model's own intrinsics, fits a plane by RANSAC to the lower 45% of the image and averages the
normals robustly (drops samples more than 10 degrees from the median).
- `people-walking.mp4` (flat tiled floor, camera looking down): 8 of 8 samples within 1.5 degrees,
  pitch 39.5, roll -0.3, camera height varying 1.2%. Looks right by eye.
- `dancer.mp4`: 2 of 8 samples fitted a wall (roll about 87 degrees); the robust average drops them
  and gives pitch -1.8, roll 0.8 with 0.6 degrees of spread.
- `shacarri.mp4`: median agreement about 2 degrees, max 5.6, height varying 14%.
- **Not validated against ground truth.** Self-consistent only. Height is in depth units, not metres
  (monocular DA3); scale needs the performer's height or one measured distance.

To resume: (1) film a ChArUco board flat on the floor and compare its `solvePnP` normal with the
spike's; (2) replace the lower-45% crop with a floor mask (ADE20K segmentation floor class, or the
RVM matte to exclude the performer) to fix wall-versus-floor confusion; (3) a TD component that
samples N seconds in the background and holds the averaged plane as CHOP channels, re-sampling on
demand. Other models to try if DA3 isn't accurate enough: MoGe-2, Metric3D v2 (check licences).

## 5. A second camera

Triangulate 2D keypoints; do not fuse meshes. This is the item already in
`docs/PLAN-performer-projection.md` (DLT per joint, confidence weighted). RGB MoCap's PEAR route
(a mesh model per view, then blending with heuristic weights) is the heavy way to get the same
thing.

- **Cost:** a second inference of the 2D pose model per frame (the model is already on
  TensorRT, so a few ms) plus a triangulation that is microseconds. The expensive part is not the
  maths: it is waiting for both frames (latency) and the calibration.
- **Gain:** monocular error is mostly depth. Stereo depth error is about `z^2 / (f * b) * sigma_px`
  (z distance, f focal length in pixels, b baseline, sigma_px 2D keypoint error). At z = 4 m,
  f = 1000 px, b = 3 m, sigma = 3 px: about 1.6 cm. A narrow baseline is much worse; 60 to 90
  degrees apart is best. It also survives one camera losing a limb.
- **Synchronisation:** PEAR pairs webcam frames within 80 ms. That is too loose: a hand at
  2 m/s moves 16 cm in 80 ms. We need genlock or a timestamp match under about 8 ms, and the
  latency of the slower camera is added to the projection lead (`PLAN-performer-projection.md`).
- **Calibration:** the floor marker of step 4 seen by both cameras gives a shared world frame and
  the extrinsics, so steps 4 and 5 share one calibration.

Finish line: measure it, as the plan says: triangulated 3D against OptiTrack (or a tape-measured
pose) for error, and the end-to-end latency with the second camera in. Only then decide whether
it is a fallback, a detail layer or the main path.

## Not taking

- Mesh-recovery models (SMPL-X family): offline, 70+ GB installed, restrictive licences.
- The contact-track editor UI (a review tool; we are live).
