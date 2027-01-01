# Puppet CHOP

`PuppetCHOP.dll` (custom CHOP type `PuppetCHOP`, label "Puppet"): the puppet solver. It began as an exact port
of the original Python solver (deleted Nov 13, 2026; in git history before then). How it works:
[docs/PUPPETS.md](../../docs/PUPPETS.md). `MixamoPuppet.tox` uses it as its `solver`.

Build: `cpp\Puppet\build.cmd`. It needs MSVC v142, like the other plugins, and no CUDA. The build
copies the DLL into `plugins/` and also builds `puppet_replay.dll` for the tests.

## Parameters (Puppet page)

| Parameter | What |
|---|---|
| Tracks DAT | A tracker's tracks table with World Landmark Columns on (`<joint>_wx/_wy/_wz`); the person matched this frame, longest-lived first |
| Rest Pose DAT | The rig's rest pose: one row per bone, columns `name, parent, tx, ty, tz, rx, ry, rz, s`. Captured from the FBX COMP's bones by `puppet_runtime.capture_rest`. The rig rebuilds when the table's text changes |
| Tracked Hand | Hand rigs: Any / Right / Left |
| Mirror | Body rigs, Center placement: swap left and right |
| Placement | Center (at the origin) or Over Image (root_tx/ty/tz laid over the person) |
| Image FOV | Horizontal FOV assumed for the source camera (Over Image) |
| Image TOP | The tracked image, for its aspect |
| Placement Smoothing | Exponential smoothing of the root; 0 = raw |
| Match Proportions | Body rigs: 0 the rig's own proportions, 1 the person's shoulder / hip widths and limb lengths (measured over about 2 s), between a blend |

## Corrections (Puppet page)

All 0 by default, which leaves the solve unchanged. GNMBodyPuppet uses them.

| Parameter | What |
|---|---|
| Upright Fix (deg) | Rotates the torso back about the shoulder line, against MediaPipe's forward lean |
| Clavicle | The share (0 to 1) of an arm's lift above its rest pose that the collarbone takes |
| Head Pitch (deg) | Tips the head back about the ear line |

## Parameters (Smoothing page)

With all of them off, the CHOP is the plain solve (the original Python solver's output).
[docs/PUPPETS.md](../../docs/PUPPETS.md#smoothing-and-limits) explains them and
has the measurements.

| Parameter | Default | What |
|---|---|---|
| Landmark Cutoff (Hz) | 1.5 | One Euro filter on the world landmarks (hand points relative to their wrist); 0 = off |
| Speed Coefficient | 4 | How fast the cutoff rises with speed (m/s) |
| Slope Cutoff (Hz) | 1 | Smooths that speed |
| Hand Roll Cutoff (Hz) | 2 | The forearms', hands' and fingers' roll, filtered on its own and held while the knuckle line is unreliable; 0 = off |
| Knee Limits | on | Knees as hinges: -5° to 150° bend, ±10° spread |
| Lead (ms) | 0 | Prediction lead: rotations (by each bone's smoothed angular velocity, capped at 0.12 rad, only above 0.2 rad/s) and the placed root (capped at 15 cm, only above 5 cm/s) are extrapolated ahead, to make up for the pipeline's latency. Set it to the measured latency (Latency Loop). Foot Lock decides contacts on the pose without the lead, so planted feet stay planted |
| Depth Cutoff Scale | 0.5 | Scales the Landmark Cutoff and Speed Coefficient for depth (z) alone: the tracker's depth is 2 to 4 times noisier than x and y (shoulder 11.5 mm vs 3 mm on IMG_6560). 1 = the same as x and y |
| Rotation Cutoff (Hz) / Speed Coefficient / Slope Cutoff | 1.5 / 2 / 1 | One Euro filter on every bone's rotation, as quaternions (no Euler wrap). The cutoff rises with the bone's angular speed (Hz per rad/s), so a still bone is smooth and a quick move has little lag. 0 cutoff = off. Sweep: `scripts/lab/rotfilter_sweep.py` |
| Foot Lock | off | Body rigs, Over Image: a foot resting on the floor stays where it landed (contact from the sole's height and 0.1 s speed, with hysteresis; the root moves to keep it there). Adds `lock_l`, `lock_r`, `floor_y` channels. Experimental: needs a fixed camera and a placement that is steady (see `docs/TODO-mocap-improvements.md`) |
| Auto Floor / Floor Height (m) | on / 0 | The floor is the 10th percentile of the lowest sole over 10 s; off uses Floor Height (metres, legs taken as 0.9 m) |
| Lock Speed (m/s) | 0.3 | A sole slower than this can lock; it lets go at 1.67x. Placed feet jitter by ~2 cm per 0.1 s, so very low values never lock |
| Leg IK | on | With Foot Lock: two-bone IK so both planted feet reach their anchors (the root alone satisfies one). The foot keeps its world orientation |
| Relax Unseen Limbs | on | Body rigs: joints with `conf` 0 (the tracker's joint gate) relax. Hips go under the shoulders, arms hang, legs stay at rest |

The filters step with TD's frame time between solves.

The rig type is chosen from the bone names. A root bone named `<prefix>Hips` makes a Mixamo body;
`hand_R` / `pulse_R` (or `_L`) make a Blender-style hand rig.

## Output

One sample:
- `<bone>_rx`, `_ry`, `_rz` for every bone in rig order (local Euler degrees, rotate order xyz);
- `root_tx`, `root_ty`, `root_tz`;
- `mirror`: 1 when a hand rig shows the other hand mirrored; flip the render;
- body rigs, Match Proportions' reshape (identity at 0): `<bone>_sx`, `_sy`, `_sz` for the bones it
  stretches (Hips, the clavicles, Arm, ForeArm, UpLeg, Leg), `<bone>_ptx`..`_ptz`, `_psx`..`_psz` for
  their children (a pre-transform undoing the parent's scale; turn Pre-Transform on), and
  `<bone>_tx`, `_ty`, `_tz` for a joint moved by translation where no bone lies along its segment.

The channel names are the Script CHOP solver's, so bone bindings don't change.

A cook whose tracks row and settings are the same as last time keeps the channels as they are.

**Info CHOP:**
- `cook_ms`: the whole cook;
- `solve_ms`: reading the row, solving and placing;
- `cook_ms_avg`;
- `bones`;
- `driven`: bones turned toward landmarks or blended;
- `solved`: 1 when this cook solved, 0 when it kept the channels.

## Tests

- **`tests/test_puppet_cpp.py`:** `puppet_replay.dll` on the recorded Holistic GPU tracks tables
  (dancer, dancer without the face mesh, chest-up), every frame. The output must match the stored
  reference, `tests/data/puppet/reference.json`: a hash of every cook's channels to 1e-5, per rig,
  clip and settings (the defaults, Center + Mirror, all additions off). Rigs:
  - the synthetic rig from `test_retarget`;
  - `build/ybot_rest.json` and `build/hand_rest.json` when present.

  After a deliberate change, `python tests/test_puppet_cpp.py --golden`, and review. The test also
  checks that the default smoothing calms the forearms and hands.

The port was checked against the Python solver, offline and in TD, to 1e-14 on rotations.

**Nov 13 timing** (before the additions), per frame in TD:

| Solver | Python | C++ |
|---|---|---|
| Body (Y Bot) | 2.19 ms | 0.34 ms |
| Rigged hand | 1.10 ms | 0.26 ms |
