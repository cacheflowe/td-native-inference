# ObjectPose: live 6-DoF tracking of a known object

Added Dec 20, 2026. Status: **planning, nothing built.**

Track one rigid object that we have a mesh of (a shoe, a product, a prop) as a full pose (position
in meters + rotation) from an RGB-D camera, while people pick it up, turn it and flip it over. Out:
CHOP channels that drive a Geometry COMP holding the same mesh, for visuals, AR overlays on the feed
or projection onto the object (Projector Map gives camera to projector).

Model: **FoundationPose** (NVIDIA), render-and-compare against the mesh. Everything runs inside TD:
OnnxTOP runs the networks, TD's own renderer replaces nvdiffrast. No sidecar process, no OSC.

## How FoundationPose works (what we have to reproduce)

- **Refiner:** given a guessed pose, render the mesh at that pose, crop the camera image and the
  render around it (RGB + a per-pixel 3D position map from depth), and predict a pose correction.
  Tracking = start from last frame's pose, refine 1-2 times.
- **Scorer:** given many refined guesses, score which matches the camera best. Only needed to find
  an unknown rotation (acquire level 2+).
- **Register (acquire):** mask + depth give the position; about 250 rotation guesses (~42 views x
  6 in-plane turns) are each refined, then scored, best wins.

Crop size, input normalization, how the correction is encoded and the rotation sampling are to be
confirmed in the spike (step 0); the network above is the plan, not checked facts.

## TD network

```
camera TOPs (RGB + aligned depth in meters) ─┐
mask TOP (acquire only) ─────────────────────┤
                                             ▼
pose (last frame) ─▶ Render TOP: mesh at pose, camera from intrinsics (RGB + position buffer)
                                             ▼
              OnnxTOP pose mode: crop real + render, refiner, apply correction
                                             ▼
               pose CHOP: tx ty tz qx qy qz qw state confidence
                ├─▶ Geometry COMP (visuals, debug overlay on the feed)
                └─▶ next refine step (unrolled: 2 Render + OnnxTOP pairs per frame) / next frame
```

- **Inputs:** RGB and depth aligned to RGB, from the camera's own TOP (RealSense, Orbbec, Kinect,
  ZED): TD owns the camera. Intrinsics (fx, fy, cx, cy) as parameters or a CHOP; auto-focus and
  auto-exposure off so they stay valid. Depth outside a near / far range is invalid.
- **Mesh:** an `.obj` in a File In SOP, in meters (or a scale parameter); the tox reads its bounds
  and diameter itself. Watertight, textured if possible.
- **Render side (in the tox):** a camera whose projection matrix comes from the intrinsics, rendering
  straight into the crop window (no separate crop step for the render); a GLSL MAT writing
  camera-space position to a second color buffer.
- **Coordinates:** FoundationPose works in OpenCV camera space (+Y down, +Z forward); TD is +Y up,
  -Z forward. `T_td = F @ T_cv @ F`, `F = diag(1, -1, -1, 1)`, done once in the C++.
- **Smoothing:** One Euro on position, adaptive SLERP on rotation, quaternion hemisphere kept
  continuous. Low lag and low jitter together, like the puppets. Reuse `cpp/Tracking`'s One Euro.
- **Lost:** over 3 frames, any of: a jump above max translation / rotation; rendered vs measured
  depth disagreeing (> 4 cm on > 60% of the object's pixels); too little valid depth on the object
  (occluded). A GLSL TOP + Analyze TOP, or in the pose mode. State goes LOST, acquire re-arms.

## Acquire: a ladder, climb only as far as needed

Acquire answers three questions: where in the image (mask), how far (mask center + median depth:
no ML), which way it faces (the expensive part).

1. **Home pose.** A marked spot on the pedestal. Calibrate once by lining the mesh overlay up with
   the real object on the live feed (sliders, like Projector Map) and save that pose. Acquire
   (button, or auto when the object rests in the area) starts tracking from it. Refiner only.
   Recovery = put it back on the mark.
2. **Anywhere on the pedestal, any way up.** Capture the empty pedestal's depth once; whatever is
   closer inside the pedestal area is the mask (no segmentation model). Wait for still depth so a
   placing hand isn't in it. Then the rotation search with the scorer. Needs: the scorer, a
   batched refine over ~250 guesses, and the guesses' renders made once at mesh load into an atlas
   (they barely depend on position since the render is cropped around the object).
3. **In a hand.** A segmenter for the mask: SAM prompted with the last known box or an operator's
   click, or YOLO26 Seg if the object is a COCO class. Only if level 1-2 testing shows tracking is
   lost often while held.

## Steps

0. **Head-to-head spike (decides the approach), ~3-4 days:**
   - Record one RGB-D clip in TD (RGB + aligned depth + intrinsics): pickup, 360 spin, flip, fast
     flicks, hand occlusion, put down. Plus a short clip of a plain, untextured object.
   - Run both official pipelines on them offline (Linux or WSL2): FoundationPose (with the mesh)
     and Point2Pose (clicks on the first frame; BootsTAPIR tracker, not the CoTracker-based ones).
   - Compare: jitter on static holds, drift over the clip, whether each survives the flip, the
     flicks and the occlusion, and the untextured object. Overlay the poses on the clip to judge.
   - Licences: FoundationPose's weights (NGC `1.0.1_onnx`); SAM2's and BootsTAPIR's weights.
   - Export check for the winner: FoundationPose's ONNX inputs / outputs and one refine timed in
     `onnxtop_tool`; or whether Point2Pose's point tracker and SAM2 export to ONNX with their
     state as explicit inputs / outputs.
   - Keep the winner's reference poses and intermediate tensors to compare our port with.
1. **OnnxTOP multi-input** (also wanted by Prompt Depth Anything).
2. **OnnxTOP pose mode (C++):** crop the real image around the pose, build the position map from
   depth + intrinsics, feed real + render, decode the correction, keep the pose between frames,
   smoothing, lost test, CHOP / Info DAT out.
3. **Render side + level 1** in a lab network, compared tensor by tensor with the spike's reference
   on the recorded clip.
4. **Tox:** a spec in `wrappers/` (custom parameters: mesh, intrinsics, acquire, calibrate home
   pose), the debug overlay, README / MODELS.md section, model manifest entry (download behind a
   licence prompt if the terms require it, like RVM).
5. **Level 2**, then level 3 if needed.

Test clip, kept as a fixture: pickup, 360 spin, flip, brief hand occlusion, put down. Accept: the
wireframe stays within ~5 mm on static holds, recovers within 0.5 s after an occlusion, left /
right / up / down / pitch / yaw / roll all match the real object, and tracking costs well under a
frame at 60 fps alongside TD's own rendering.

## Alternative: Point2Pose

[Point2Pose](https://point2pose.github.io/) ([paper](https://arxiv.org/abs/2604.10415),
[code](https://github.com/tzuyuan/point-to-pose), BSD-3), looked at Dec 21. Model-free 6-DoF tracking
of several objects from RGB-D video, started from a few clicks per object:

- SAM2 masks the objects from the clicks; a 2D point tracker (BootsTAPIR by default, ~18 ms on a
  4090; CoTracker-based options are CC BY-NC) follows points on them; depth lifts the points to 3D;
  registration (RANSAC / SVD) gives the pose, and a graph optimizer refines poses and a per-object
  point map together. The map grows as the object turns, so spins and flips survive once the other
  sides have been seen; points reappearing after an occlusion re-acquire it. 30 Hz on an RTX 4090
  in PyTorch. A variant that uses a mesh or Gaussian splat was added Aug 2026 (not looked at yet).
- **Better than FoundationPose for us at:** no mesh needed, click-to-start (fits a manual setup),
  several objects at once, occlusion recovery, cleaner licence (to confirm per weight).
- **Worse at:** plain untextured objects (point trackers need texture); accuracy (the paper says
  it "trades some single-object pose accuracy"; no comparison numbers outside the PDF); its pose is
  in its own frame from the first frame, so driving a mesh needs a one-time alignment (the home-pose
  calibration above); motion blur on fast flicks can drop point tracks.
- **Porting:** SAM2 and the point tracker carry state between frames, which OnnxTOP doesn't support
  yet (state as extra inputs / outputs fed back each frame), and no ONNX export is mentioned. The
  geometry ports to C++ like the Tracker DAT; replace GTSAM with our own optimizer; skip the TSDF.
  Similar effort to FoundationPose (~3-4 weeks), with the risk in the tracker export instead of in
  matching preprocessing.
- **Combined, if the spike shows they fail in different places:** Point2Pose for starting and
  recovering (clicks, occlusion), FoundationPose's refiner to lock the pose to the mesh.

## Object prep (any object)

Rigid (stuff soft objects such as shoes with firm foam); the exact object that was scanned (a left
shoe is not its right); dulling spray on glossy or translucent areas, which drop out of IR depth;
the mesh merged from several scan passes (including upside down) into one watertight model.

## Risks

- **Weights licence.** If FoundationPose's weights can't be used, MegaPose is also render-and-compare,
  so the same TD side carries over.
- **Matching preprocessing exactly.** Small differences (normalization, crop scale, which way the
  position map points) degrade results without erroring. The reference tensors from step 0 are
  the guard.
- **GPU budget** with refine steps + TD's own rendering on one GPU.
- No depth camera: Depth Anything as depth is possible later, at lower accuracy.
