# Preparing a character for the live puppet

We drive rigged characters live from camera body tracking in TouchDesigner. Every frame, a solver
works out each joint's rotation from the tracked person and applies it to the character's skeleton;
the mesh follows through its skin weights. This page lists what a character needs so that it poses
correctly and stays fast.

## Checklist

- [ ] **One skinned mesh** (or as few as possible): see [Join the meshes](#join-the-meshes)
- [ ] Stands upright, **facing the front (+Z)**, its left side toward +X, feet on the ground
- [ ] Rest pose is a **T-pose or A-pose**: arms out to the sides, legs straight
- [ ] A **humanoid skeleton** in a single parent chain: see [Skeleton](#skeleton)
- [ ] **Clean skin weights**: each part weighted only to the bones that should move it
- [ ] Exported as **FBX** with skin and armature; **deform bones only** (no IK controls)

## Join the meshes

This is the big one for performance. Each separate skinned mesh costs a fixed amount of work every
frame, whatever its size. In the first FIT reference export, the skeleton was 126 separate mesh
objects (one per bone part). That alone took about 21 ms per frame, so the scene couldn't reach
60 fps. The same detail as one mesh costs almost nothing. Polygon count is less of a concern: about
20-30k points is fine.

- **Blender:** select all the mesh objects, then the one you want to keep last, and press **Ctrl+J**
  (Join). Vertex groups (the skin weights) and the Armature modifier carry over.
- **Maya:** select the skinned meshes, then **Skin > Combine Skinned Meshes** (or
  *Mesh > Combine*, then re-bind / copy the skin weights).

A few meshes are fine if they need different materials, but aim for one.

## Skeleton

The solver identifies bones by their **position and parent chain**, not by their names, so any
naming convention works (Mixamo, Maya `L_Hip_jnt`, Blender `thigh.L`...). It needs these
joints, each parented to the one before it:

| Part | Chain |
|---|---|
| Spine | hips -> 2 to 4 spine joints -> chest |
| Head | chest -> neck -> head -> head-top end joint |
| Each arm | chest -> shoulder / clavicle -> upper arm -> forearm -> hand |
| Each finger | hand -> 3 joints -> fingertip end joint (thumb the same) |
| Each leg | hips -> thigh -> shin -> foot -> toe -> toe end joint |

- Both legs hang off the **hips** joint, and the spine also starts there.
- **End joints** at the fingertips, toes and top of the head help the solver aim the last real joint.
- Extra joints are fine (twist bones, helper nulls, an extra spine joint). Unrecognised joints just
  hold their rest pose, so any mesh weighted only to them won't move.
- Fingers are told apart by name if they contain *thumb / index / middle / ring / pinky* (or
  *little*), otherwise by position.

## Skin weights

Weight each part to the joints that should carry it, and only those. In the FIT reference, the
right tibia was partly weighted to the **foot** joint (the left one wasn't). So whenever the foot
turned, the shin bone swung away from the knee. For a rigid model like a bone skeleton, weight
each piece 100% to a single joint.

## Export (FBX)

- **Blender:** File > Export > FBX: *Selected Objects* (the armature and the mesh), Armature:
  **Only Deform Bones** on, **Add Leaf Bones** off, Apply Transform off, Forward **-Z Forward** /
  Up **Y Up** (the Blender defaults).
- **Maya:** File > Export Selection > FBX: Animation off (we don't use baked animation), Skins on,
  **Bake Animation off**, Up Axis **Y**. Export only the deform joints and the mesh, not the control
  rig.
- Units: centimetres are fine (Mixamo uses them); anything consistent works.
- No baked animation is needed: the rest pose is what matters.

## Testing it

Drop the FBX on the **MixamoPuppet** component's FBX File parameter in TouchDesigner. Its Status
line reports the bones it found, for example "119 bones bound; 64 bones auto-mapped". It also lists
anything missing, such as "no head found" or "the character faces -Z". If a bone lands on the wrong
part, it can be corrected in the component's `mapping` table without re-exporting.
