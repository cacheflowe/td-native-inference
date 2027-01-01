// Retargeting tracked landmarks onto a rigged skeleton: a port of python/mixamo_retarget.py and
// python/hand_retarget.py (how it works: docs/PUPPETS.md). No TouchDesigner dependency.
//
// Conventions as in the Python: TD's rotate order xyz (local = Rz * Ry * Rx, column vectors),
// matrices row-major m[row][col], Euler angles in degrees. Results agree with numpy to rounding
// (tests/test_puppet_cpp.py), not bit for bit: numpy's matrix products sum in another order.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace puppet {

using Vec3 = std::array<double, 3>;

struct Mat3 {
	double m[3][3];
	static Mat3 identity();
};

Mat3 eulerXyz(double rx, double ry, double rz);
Vec3 toEulerXyz(const Mat3& m);
Mat3 slerp(const Mat3& a, const Mat3& b, double t);

// ---------------------------------------------------------------- rig

struct BoneDef {
	std::string name;
	std::string parent;	// empty: a root
	Vec3 t{}, r{};
	double s = 1.0;		// uniform scale (a Blender armature's 100), scales the children
};

// The rest pose, with forward kinematics done once. Bones are indexed in input order; `order`
// lists them parents first (breadth first from the roots, as the Python does).
class Rig {
public:
	explicit Rig(std::vector<BoneDef> bones);

	int find(const std::string& shortName) const;	// prefix + short, or -1
	const Vec3* pos(const std::string& shortName) const;
	std::string shortName(int bone) const;			// the name without the prefix

	std::vector<BoneDef> bones;
	std::unordered_map<std::string, int> index;
	std::string prefix;		// 'mixamorig_' from the root bone ending in Hips, else ''
	std::vector<int> order;
	std::vector<int> parent;	// -1 for roots (and parents that aren't bones)
	std::vector<Mat3> restLocal, worldRot;
	std::vector<Vec3> worldPos;
	std::vector<double> worldScale;
};

// ---------------------------------------------------------------- targets

// A landmark (b empty) or the midpoint of two; on the rig, bone short names.
struct Point {
	std::string a, b;
};

struct VecSpec {
	enum class Kind { None, Pair, Head, HandDir, HandWidth, Fixed };
	Kind kind = Kind::None;
	Point from, to;		// Pair
	std::string side;	// HandDir / HandWidth: 'left' / 'right'
	Vec3 dir{};			// Fixed (rest vectors only)
};

struct Target {
	std::string bone;	// short name
	VecSpec primary, hint, restPrimary, restHint;
	bool hinge = false;	// a finger joint: bend about `axis` and spread, clamped (degrees)
	VecSpec axis;
	double bend[2] = {-180, 180}, spread[2] = {0, 0};
};

struct Blend {
	std::string bone, a, b;
	double f;
};

// limits: the knees as hinges (bend and a little sideways spread, clamped; their twist follows the
// thigh), so depth noise can't bend a knee backward or sideways. Off: the Python solver's targets.
const std::vector<Target>& mixamoTargets(bool limits = false);
const std::vector<Blend>& mixamoBlends();

using Landmarks = std::unordered_map<std::string, Vec3>;

// One Euro filter (Casiry, Roussel, Vogel 2012) on one value: cutoff (Hz) while still, rising by
// beta * speed; slopeCutoff (Hz) smooths that speed.
class OneEuro {
public:
	double step(double x, double dt, double cutoff, double beta, double slopeCutoff);
	void reset() { init_ = false; }

private:
	bool init_ = false;
	double x_ = 0.0, dx_ = 0.0;
};

// Twist smoothing: each driven bone's turn split into swing (its direction, from the primary) and
// twist (its roll about that direction, from the hint), the twist filtered on its own. A bone's
// direction comes from long, reliable segments; its roll often from short, noisy ones (the
// forearm's from the knuckle line), so the roll needs much more smoothing than the direction.
struct TwistFilter {
	double dt = 1.0 / 30.0;
	double cutoff = 0.0, beta = 0.0, slopeCutoff = 1.0;	// degrees and degrees/s for beta's speed
	// Sides ('left' / 'right', after mirroring) whose Holistic hand the table has but didn't see this
	// time: their hand-width rolls hold instead of switching to the pose model's coarse points.
	std::vector<std::string> unseenHands;
	struct State {
		OneEuro filter;
		double raw = 0.0;		// last raw twist (wrapped, degrees)
		double unwrapped = 0.0;	// raw twist made continuous
		double filtered = 0.0;
		bool init = false;
	};
	std::unordered_map<std::string, State> bones;
};

// Rotation smoothing: a One Euro filter on every bone's local rotation, as quaternions (geodesic, so no
// Euler wrap or gimbal trouble). The cutoff (Hz) rises with the bone's angular speed: `cutoff` while
// nearly still (it kills jitter), + `speed` per rad/s when moving (it keeps lag low), up to maxCutoff.
// Off when cutoff <= 0. The speed itself is low-passed at slopeCutoff (Hz).
struct RotationFilter {
	double cutoff = 0.0, speed = 0.0, slopeCutoff = 1.0, maxCutoff = 30.0;
	// Prediction lead (seconds): the output is turned ahead by the bone's smoothed angular velocity times
	// this, to make up for the pipeline's latency. Only above a small speed (slower than ~0.2 rad/s the
	// velocity is noise), and by at most maxLead radians per bone. Works with cutoff 0 too.
	double lead = 0.0, velocityCutoff = 5.0, maxLead = 0.12;
	bool active() const { return cutoff > 0.0 || lead > 0.0; }
	void reset() { bones.clear(); }
	// rotations: solve's local Euler degrees, replaced by the filtered (and led) ones. dt: seconds since
	// the last call; <= 0 or over 0.25 s passes the input through and restarts.
	// before (optional): the filtered rotations before the lead is added (the pose "now").
	void apply(std::vector<Vec3>& rotations, double dt, std::vector<Vec3>* before = nullptr);

private:
	struct State {
		std::array<double, 4> q{};	// w, x, y, z (filtered, not led)
		double speed = 0.0;			// filtered angular speed, rad/s (drives the cutoff)
		Vec3 omega{0, 0, 0};		// smoothed angular velocity of the filtered rotation, rad/s, world-frame of the parent
	};
	std::vector<State> bones;
};

// Every bone's posed position (the same forward kinematics solve does) from local Euler degrees.
std::vector<Vec3> forwardPositions(const Rig& rig, const std::vector<Vec3>& rotations);

// {bone: local Euler degrees} for every bone, aligned with rig.bones (indexed like it); bones
// outside rig.order are left at {0, 0, 0}. positions (optional): each bone's posed position.
// twist (optional, cutoff > 0): smooths each driven bone's roll (not hinges or blends).
// fix (optional): corrections for what the body tracker gets wrong, all 0 = off.
struct BodyFix {
	double lean = 0.0;		// radians of forward lean taken off the torso
	double clavicle = 0.0;	// share of an arm's lift above its rest pose that the collarbone takes
	double headPitch = 0.0;	// radians the head is tipped back (the pose model's nose sits below its ears)
	bool active() const { return lean != 0.0 || clavicle != 0.0 || headPitch != 0.0; }
};
std::vector<Vec3> solve(const Rig& rig, const Landmarks& landmarks, bool mirror, std::vector<Vec3>* positions,
	const std::vector<Target>& targets, const std::vector<Blend>& blends, TwistFilter* twist = nullptr, const BodyFix* fix = nullptr);

// Two-bone leg IK: moves a leg's ankle by `delta` (rig units, the space of solve's positions; the hip
// stays) by turning the thigh and shin, the knee bending toward where it already bends; the foot keeps
// its world orientation. `rotations` (solve's output) is edited in place. side: "Left" / "Right".
// A delta past the leg's reach is clamped to it.
void legIK(const Rig& rig, std::vector<Vec3>& rotations, const std::string& side, const Vec3& delta);

// ---------------------------------------------------------------- placement

struct ImagePoint {
	double u, v, conf;
};
using ImagePoints = std::unordered_map<std::string, ImagePoint>;
using PlaceJoints = std::vector<std::pair<std::string, std::string>>;	// (keypoint, bone short name)

const PlaceJoints& mixamoPlaceJoints();

// Root translation laying the posed character over the image (mixamo_retarget.place); nullopt
// with fewer than three joints or a fit behind the camera.
std::optional<Vec3> place(const Rig& rig, const std::vector<Vec3>& positions, const ImagePoints& image, double aspect,
	double fov, const PlaceJoints& joints);

// ---------------------------------------------------------------- proportions

// Match Proportions: the person's shoulder and hip widths and limb segments, each relative to their
// torso (mid-shoulders to mid-hips), over the rig's. The rig is reshaped in its rest pose so the
// joints the keypoints sit on (Mixamo's Arm, ForeArm, Hand, UpLeg, Leg, Foot) are as far apart as
// the person's; the torso, head and hands keep the character's size.
enum Proportion { Shoulders, Hips, UpperArm, Forearm, Thigh, Shin, NumProportions };
using Proportions = std::array<double, NumProportions>;	// person / rig; NaN = not measured

// This frame's ratios (both sides averaged), NaN where a landmark is missing.
Proportions measureProportions(const Rig& rig, const Landmarks& world);

// How a rig is reshaped, decided once from its rest pose. Each proportion stretches one bone along
// one of its local axes, so the mesh skinned to it stretches too (a femur gets longer); that bone's
// children undo the scale in their pre-transform (TD: world = parent * pre * T R S), so they move
// to the stretched position but keep their own shape. Where no bone lies along the segment (an
// arm hanging straight off the chest), the far joint is translated instead.
struct ReshapePlan {
	struct Item {
		Proportion what;
		int bone;			// the scaled bone, or the translated one
		int axis = -1;		// the scaled bone's local axis; -1: translate
		double gain = 0.0;	// scale: the axis scale is 1 + gain * (ratio - 1)
		Vec3 delta{};		// translate: the local t change per unit of (ratio - 1)
	};
	std::vector<Item> items;
	// The bones each output carries, in rig order: scale, pre-transform (the scaled bones' children)
	// and translation.
	std::vector<int> scaled, compensated, moved;
};
ReshapePlan reshapePlan(const Rig& rig);

struct Reshaped {
	std::vector<BoneDef> bones;		// the rest pose as drawn: children of scaled bones at their new t
	std::vector<Vec3> scale;		// per bone, (1, 1, 1) unless scaled
};
Reshaped reshape(const Rig& rig, const ReshapePlan& plan, const Proportions& ratios);

// ---------------------------------------------------------------- hand rigs (hand_retarget)

struct HandSpec {
	char side = 'R';	// which hand the model is
	std::vector<Target> targets;
	PlaceJoints placeJoints;
	std::string center[2];	// bones whose midpoint Center placement keeps at the origin
};

std::optional<HandSpec> handSpec(const Rig& rig);

}  // namespace puppet
