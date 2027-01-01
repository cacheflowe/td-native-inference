#include "Retarget.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>

namespace puppet {

namespace {

constexpr double kPi = 3.141592653589793;
constexpr double kDegToRad = kPi / 180.0;	// CPython's math.radians / math.degrees constants
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kHintFade[2] = {0.05, 0.3};

Vec3 add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 mul(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
Vec3 mid(const Vec3& a, const Vec3& b) { return {(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2}; }
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3 cross(const Vec3& a, const Vec3& b) {
	return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double norm(const Vec3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
std::optional<Vec3> unit(const Vec3& v) {
	double n = norm(v);
	if (n > 1e-9) return Vec3{v[0] / n, v[1] / n, v[2] / n};
	return std::nullopt;
}

Mat3 mul(const Mat3& a, const Mat3& b) {
	Mat3 r;
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
	return r;
}
Vec3 mul(const Mat3& a, const Vec3& v) {
	return {a.m[0][0] * v[0] + a.m[0][1] * v[1] + a.m[0][2] * v[2], a.m[1][0] * v[0] + a.m[1][1] * v[1] + a.m[1][2] * v[2],
		a.m[2][0] * v[0] + a.m[2][1] * v[1] + a.m[2][2] * v[2]};
}
Mat3 transpose(const Mat3& a) {
	Mat3 r;
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[j][i];
	return r;
}
Mat3 columns(const Vec3& x, const Vec3& y, const Vec3& z) {
	return {{{x[0], y[0], z[0]}, {x[1], y[1], z[1]}, {x[2], y[2], z[2]}}};
}

using Quat = std::array<double, 4>;	// w, x, y, z

Quat normalized(Quat q) {
	double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
	return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

Quat quat(const Mat3& a) {
	const auto& m = a.m;
	double t = m[0][0] + m[1][1] + m[2][2];
	Quat q;
	if (t > 0) {
		double s = std::sqrt(t + 1.0) * 2;
		q = {0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s};
	} else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
		double s = std::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2;
		q = {(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s};
	} else if (m[1][1] > m[2][2]) {
		double s = std::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2;
		q = {(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s};
	} else {
		double s = std::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2;
		q = {(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s};
	}
	return normalized(q);
}

Mat3 matrix(const Quat& q) {
	double w = q[0], x = q[1], y = q[2], z = q[3];
	return {{{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
		{2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
		{2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}}};
}

// Shortest rotation turning direction a onto direction b.
Mat3 swing(const Vec3& from, const Vec3& to) {
	Vec3 a = unit(from).value_or(Vec3{0, 0, 0}), b = unit(to).value_or(Vec3{0, 0, 0});
	Vec3 axis = cross(a, b);
	double s = norm(axis), c = dot(a, b);
	if (s < 1e-9) {
		if (c > 0) return Mat3::identity();
		// Opposite: half a turn about any axis perpendicular to a.
		Vec3 perp = std::abs(a[0]) < 0.9 ? unit(cross(a, {1.0, 0.0, 0.0})).value_or(Vec3{0, 1, 0})
										: unit(cross(a, {0.0, 1.0, 0.0})).value_or(Vec3{0, 0, 1});
		Mat3 r;
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j) r.m[i][j] = 2.0 * perp[i] * perp[j] - (i == j ? 1.0 : 0.0);
		return r;
	}
	Vec3 k = {axis[0] / s, axis[1] / s, axis[2] / s};
	Mat3 kx = {{{0, -k[2], k[1]}, {k[2], 0, -k[0]}, {-k[1], k[0], 0}}};
	Mat3 kx2 = mul(kx, kx);
	Mat3 r;
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j) r.m[i][j] = (i == j ? 1.0 : 0.0) + s * kx.m[i][j] + (1 - c) * kx2.m[i][j];
	return r;
}

// Orthonormal frame (columns x, y, z), y along primary and x toward hint, plus the sine of the
// hint's angle to the primary.
std::optional<Mat3> frame(const Vec3& primary, const Vec3& hint, double& s) {
	s = 0.0;
	auto y = unit(primary);
	double hn = norm(hint);
	if (!y || hn < 1e-9) return std::nullopt;
	Vec3 x = sub(hint, mul(*y, dot(hint, *y)));
	s = norm(x) / hn;
	if (s < 1e-6) {
		s = 0.0;
		return std::nullopt;
	}
	double xn = norm(x);
	x = {x[0] / xn, x[1] / xn, x[2] / xn};
	return columns(x, *y, cross(x, *y));
}

Mat3 turn(const Vec3& restPrimary, const std::optional<Vec3>& restHint, const Vec3& primary,
	const std::optional<Vec3>& hint, const Mat3& base) {
	Mat3 plain = mul(swing(mul(base, restPrimary), primary), base);
	if (!hint || !restHint) return plain;
	double restS, s;
	auto restFrame = frame(restPrimary, *restHint, restS);
	auto target = frame(primary, *hint, s);
	if (!restFrame || !target) return plain;
	double weight = std::min(1.0, std::max(0.0, (std::min(s, restS) - kHintFade[0]) / (kHintFade[1] - kHintFade[0])));
	return slerp(plain, mul(*target, transpose(*restFrame)), weight);
}

Mat3 axisAngle(const Vec3& u, double radians) {
	const double c = std::cos(radians), s = std::sin(radians), t = 1 - c;
	return {{{t * u[0] * u[0] + c, t * u[0] * u[1] - s * u[2], t * u[0] * u[2] + s * u[1]},
		{t * u[0] * u[1] + s * u[2], t * u[1] * u[1] + c, t * u[1] * u[2] - s * u[0]},
		{t * u[0] * u[2] - s * u[1], t * u[1] * u[2] + s * u[0], t * u[2] * u[2] + c}}};
}

double wrapDegrees(double a) {
	a = std::fmod(a + 180.0, 360.0);
	if (a < 0) a += 360.0;
	return a - 180.0;
}

// The turn with its roll about the primary filtered: `result` = twist(about primary) * swing, where
// swing is the plain turn (the parent's turn plus the shortest swing onto the primary).
// confidence (0-1): how far this solve's measured roll is followed; 0 holds the last roll.
Mat3 smoothTwist(const Mat3& result, const Vec3& restPrimary, const Vec3& primary, const Mat3& base, const std::string& bone,
	double confidence, TwistFilter& tf) {
	const Mat3 plain = mul(swing(mul(base, restPrimary), primary), base);
	auto u = unit(primary);
	if (!u) return result;
	auto& st = tf.bones[bone];
	if (!st.init && confidence <= 0.0) return result;
	const Quat q = quat(mul(result, transpose(plain)));
	const double raw = wrapDegrees(2.0 * std::atan2(q[1] * (*u)[0] + q[2] * (*u)[1] + q[3] * (*u)[2], q[0]) * kRadToDeg);
	double input;
	if (!st.init) {
		st.init = true;
		st.unwrapped = raw;
		st.raw = raw;
		input = raw;
	} else if (confidence <= 0.0) {
		input = st.filtered;	// keep the unwrap reference: the next trusted roll continues from it
	} else {
		// Continuous with the roll shown, not the last raw one: after a hold, the measured roll
		// re-enters from where the bone is.
		st.unwrapped = st.filtered + wrapDegrees(raw - st.filtered);
		st.raw = raw;
		input = st.filtered + confidence * (st.unwrapped - st.filtered);
	}
	st.filtered = st.filter.step(input, tf.dt, tf.cutoff, tf.beta, tf.slopeCutoff);
	return mul(axisAngle(*u, st.filtered * kDegToRad), plain);
}

Mat3 hinge(const Vec3& restPrimary, const Vec3& primary, const Vec3& restAxis, const Target& t, const Mat3& base) {
	Vec3 r = unit(restPrimary).value_or(Vec3{0, 1, 0});
	auto bu = unit(cross(restAxis, r));
	if (!bu) return mul(swing(mul(base, restPrimary), primary), base);
	Vec3 b = *bu;
	Vec3 a = cross(r, b);
	Vec3 d = mul(transpose(base), unit(primary).value_or(Vec3{0, 0, 0}));
	double bend = std::atan2(dot(d, b), dot(d, r));
	double spread = std::asin(std::max(-1.0, std::min(1.0, dot(d, a))));
	bend = std::min(std::max(bend, t.bend[0] * kDegToRad), t.bend[1] * kDegToRad);
	spread = std::min(std::max(spread, t.spread[0] * kDegToRad), t.spread[1] * kDegToRad);
	Vec3 dir = add(mul(add(mul(r, std::cos(bend)), mul(b, std::sin(bend))), std::cos(spread)), mul(a, std::sin(spread)));
	return mul(base, swing(r, dir));
}

// ---------------------------------------------------------------- landmark access

class Points {
public:
	explicit Points(const Landmarks& lm) : lm_(lm) {}

	std::optional<Vec3> get(const std::string& name) const {
		auto it = lm_.find(name);
		if (it == lm_.end()) return std::nullopt;
		return it->second;
	}

	std::optional<Vec3> get(const Point& p) const {
		if (p.b.empty()) return get(p.a);
		auto a = get(p.a), b = get(p.b);
		if (!a || !b) return std::nullopt;
		return mid(*a, *b);
	}

	std::optional<Vec3> vector(const VecSpec& spec) const {
		using K = VecSpec::Kind;
		switch (spec.kind) {
			case K::Pair: {
				auto a = get(spec.from), b = get(spec.to);
				if (!a || !b) return std::nullopt;
				return sub(*b, *a);
			}
			case K::Head: {
				auto r = get("right_ear"), l = get("left_ear"), nose = get("nose");
				if (!r || !l || !nose) return std::nullopt;
				return cross(sub(*nose, mid(*r, *l)), sub(*l, *r));
			}
			case K::HandDir: {
				const std::string hand = spec.side + "_hand_";
				auto wrist = get(hand + "wrist");
				if (!wrist) wrist = get(spec.side + "_wrist");
				auto tip = get(hand + "middle_finger_mcp");
				if (!tip) tip = get(Point{spec.side + "_index", spec.side + "_pinky"});
				if (!wrist || !tip) return std::nullopt;
				return sub(*tip, *wrist);
			}
			case K::HandWidth: {
				const std::string hand = spec.side + "_hand_";
				auto a = get(hand + "pinky_mcp");
				if (!a) a = get(spec.side + "_pinky");
				auto b = get(hand + "index_finger_mcp");
				if (!b) b = get(spec.side + "_index");
				if (!a || !b) return std::nullopt;
				return sub(*b, *a);
			}
			default:
				return std::nullopt;
		}
	}

	// How much to trust a knuckle-line hint (pinky -> index knuckle): its length against the hand's
	// (wrist -> middle knuckle). Holistic's hands give about 0.55; a palm whose depth collapsed
	// gives a short line whose direction is mostly noise (the 5% lowest are under 0.27).
	// nullopt for other hints (long, reliable lines: their rolls aren't smoothed); 0 for a Holistic
	// hand the table has but didn't see.
	std::optional<double> hintConfidence(const VecSpec& hint, const TwistFilter& tf) const {
		std::string prefix;
		if (hint.kind == VecSpec::Kind::HandWidth) {
			for (const auto& side : tf.unseenHands)
				if (side == hint.side) return 0.0;
			auto width = vector(hint), length = vector(special(VecSpec::Kind::HandDir, hint.side));
			return ratioConfidence(width, length);
		}
		const std::string pinky = "pinky_mcp", index = "index_finger_mcp";
		if (hint.kind != VecSpec::Kind::Pair || !hint.from.b.empty() || !hint.to.b.empty()) return std::nullopt;
		const std::string& a = hint.from.a;
		if (a.size() < pinky.size() || a.compare(a.size() - pinky.size(), pinky.size(), pinky) != 0) return std::nullopt;
		prefix = a.substr(0, a.size() - pinky.size());
		if (hint.to.a != prefix + index) return std::nullopt;
		auto width = vector(hint), length = vector(pair(prefix + "wrist", prefix + "middle_finger_mcp"));
		return ratioConfidence(width, length);
	}

private:
	static double ratioConfidence(const std::optional<Vec3>& width, const std::optional<Vec3>& length) {
		if (!width || !length) return 0.0;
		const double l = norm(*length);
		if (l < 1e-9) return 0.0;
		return std::min(1.0, std::max(0.0, (norm(*width) / l - 0.2) / 0.25));
	}
	static VecSpec special(VecSpec::Kind kind, const std::string& side) {
		VecSpec v;
		v.kind = kind;
		v.side = side;
		return v;
	}
	static VecSpec pair(const std::string& from, const std::string& to) {
		VecSpec v;
		v.kind = VecSpec::Kind::Pair;
		v.from = {from, ""};
		v.to = {to, ""};
		return v;
	}

	const Landmarks& lm_;
};

std::optional<Vec3> restPoint(const Rig& rig, const Point& p) {
	if (p.b.empty()) {
		const Vec3* v = rig.pos(p.a);
		return v ? std::optional<Vec3>(*v) : std::nullopt;
	}
	const Vec3 *a = rig.pos(p.a), *b = rig.pos(p.b);
	if (!a || !b) return std::nullopt;
	return mid(*a, *b);
}

std::optional<Vec3> restVector(const Rig& rig, const VecSpec& spec) {
	if (spec.kind == VecSpec::Kind::Fixed) return spec.dir;
	if (spec.kind != VecSpec::Kind::Pair) return std::nullopt;
	auto a = restPoint(rig, spec.from), b = restPoint(rig, spec.to);
	if (!a || !b) return std::nullopt;
	return sub(*b, *a);
}

Landmarks mirrored(const Landmarks& lm) {
	Landmarks out;
	out.reserve(lm.size());
	for (const auto& [name, p] : lm) {
		std::string n = name;
		if (n.compare(0, 5, "left_") == 0)
			n = "right_" + n.substr(5);
		else if (n.compare(0, 6, "right_") == 0)
			n = "left_" + n.substr(6);
		out[n] = {-p[0], p[1], p[2]};
	}
	return out;
}

const Mat3* parentTurn(const Rig& rig, int bone, const std::unordered_map<std::string, Mat3>& turns) {
	for (int p = rig.parent[bone]; p >= 0; p = rig.parent[p]) {
		auto it = turns.find(rig.shortName(p));
		if (it != turns.end()) return &it->second;
	}
	return nullptr;
}

// Builders for the target tables.
VecSpec pair(const Point& from, const Point& to) {
	VecSpec v;
	v.kind = VecSpec::Kind::Pair;
	v.from = from;
	v.to = to;
	return v;
}
VecSpec pair(const std::string& from, const std::string& to) { return pair(Point{from, ""}, Point{to, ""}); }
VecSpec special(VecSpec::Kind kind, const std::string& side = "") {
	VecSpec v;
	v.kind = kind;
	v.side = side;
	return v;
}
VecSpec fixedDir(double x, double y, double z) {
	VecSpec v;
	v.kind = VecSpec::Kind::Fixed;
	v.dir = {x, y, z};
	return v;
}
Target target(const std::string& bone, VecSpec primary, VecSpec hint, VecSpec restPrimary, VecSpec restHint) {
	Target t;
	t.bone = bone;
	t.primary = std::move(primary);
	t.hint = std::move(hint);
	t.restPrimary = std::move(restPrimary);
	t.restHint = std::move(restHint);
	return t;
}

std::vector<Target> buildMixamoTargets() {
	const Point shoulders{"right_shoulder", "left_shoulder"}, hips{"right_hip", "left_hip"};
	const Point restShoulders{"RightArm", "LeftArm"}, restHips{"RightUpLeg", "LeftUpLeg"};
	std::vector<Target> t = {
		target("Hips", pair(hips, shoulders), pair("right_hip", "left_hip"), pair(restHips, restShoulders),
			pair("RightUpLeg", "LeftUpLeg")),
		target("Spine2", pair(hips, shoulders), pair("right_shoulder", "left_shoulder"), pair(restHips, restShoulders),
			pair("RightArm", "LeftArm")),
		target("Head", special(VecSpec::Kind::Head), pair("right_ear", "left_ear"), fixedDir(0, 1, 0), fixedDir(1, 0, 0)),
	};
	for (const auto& [side, mp] : {std::pair<std::string, std::string>{"Left", "left"}, {"Right", "right"}}) {
		const std::string hand = mp + "_hand_";
		t.push_back(target(side + "Arm", pair(mp + "_shoulder", mp + "_elbow"), pair(mp + "_elbow", mp + "_wrist"),
			pair(side + "Arm", side + "ForeArm"), fixedDir(0, 0, 1)));
		t.push_back(target(side + "ForeArm", pair(mp + "_elbow", mp + "_wrist"), special(VecSpec::Kind::HandWidth, mp),
			pair(side + "ForeArm", side + "Hand"), pair(side + "HandPinky1", side + "HandIndex1")));
		t.push_back(target(side + "Hand", special(VecSpec::Kind::HandDir, mp), special(VecSpec::Kind::HandWidth, mp),
			pair(side + "Hand", side + "HandMiddle1"), pair(side + "HandPinky1", side + "HandIndex1")));
		t.push_back(target(side + "UpLeg", pair(mp + "_hip", mp + "_knee"), pair(mp + "_heel", mp + "_foot_index"),
			pair(side + "UpLeg", side + "Leg"), pair(side + "Foot", side + "ToeBase")));
		t.push_back(target(side + "Leg", pair(mp + "_knee", mp + "_ankle"), pair(mp + "_heel", mp + "_foot_index"),
			pair(side + "Leg", side + "Foot"), pair(side + "Foot", side + "ToeBase")));
		t.push_back(target(side + "Foot", pair(mp + "_ankle", mp + "_foot_index"), pair("right_hip", "left_hip"),
			pair(side + "Foot", side + "ToeBase"), pair("RightUpLeg", "LeftUpLeg")));
		const VecSpec width = pair(hand + "pinky_mcp", hand + "index_finger_mcp");
		const VecSpec restWidth = pair(side + "HandPinky1", side + "HandIndex1");
		const std::pair<const char*, const char*> fingers[] = {
			{"Index", "index_finger"}, {"Middle", "middle_finger"}, {"Ring", "ring_finger"}, {"Pinky", "pinky"}};
		for (const auto& [finger, mpFinger] : fingers) {
			std::string joints[4];
			const char* names[4] = {"mcp", "pip", "dip", "tip"};
			for (int j = 0; j < 4; ++j) joints[j] = hand + mpFinger + "_" + names[j];
			for (int i = 0; i < 3; ++i) {
				const std::string bone = side + "Hand" + finger + std::to_string(i + 1);
				t.push_back(target(bone, pair(joints[i], joints[i + 1]), width,
					pair(bone, side + "Hand" + finger + std::to_string(i + 2)), restWidth));
			}
		}
		std::string thumb[4];
		const char* names[4] = {"cmc", "mcp", "ip", "tip"};
		for (int j = 0; j < 4; ++j) thumb[j] = hand + "thumb_" + names[j];
		for (int i = 0; i < 3; ++i) {
			const std::string bone = side + "HandThumb" + std::to_string(i + 1);
			t.push_back(target(bone, pair(thumb[i], thumb[i + 1]), pair(hand + "wrist", hand + "middle_finger_mcp"),
				pair(bone, side + "HandThumb" + std::to_string(i + 2)), pair(side + "Hand", side + "HandMiddle1")));
		}
	}
	return t;
}

}  // namespace

// ---------------------------------------------------------------- rotations

Mat3 Mat3::identity() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }

Mat3 eulerXyz(double rx, double ry, double rz) {
	double x = rx * kDegToRad, y = ry * kDegToRad, z = rz * kDegToRad;
	double cx = std::cos(x), sx = std::sin(x), cy = std::cos(y), sy = std::sin(y), cz = std::cos(z), sz = std::sin(z);
	return {{{cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx}, {sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx},
		{-sy, cy * sx, cy * cx}}};
}

Vec3 toEulerXyz(const Mat3& a) {
	const auto& m = a.m;
	double sy = -m[2][0], rx, ry, rz;
	if (std::abs(sy) < 0.99999) {
		rx = std::atan2(m[2][1], m[2][2]);
		ry = std::asin(sy);
		rz = std::atan2(m[1][0], m[0][0]);
	} else {	// gimbal lock: put it all in x
		rx = std::atan2(-m[1][2], m[1][1]);
		ry = std::copysign(kPi / 2, sy);
		rz = 0.0;
	}
	return {rx * kRadToDeg, ry * kRadToDeg, rz * kRadToDeg};
}

Mat3 slerp(const Mat3& a, const Mat3& b, double t) {
	if (t <= 0.0) return a;
	if (t >= 1.0) return b;
	Quat qa = quat(a), qb = quat(b);
	double d = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
	if (d < 0) {
		qb = {-qb[0], -qb[1], -qb[2], -qb[3]};
		d = -d;
	}
	Quat q;
	if (d > 0.9995) {
		for (int i = 0; i < 4; ++i) q[i] = qa[i] + t * (qb[i] - qa[i]);
	} else {
		double theta = std::acos(d), st = std::sin(theta);
		double wa = std::sin((1 - t) * theta), wb = std::sin(t * theta);
		for (int i = 0; i < 4; ++i) q[i] = (wa * qa[i] + wb * qb[i]) / st;
	}
	return matrix(normalized(q));
}

// ---------------------------------------------------------------- rig

Rig::Rig(std::vector<BoneDef> defs) : bones(std::move(defs)) {
	const int n = (int)bones.size();
	for (int i = 0; i < n; ++i) index.emplace(bones[i].name, i);
	for (const auto& b : bones) {
		const std::string suffix = "Hips";
		if (b.parent.empty() && b.name.size() >= suffix.size() &&
			b.name.compare(b.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
			prefix = b.name.substr(0, b.name.size() - suffix.size());
			break;
		}
	}
	parent.assign(n, -1);
	std::unordered_map<std::string, std::vector<int>> children;
	std::vector<int> roots;
	for (int i = 0; i < n; ++i) {
		if (bones[i].parent.empty())
			roots.push_back(i);
		else
			children[bones[i].parent].push_back(i);
	}
	std::deque<int> pending(roots.begin(), roots.end());
	while (!pending.empty()) {
		int i = pending.front();
		pending.pop_front();
		order.push_back(i);
		auto it = children.find(bones[i].name);
		if (it != children.end())
			for (int c : it->second) {
				parent[c] = i;
				pending.push_back(c);
			}
	}
	restLocal.assign(n, Mat3::identity());
	worldRot.assign(n, Mat3::identity());
	worldPos.assign(n, Vec3{0, 0, 0});
	worldScale.assign(n, 1.0);
	for (int i : order) {
		const auto& b = bones[i];
		restLocal[i] = eulerXyz(b.r[0], b.r[1], b.r[2]);
		const int p = parent[i];
		if (p < 0) {
			worldRot[i] = restLocal[i];
			worldPos[i] = b.t;
			worldScale[i] = b.s;
		} else {
			worldRot[i] = mul(worldRot[p], restLocal[i]);
			worldPos[i] = add(worldPos[p], mul(mul(worldRot[p], b.t), worldScale[p]));
			worldScale[i] = worldScale[p] * b.s;
		}
	}
}

int Rig::find(const std::string& shortName) const {
	auto it = index.find(prefix + shortName);
	return it == index.end() ? -1 : it->second;
}

const Vec3* Rig::pos(const std::string& shortName) const {
	int i = find(shortName);
	return i < 0 ? nullptr : &worldPos[i];
}

std::string Rig::shortName(int bone) const {
	const std::string& n = bones[bone].name;
	return n.size() >= prefix.size() ? n.substr(prefix.size()) : std::string();
}

// ---------------------------------------------------------------- solve

const std::vector<Target>& mixamoTargets(bool limits) {
	static const std::vector<Target> targets = buildMixamoTargets();
	static const std::vector<Target> limited = [] {
		std::vector<Target> t = buildMixamoTargets();
		for (Target& target : t) {
			if (target.bone != "LeftLeg" && target.bone != "RightLeg") continue;
			// The knee bends about the character's left-right axis: cross(+X, the shin pointing
			// down) is backward, so a positive bend is flexion.
			target.hinge = true;
			target.axis = fixedDir(1, 0, 0);
			target.bend[0] = -5;
			target.bend[1] = 150;
			target.spread[0] = -10;
			target.spread[1] = 10;
		}
		return t;
	}();
	return limits ? limited : targets;
}

const std::vector<Blend>& mixamoBlends() {
	static const std::vector<Blend> blends = {
		{"Spine", "Hips", "Spine2", 1.0 / 3}, {"Spine1", "Hips", "Spine2", 2.0 / 3}, {"Neck", "Spine2", "Head", 0.5}};
	return blends;
}

double OneEuro::step(double x, double dt, double cutoff, double beta, double slopeCutoff) {
	auto alpha = [dt](double fc) {
		const double tau = 1.0 / (2.0 * kPi * fc);
		return 1.0 / (1.0 + tau / dt);
	};
	if (!init_) {
		init_ = true;
		x_ = x;
		dx_ = 0.0;
		return x;
	}
	const double dx = (x - x_) / dt;
	dx_ += alpha(slopeCutoff) * (dx - dx_);
	x_ += alpha(cutoff + beta * std::abs(dx_)) * (x - x_);
	return x_;
}

std::vector<Vec3> solve(const Rig& rig, const Landmarks& landmarks, bool mirror, std::vector<Vec3>* positions,
	const std::vector<Target>& targets, const std::vector<Blend>& blends, TwistFilter* twist, const BodyFix* fix) {
	Landmarks flipped;
	if (mirror) flipped = mirrored(landmarks);
	const Points points(mirror ? flipped : landmarks);
	std::unordered_map<std::string, Mat3> turns;
	const Mat3 eye = Mat3::identity();
	for (const Target& t : targets) {
		const int bone = rig.find(t.bone);
		if (bone < 0) continue;
		auto p = points.vector(t.primary), h = points.vector(t.hint);
		auto rp = restVector(rig, t.restPrimary), rh = restVector(rig, t.restHint);
		if (!p || !rp || !unit(*p)) continue;
		if (fix && fix->active()) {
			const bool torso = t.bone == "Hips" || t.bone == "Spine2";
			const double back = torso ? fix->lean : t.bone == "Head" ? fix->headPitch : 0.0;
			auto across = points.vector({VecSpec::Kind::Pair, Point{t.bone == "Head" ? "right_ear" : "right_shoulder"},
				Point{t.bone == "Head" ? "left_ear" : "left_shoulder"}});
			// About the body's own left-right line, so it also holds for someone who stands turned.
			if (back != 0.0 && across) {
				if (torso) (*across)[1] = 0.0;
				if (auto axis = unit(*across)) p = mul(axisAngle(*axis, -back), *p);
			}
			// The collarbone takes a share of the lift, so a raised arm doesn't crush the shoulder.
			if (fix->clavicle > 0.0 && (t.bone == "LeftArm" || t.bone == "RightArm")) {
				const bool left = t.bone == "LeftArm";
				const std::string collar = left ? "LeftShoulder" : "RightShoulder";
				auto chest = turns.find("Spine2");
				if (rig.find(collar) >= 0 && chest != turns.end()) {
					const Vec3 inChest = mul(transpose(chest->second), *unit(*p));
					const double lift = std::asin(std::clamp(inChest[1], -1.0, 1.0)) - std::asin(std::clamp((*unit(*rp))[1], -1.0, 1.0));
					const Mat3 raised = mul(chest->second, axisAngle({0, 0, 1}, (left ? 1.0 : -1.0) * std::max(0.0, lift) * fix->clavicle));
					turns[collar] = raised;
				}
			}
		}
		const Mat3* base = parentTurn(rig, bone, turns);
		if (t.hinge) {
			auto axis = restVector(rig, t.axis);
			turns[t.bone] = hinge(*rp, *p, axis.value_or(Vec3{0, 0, 0}), t, base ? *base : eye);
			continue;
		}
		turns[t.bone] = turn(*rp, rh, *p, h, base ? *base : eye);
		if (twist && twist->cutoff > 0.0) {
			auto confidence = points.hintConfidence(t.hint, *twist);
			if (confidence)
				turns[t.bone] = smoothTwist(turns[t.bone], *rp, *p, base ? *base : eye, t.bone, h ? *confidence : 0.0, *twist);
		}
	}
	for (const Blend& b : blends) {
		if (rig.find(b.bone) < 0) continue;
		auto a = turns.find(b.a), c = turns.find(b.b);
		if (a != turns.end() && c != turns.end()) turns[b.bone] = slerp(a->second, c->second, b.f);
	}

	const int n = (int)rig.bones.size();
	std::vector<Mat3> world(n, eye);
	std::vector<Vec3> out(n, Vec3{0, 0, 0});
	if (positions) positions->assign(n, Vec3{0, 0, 0});
	for (int i : rig.order) {
		const int p = rig.parent[i];
		const Mat3& parentWorld = p >= 0 ? world[p] : eye;
		auto it = turns.find(rig.shortName(i));
		Mat3 local;
		if (it != turns.end()) {
			world[i] = mul(it->second, rig.worldRot[i]);
			local = mul(transpose(parentWorld), world[i]);
		} else {
			local = rig.restLocal[i];
			world[i] = mul(parentWorld, local);
		}
		out[i] = toEulerXyz(local);
		if (positions) {
			const Vec3& t = rig.bones[i].t;
			(*positions)[i] = p >= 0 ? add((*positions)[p], mul(mul(parentWorld, t), rig.worldScale[p])) : t;
		}
	}
	return out;
}

std::vector<Vec3> forwardPositions(const Rig& rig, const std::vector<Vec3>& rot) {
	const Mat3 eye = Mat3::identity();
	const int n = (int)rig.bones.size();
	std::vector<Mat3> world(n, eye);
	std::vector<Vec3> pos(n, Vec3{0, 0, 0});
	if ((int)rot.size() != n) return pos;
	for (int i : rig.order) {
		const int p = rig.parent[i];
		const Mat3& parentWorld = p >= 0 ? world[p] : eye;
		world[i] = mul(parentWorld, eulerXyz(rot[i][0], rot[i][1], rot[i][2]));
		const Vec3& t = rig.bones[i].t;
		pos[i] = p >= 0 ? add(pos[p], mul(mul(parentWorld, t), rig.worldScale[p])) : t;
	}
	return pos;
}

void RotationFilter::apply(std::vector<Vec3>& rot, double dt, std::vector<Vec3>* beforeLead) {
	if (beforeLead) *beforeLead = rot;
	if (!active()) return;
	const bool fresh = bones.size() != rot.size() || dt <= 0.0 || dt > 0.25;
	if (fresh) bones.assign(rot.size(), State{});
	const double pi = 3.14159265358979323846;
	auto alpha = [&](double hz) { return 1.0 / (1.0 + 1.0 / (2.0 * pi * hz * dt)); };
	for (size_t i = 0; i < rot.size(); ++i) {
		State& s = bones[i];
		Quat raw = quat(eulerXyz(rot[i][0], rot[i][1], rot[i][2]));
		if (fresh || (s.q[0] == 0 && s.q[1] == 0 && s.q[2] == 0 && s.q[3] == 0)) {
			s.q = raw;
			s.speed = 0.0;
			s.omega = {0, 0, 0};
			if (beforeLead) (*beforeLead)[i] = rot[i];
			continue;
		}
		double d = s.q[0] * raw[0] + s.q[1] * raw[1] + s.q[2] * raw[2] + s.q[3] * raw[3];
		if (d < 0) {	// the same rotation, the near side
			for (double& c : raw) c = -c;
			d = -d;
		}
		const double angle = 2.0 * std::acos(std::min(1.0, d));
		const Quat before = s.q;
		if (cutoff > 0.0) {
			s.speed += alpha(slopeCutoff) * (angle / dt - s.speed);
			const double a = alpha(std::min(cutoff + speed * s.speed, maxCutoff));
			Quat q;	// nlerp: the angles between frames are small
			for (int k = 0; k < 4; ++k) q[k] = s.q[k] + a * (raw[k] - s.q[k]);
			s.q = normalized(q);
		} else {
			s.q = raw;
		}
		if (lead <= 0.0) {
			if (cutoff > 0.0) rot[i] = toEulerXyz(matrix(s.q));
			if (beforeLead) (*beforeLead)[i] = rot[i];
			continue;
		}
		if (beforeLead) (*beforeLead)[i] = toEulerXyz(matrix(s.q));
		// Angular velocity of the filtered rotation this frame: the turn from `before` to s.q, as a rotation
		// vector (parent frame), smoothed.
		const Quat& a = before;
		const Quat& b = s.q;
		const double w = b[0] * a[0] + b[1] * a[1] + b[2] * a[2] + b[3] * a[3];			// b * conj(a)
		Quat t = {w, a[0] * b[1] - b[0] * a[1] + (b[3] * a[2] - b[2] * a[3]), a[0] * b[2] - b[0] * a[2] + (b[1] * a[3] - b[3] * a[1]),
			a[0] * b[3] - b[0] * a[3] + (b[2] * a[1] - b[1] * a[2])};
		if (t[0] < 0)
			for (double& c : t) c = -c;
		const double sine = std::sqrt(t[1] * t[1] + t[2] * t[2] + t[3] * t[3]);
		const double turn = 2.0 * std::atan2(sine, t[0]);
		Vec3 v{0, 0, 0};
		if (sine > 1e-12)
			for (int k = 0; k < 3; ++k) v[k] = t[k + 1] / sine * turn / dt;
		const double av = alpha(velocityCutoff);
		for (int k = 0; k < 3; ++k) s.omega[k] += av * (v[k] - s.omega[k]);
		const double speedNow = norm(s.omega);
		const double gate = std::min(1.0, std::max(0.0, (speedNow - 0.2) / 0.8));	// ramps in from 0.2 to 1 rad/s
		const double ahead = std::min(speedNow * lead * gate, maxLead);
		Quat out = s.q;
		if (speedNow > 1e-9 && ahead > 0.0) {
			const double half = ahead / 2.0, sn = std::sin(half) / speedNow;
			const Quat r = {std::cos(half), s.omega[0] * sn, s.omega[1] * sn, s.omega[2] * sn};	// rotation by `ahead` about omega
			out = normalized({r[0] * s.q[0] - r[1] * s.q[1] - r[2] * s.q[2] - r[3] * s.q[3],
				r[0] * s.q[1] + r[1] * s.q[0] + r[2] * s.q[3] - r[3] * s.q[2],
				r[0] * s.q[2] - r[1] * s.q[3] + r[2] * s.q[0] + r[3] * s.q[1],
				r[0] * s.q[3] + r[1] * s.q[2] - r[2] * s.q[1] + r[3] * s.q[0]});
		}
		rot[i] = toEulerXyz(matrix(out));
	}
}

void legIK(const Rig& rig, std::vector<Vec3>& rot, const std::string& side, const Vec3& delta) {
	const int hip = rig.find(side + "UpLeg"), knee = rig.find(side + "Leg"), ankle = rig.find(side + "Foot");
	if (hip < 0 || knee < 0 || ankle < 0 || rig.parent[knee] != hip || rig.parent[ankle] != knee) return;
	if (norm(delta) < 1e-9 || rot.size() != rig.bones.size()) return;
	const Mat3 eye = Mat3::identity();
	const int n = (int)rig.bones.size();
	std::vector<Mat3> world(n, eye);
	std::vector<Vec3> pos(n, Vec3{0, 0, 0});
	for (int i : rig.order) {
		const int p = rig.parent[i];
		const Mat3& parentWorld = p >= 0 ? world[p] : eye;
		world[i] = mul(parentWorld, eulerXyz(rot[i][0], rot[i][1], rot[i][2]));
		const Vec3& t = rig.bones[i].t;
		pos[i] = p >= 0 ? add(pos[p], mul(mul(parentWorld, t), rig.worldScale[p])) : t;
	}
	const Vec3 H = pos[hip], K = pos[knee], A = pos[ankle];
	const double l1 = norm(sub(K, H)), l2 = norm(sub(A, K));
	if (l1 < 1e-9 || l2 < 1e-9) return;
	Vec3 toTarget = sub(add(A, delta), H);
	double reach = norm(toTarget);
	if (reach < 1e-9) return;
	const Vec3 u = mul(toTarget, 1.0 / reach);
	reach = std::min(std::max(reach, std::abs(l1 - l2) + 1e-4 * (l1 + l2)), (l1 + l2) * 0.9999);
	// The knee stays on the side it bends toward now (the thigh's offset from the hip-to-target line).
	const Vec3 kh = sub(K, H);
	auto pole = unit(sub(kh, mul(u, dot(kh, u))));
	if (!pole || norm(sub(kh, mul(u, dot(kh, u)))) < 1e-4 * l1)	// a straight leg: bend toward the camera
		pole = unit(sub(Vec3{0, 0, 1}, mul(u, u[2])));
	if (!pole) return;
	const double a = (l1 * l1 - l2 * l2 + reach * reach) / (2.0 * reach);
	const double h = std::sqrt(std::max(0.0, l1 * l1 - a * a));
	const Vec3 newKnee = add(H, add(mul(u, a), mul(*pole, h)));
	const Vec3 newAnkle = add(H, mul(u, reach));
	const Mat3 turnThigh = swing(kh, sub(newKnee, H));
	const Mat3 thigh = mul(turnThigh, world[hip]);
	const Mat3 turnShin = swing(mul(turnThigh, sub(A, K)), sub(newAnkle, newKnee));
	const Mat3 shin = mul(turnShin, mul(turnThigh, world[knee]));
	const int up = rig.parent[hip];
	rot[hip] = toEulerXyz(mul(transpose(up >= 0 ? world[up] : eye), thigh));
	rot[knee] = toEulerXyz(mul(transpose(thigh), shin));
	rot[ankle] = toEulerXyz(mul(transpose(shin), world[ankle]));	// the foot keeps its world orientation
}

// ---------------------------------------------------------------- placement

const PlaceJoints& mixamoPlaceJoints() {
	static const PlaceJoints joints = [] {
		PlaceJoints j;
		for (const auto& [side, mp] : {std::pair<std::string, std::string>{"Left", "left"}, {"Right", "right"}})
			for (const auto& [joint, bone] : {std::pair<std::string, std::string>{"shoulder", "Arm"}, {"elbow", "ForeArm"},
					 {"wrist", "Hand"}, {"hip", "UpLeg"}, {"knee", "Leg"}, {"ankle", "Foot"}})
				j.emplace_back(mp + "_" + joint, side + bone);
		return j;
	}();
	return joints;
}

std::optional<Vec3> place(const Rig& rig, const std::vector<Vec3>& positions, const ImagePoints& image, double aspect,
	double fov, const PlaceJoints& joints) {
	const double tanH = std::tan(fov * kDegToRad / 2);
	const double tanV = tanH / aspect;
	// Normal equations of the weighted least squares (3 unknowns).
	double ata[3][3] = {}, atb[3] = {};
	int rows = 0;
	for (const auto& [name, shortName] : joints) {
		auto it = image.find(name);
		const int bone = rig.find(shortName);
		if (it == image.end() || bone < 0 || bone >= (int)positions.size() || it->second.conf <= 0.0) continue;
		const Vec3& q = positions[bone];
		const double w = std::sqrt(it->second.conf);
		const double ndcs[2] = {2 * it->second.u - 1, 2 * it->second.v - 1}, tans[2] = {tanH, tanV};
		for (int axis = 0; axis < 2; ++axis) {
			// x_ndc * tan * -(qz + tz) = qx + tx, linear in t; the same for y.
			double row[3] = {0.0, 0.0, -ndcs[axis] * tans[axis]};
			row[axis] = -1.0;
			for (double& c : row) c *= w;
			const double rhs = (q[axis] + ndcs[axis] * tans[axis] * q[2]) * w;
			for (int i = 0; i < 3; ++i) {
				for (int j = 0; j < 3; ++j) ata[i][j] += row[i] * row[j];
				atb[i] += row[i] * rhs;
			}
			++rows;
		}
	}
	if (rows < 6) return std::nullopt;
	// Gaussian elimination with partial pivoting.
	double a[3][4];
	for (int i = 0; i < 3; ++i) {
		for (int j = 0; j < 3; ++j) a[i][j] = ata[i][j];
		a[i][3] = atb[i];
	}
	for (int c = 0; c < 3; ++c) {
		int pivot = c;
		for (int r = c + 1; r < 3; ++r)
			if (std::abs(a[r][c]) > std::abs(a[pivot][c])) pivot = r;
		if (std::abs(a[pivot][c]) < 1e-300) return std::nullopt;
		if (pivot != c)
			for (int j = 0; j < 4; ++j) std::swap(a[c][j], a[pivot][j]);
		for (int r = c + 1; r < 3; ++r) {
			double f = a[r][c] / a[c][c];
			for (int j = c; j < 4; ++j) a[r][j] -= f * a[c][j];
		}
	}
	Vec3 t;
	for (int i = 2; i >= 0; --i) {
		double s = a[i][3];
		for (int j = i + 1; j < 3; ++j) s -= a[i][j] * t[j];
		t[i] = s / a[i][i];
	}
	if (!(t[2] < 0)) return std::nullopt;	// behind the camera: no usable fit
	return t;
}

// ---------------------------------------------------------------- proportions

namespace {

// Per proportion: the person's two landmarks (left side; widths: left and right) and the rig's two
// bones, short names; limbs are measured on both sides.
struct Segment {
	const char *a, *b, *boneA, *boneB;
	bool width;
};
const Segment kSegments[NumProportions] = {
	{"left_shoulder", "right_shoulder", "LeftArm", "RightArm", true},
	{"left_hip", "right_hip", "LeftUpLeg", "RightUpLeg", true},
	{"shoulder", "elbow", "Arm", "ForeArm", false},
	{"elbow", "wrist", "ForeArm", "Hand", false},
	{"hip", "knee", "UpLeg", "Leg", false},
	{"knee", "ankle", "Leg", "Foot", false},
};


}  // namespace

Proportions measureProportions(const Rig& rig, const Landmarks& world) {
	Proportions out;
	out.fill(std::numeric_limits<double>::quiet_NaN());
	auto lm = [&](const std::string& n) { auto it = world.find(n); return it == world.end() ? nullptr : &it->second; };
	const Vec3 *ls = lm("left_shoulder"), *rs = lm("right_shoulder"), *lh = lm("left_hip"), *rh = lm("right_hip");
	const Vec3 *bls = rig.pos("LeftArm"), *brs = rig.pos("RightArm"), *blh = rig.pos("LeftUpLeg"), *brh = rig.pos("RightUpLeg");
	if (!ls || !rs || !lh || !rh || !bls || !brs || !blh || !brh) return out;
	const double torso = norm(sub(mid(*ls, *rs), mid(*lh, *rh)));
	const double rigTorso = norm(sub(mid(*bls, *brs), mid(*blh, *brh)));
	if (torso <= 1e-9 || rigTorso <= 1e-9) return out;
	for (int k = 0; k < NumProportions; ++k) {
		const Segment& s = kSegments[k];
		double person = 0.0, rigLength = 0.0;
		int sides = 0;
		for (const char* side : {"Left", "Right"}) {
			const std::string mp = side[0] == 'L' ? "left_" : "right_";
			const Vec3 *a = lm(s.width ? s.a : mp + s.a), *b = lm(s.width ? s.b : mp + s.b);
			const Vec3 *ra = rig.pos(s.width ? s.boneA : side + std::string(s.boneA));
			const Vec3 *rb = rig.pos(s.width ? s.boneB : side + std::string(s.boneB));
			if (!a || !b || !ra || !rb) continue;
			person += norm(sub(*a, *b));
			rigLength += norm(sub(*ra, *rb));
			++sides;
			if (s.width) break;
		}
		if (sides && rigLength > 1e-9) out[k] = (person / torso) / (rigLength / rigTorso);
	}
	return out;
}

namespace {

// The child of `top` on the way down to `bone` (bone itself when it is a direct child), or -1.
int childToward(const Rig& rig, int top, int bone) {
	for (int i = bone; i >= 0; i = rig.parent[i])
		if (rig.parent[i] == top) return i;
	return -1;
}

Vec3 axisOf(const Mat3& m, int a) { return {m.m[0][a], m.m[1][a], m.m[2][a]}; }

// The local axis of `bone` most along `dir` (world), and that alignment.
std::pair<int, double> alongAxis(const Rig& rig, int bone, const Vec3& dir) {
	int best = 0;
	double align = 0.0;
	for (int a = 0; a < 3; ++a) {
		const double d = std::abs(dot(axisOf(rig.worldRot[bone], a), dir));
		if (d > align) align = d, best = a;
	}
	return {best, align};
}

Vec3 unitOr0(const Vec3& v) {
	const double n = norm(v);
	return n > 1e-12 ? mul(v, 1.0 / n) : Vec3{0, 0, 0};
}

// The far joint translated by `d` (world, per unit of ratio - 1), in its parent's frame.
std::optional<ReshapePlan::Item> translateItem(const Rig& rig, Proportion what, int bone, const Vec3& d) {
	const int p = rig.parent[bone];
	if (p < 0) return std::nullopt;
	const double s = rig.worldScale[p] != 0.0 ? rig.worldScale[p] : 1.0;
	ReshapePlan::Item item{what, bone};
	item.delta = mul(mul(transpose(rig.worldRot[p]), d), 1.0 / s);
	return item;
}

}  // namespace

ReshapePlan reshapePlan(const Rig& rig) {
	ReshapePlan plan;
	const int n = (int)rig.bones.size();
	std::vector<int> children(n, 0);
	for (int i = 0; i < n; ++i)
		if (rig.parent[i] >= 0) ++children[rig.parent[i]];
	auto add = [&](std::optional<ReshapePlan::Item> item) {
		if (item) plan.items.push_back(*item);
	};
	// Widths. Hips: the Hips bone stretches sideways, carrying both legs. Shoulders: each arm's own
	// parent (a clavicle) stretches, when the arm is its only child; else the arm moves.
	for (Proportion what : {Hips, Shoulders}) {
		const int l = rig.find(what == Hips ? "LeftUpLeg" : "LeftArm");
		const int r = rig.find(what == Hips ? "RightUpLeg" : "RightArm");
		if (l < 0 || r < 0) continue;
		const Vec3 lateral = unitOr0(sub(rig.worldPos[l], rig.worldPos[r]));
		const Vec3 c = mid(rig.worldPos[l], rig.worldPos[r]);
		const int hips = rig.find("Hips");
		if (what == Hips && hips >= 0) {
			const int cl = childToward(rig, hips, l), cr = childToward(rig, hips, r);
			const auto [axis, align] = alongAxis(rig, hips, lateral);
			double h = 0.0, reach = 0.0;
			if (cl >= 0 && cr >= 0)
				for (int side = 0; side < 2; ++side) {
					const int bone = side ? r : l, child = side ? cr : cl;
					const Vec3 out = mul(lateral, side ? -1.0 : 1.0);
					h += dot(sub(rig.worldPos[bone], c), out);
					reach += dot(axisOf(rig.worldRot[hips], axis), out) * rig.bones[child].t[axis] * rig.worldScale[hips];
				}
			if (cl >= 0 && cr >= 0 && align > 0.8 && h > 0 && reach > 0.3 * h) {
				ReshapePlan::Item item{Hips, hips};
				item.axis = axis;
				item.gain = h / reach;
				plan.items.push_back(item);
				continue;
			}
		}
		for (int side = 0; side < 2; ++side) {
			const int bone = side ? r : l;
			const Vec3 out = mul(lateral, side ? -1.0 : 1.0);
			const double h = dot(sub(rig.worldPos[bone], c), out);
			const int p = rig.parent[bone];
			if (what == Shoulders && p >= 0 && children[p] == 1) {
				const auto [axis, align] = alongAxis(rig, p, lateral);
				const double reach = dot(axisOf(rig.worldRot[p], axis), out) * rig.bones[bone].t[axis] * rig.worldScale[p];
				if (align > 0.8 && h > 0 && reach > 0.3 * h) {
					ReshapePlan::Item item{Shoulders, p};
					item.axis = axis;
					item.gain = h / reach;
					plan.items.push_back(item);
					continue;
				}
			}
			add(translateItem(rig, what, bone, mul(out, h)));
		}
	}
	// Limbs: the near joint's bone stretches along the segment.
	for (Proportion what : {UpperArm, Forearm, Thigh, Shin})
		for (const char* side : {"Left", "Right"}) {
			const Segment& seg = kSegments[what];
			const int a = rig.find(side + std::string(seg.boneA)), b = rig.find(side + std::string(seg.boneB));
			if (a < 0 || b < 0) continue;
			const Vec3 d = sub(rig.worldPos[b], rig.worldPos[a]);
			const int child = childToward(rig, a, b);
			if (child >= 0) {
				const auto [axis, align] = alongAxis(rig, a, unitOr0(d));
				const double reach = std::abs(rig.bones[child].t[axis]) * rig.worldScale[a];
				if (align > 0.9 && reach > 1e-9) {
					ReshapePlan::Item item{what, a};
					item.axis = axis;
					item.gain = norm(d) / reach;
					plan.items.push_back(item);
					continue;
				}
			}
			add(translateItem(rig, what, b, d));
		}
	std::vector<char> scaled(n, 0), moved(n, 0);
	for (const auto& item : plan.items) (item.axis >= 0 ? scaled : moved)[item.bone] = 1;
	for (int i : rig.order) {
		if (scaled[i]) plan.scaled.push_back(i);
		if (rig.parent[i] >= 0 && scaled[rig.parent[i]]) plan.compensated.push_back(i);
		if (moved[i]) plan.moved.push_back(i);
	}
	return plan;
}

Reshaped reshape(const Rig& rig, const ReshapePlan& plan, const Proportions& ratios) {
	Reshaped out{rig.bones, std::vector<Vec3>(rig.bones.size(), Vec3{1, 1, 1})};
	for (const auto& item : plan.items) {
		const double k = ratios[item.what] > 0 ? ratios[item.what] : 1.0;
		if (item.axis >= 0)
			out.scale[item.bone][item.axis] = std::min(std::max(1.0 + item.gain * (k - 1.0), 0.25), 4.0);
		else
			out.bones[item.bone].t = add(out.bones[item.bone].t, mul(item.delta, k - 1.0));
	}
	for (int i : plan.compensated) {
		const Vec3& s = out.scale[rig.parent[i]];
		for (int a = 0; a < 3; ++a) out.bones[i].t[a] *= s[a];
	}
	return out;
}

// ---------------------------------------------------------------- hand rigs

std::optional<HandSpec> handSpec(const Rig& rig) {
	for (char side : {'R', 'L'}) {
		const std::string s = std::string("_") + side;
		if (!rig.index.count("hand" + s) || !rig.index.count("pulse" + s)) continue;
		HandSpec spec;
		spec.side = side;
		spec.center[0] = "hand" + s;
		spec.center[1] = "middle_01" + s;
		const VecSpec width = pair("pinky_mcp", "index_finger_mcp");
		const VecSpec restWidth = pair("pinky_01" + s, "index_01" + s);
		// Fingers bend about the knuckle line; pinky -> index on a right hand puts cross(axis,
		// finger) on the palm side, so a positive bend curls the finger in.
		const VecSpec axis = side == 'R' ? restWidth : pair("index_01" + s, "pinky_01" + s);
		spec.targets.push_back(
			target("pulse" + s, pair("wrist", "middle_finger_mcp"), width, pair("hand" + s, "middle_01" + s), restWidth));
		static const double limits[3][4] = {{-30, 95, -25, 25}, {-5, 115, 0, 0}, {-5, 90, 0, 0}};
		const std::pair<const char*, const char*> fingers[] = {
			{"index", "index_finger"}, {"middle", "middle_finger"}, {"ring", "ring_finger"}, {"pinky", "pinky"}};
		for (const auto& [finger, mp] : fingers) {
			const char* names[4] = {"mcp", "pip", "dip", "tip"};
			std::string joints[4], rest[4];
			for (int j = 0; j < 4; ++j) joints[j] = std::string(mp) + "_" + names[j];
			for (int j = 0; j < 3; ++j) rest[j] = std::string(finger) + "_0" + std::to_string(j + 1) + s;
			rest[3] = std::string(finger) + "_03" + s + "_end";
			for (int i = 0; i < 3; ++i) {
				Target t = target(rest[i], pair(joints[i], joints[i + 1]), width, pair(rest[i], rest[i + 1]), restWidth);
				t.hinge = true;
				t.axis = axis;
				t.bend[0] = limits[i][0];
				t.bend[1] = limits[i][1];
				t.spread[0] = limits[i][2];
				t.spread[1] = limits[i][3];
				spec.targets.push_back(t);
			}
		}
		// Thumb: metacarpal, proximal, then the distal phalanx in two bones (both ip -> tip); rolled
		// by the palm's length.
		const std::pair<const char*, const char*> segments[4] = {
			{"thumb_cmc", "thumb_mcp"}, {"thumb_mcp", "thumb_ip"}, {"thumb_ip", "thumb_tip"}, {"thumb_ip", "thumb_tip"}};
		const std::string bones[4] = {"thumb_base" + s, "thumb_01" + s, "thumb_02" + s, "thumb_03" + s};
		const std::pair<std::string, std::string> rest[4] = {{"thumb_base" + s, "thumb_01" + s},
			{"thumb_01" + s, "thumb_02" + s}, {"thumb_02" + s, "thumb_03" + s + "_end"}, {"thumb_02" + s, "thumb_03" + s + "_end"}};
		for (int i = 0; i < 4; ++i)
			spec.targets.push_back(target(bones[i], pair(segments[i].first, segments[i].second),
				pair("wrist", "middle_finger_mcp"), pair(rest[i].first, rest[i].second), pair("hand" + s, "middle_01" + s)));
		spec.placeJoints = {{"wrist", "hand" + s}, {"thumb_cmc", "thumb_base" + s}, {"thumb_mcp", "thumb_01" + s},
			{"thumb_ip", "thumb_02" + s}, {"thumb_tip", "thumb_03" + s + "_end"}};
		for (const auto& [finger, mp] : fingers) {
			const std::string f(finger), m(mp);
			spec.placeJoints.insert(spec.placeJoints.end(), {{m + "_mcp", f + "_01" + s}, {m + "_pip", f + "_02" + s},
				{m + "_dip", f + "_03" + s}, {m + "_tip", f + "_03" + s + "_end"}});
		}
		return spec;
	}
	return std::nullopt;
}

}  // namespace puppet
