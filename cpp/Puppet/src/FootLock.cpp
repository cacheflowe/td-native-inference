#include "FootLock.h"

#include <algorithm>
#include <cmath>

namespace puppet {

namespace {
using V3 = std::array<double, 3>;
double norm(const V3& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
}  // namespace

void FootLock::reset() {
	feet_ = {};
	shift_ = shiftV_ = 0.0;
	haveLast_ = false;
	last_ = {};
}

FootOutput FootLock::stepContact(Contact& c, const V3& p, double dt, bool enabled) {
	const FootLockParams& k = params_;
	const V3 velocity = c.haveInput ? V3{(p[0] - c.input[0]) / dt, (p[1] - c.input[1]) / dt, (p[2] - c.input[2]) / dt}
									: V3{0, 0, 0};
	c.input = p;
	c.haveInput = true;
	c.speed += (1.0 - std::exp(-dt / k.speedTau)) * (norm(velocity) - c.speed);
	// Displacement over the window: robust to per-frame jitter (the quick speed above is for release).
	c.clock += dt;
	c.history.emplace_back(c.clock, p);
	while (c.history.size() > 1 && c.clock - c.history[1].first >= k.speedWindow) c.history.pop_front();
	const double span = c.clock - c.history.front().first;
	c.windowSpeed = span >= 0.5 * k.speedWindow ? norm(sub(p, c.history.front().second)) / span : c.speed;
	// Evidence comes from the input, never from where the lock holds the foot.
	c.candidate = (enabled && p[1] > k.lowY && p[1] < k.highY && c.windowSpeed < k.startSpeed) ? c.candidate + dt : 0.0;

	bool locked = c.locked;
	if (!locked && c.candidate >= k.startTime) locked = true;
	if (locked && (!enabled || p[1] > k.releaseY || c.speed > k.releaseSpeed ||
					  (c.locked && norm(sub(p, c.anchor)) > k.releaseDistance)))
		locked = false;

	// Hermite blend from the free input to the anchor (and back), inheriting offset and its velocity.
	const V3 base = c.locked ? c.anchor : p;
	const V3 baseV = c.locked ? V3{0, 0, 0} : velocity;
	const double duration = k.blendTime;
	c.age += dt;
	const double t = std::min(1.0, c.age / duration);
	const double h0 = 2 * t * t * t - 3 * t * t + 1, h1 = t * t * t - 2 * t * t + t;
	const double d0 = (6 * t * t - 6 * t) / duration, d1 = 3 * t * t - 4 * t + 1;
	V3 value, speed;
	for (int i = 0; i < 3; ++i) {
		value[i] = base[i] + h0 * c.offset[i] + h1 * duration * c.offsetV[i];
		speed[i] = baseV[i] + d0 * c.offset[i] + d1 * c.offsetV[i];
	}
	if (locked != c.locked) {
		c.locked = locked;
		if (locked) {
			c.anchor = p;
			c.anchor[1] = 0.0;	// planted on the floor
		}
		const V3 nb = locked ? c.anchor : p;
		const V3 nbv = locked ? V3{0, 0, 0} : velocity;
		for (int i = 0; i < 3; ++i) {
			c.offset[i] = value[i] - nb[i];
			c.offsetV[i] = speed[i] - nbv[i];
		}
		c.age = 0.0;
	}
	// A continuous activation, so the pelvis hands its displacement back smoothly.
	const double goal = locked ? 1.0 : 0.0, w = k.strengthOmega, decay = std::exp(-w * dt);
	const double x = c.strength - goal, v = c.strengthV;
	c.strength = goal + (x + (v + w * x) * dt) * decay;
	c.strengthV = (v - w * (v + w * x) * dt) * decay;

	FootOutput out;
	out.locked = c.locked;
	out.strength = std::clamp(c.strength, 0.0, 1.0);
	out.target = value;
	return out;
}

FootLockResult FootLock::update(const std::array<FootInput, 2>& in, double dt, bool enabled) {
	if (haveLast_ && dt <= 0.0) return last_;
	if (dt > params_.maxDt || dt <= 0.0) {
		reset();
		dt = 1.0 / 30.0;
	}
	FootLockResult r;
	double limit = 0.0;
	for (int s = 0; s < 2; ++s) {
		r.feet[s] = stepContact(feet_[s], in[s].sole, dt, enabled);
		if (r.feet[s].strength > 1e-4) {
			// The pelvis may have to drop so the ankle can reach the planted sole.
			const V3 ankle = {r.feet[s].target[0] + in[s].soleToAnkle[0], r.feet[s].target[1] + in[s].soleToAnkle[1],
				r.feet[s].target[2] + in[s].soleToAnkle[2]};
			const double reach = in[s].reach;
			const double horizontal = std::hypot(ankle[0] - in[s].hip[0], ankle[2] - in[s].hip[2]);
			if (horizontal < reach)
				limit = std::min(limit, (ankle[1] + std::sqrt(reach * reach - horizontal * horizontal) - in[s].hip[1]) *
										   r.feet[s].strength);
		}
	}
	const double goal = std::max(-params_.maxPelvisDrop, limit);
	const double w = params_.pelvisOmega, decay = std::exp(-w * dt);
	const double x = shift_ - goal, v = shiftV_;
	shift_ = goal + (x + (v + w * x) * dt) * decay;
	shiftV_ = (v - w * (v + w * x) * dt) * decay;
	r.pelvisShift = shift_;
	last_ = r;
	haveLast_ = true;
	return r;
}

}  // namespace puppet
