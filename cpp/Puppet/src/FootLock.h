// Causal foot contact lock (no lookahead, no solver): from each frame's sole positions and the leg
// geometry it decides which feet are planted, where they stay, and how far the pelvis must drop to
// reach them. The idea and thresholds follow toyxyz_RGBMocap's live foot lock (mocap/pear/foot_lock.py),
// reimplemented here. Units: metres, +y up, y = 0 the floor (the caller subtracts the floor height).
#pragma once

#include <array>
#include <deque>

namespace puppet {

struct FootLockParams {
	// Contact evidence (always from the unlocked input, never from the locked result).
	double lowY = -0.06, highY = 0.045;		// sole height band that can start a contact
	double startSpeed = 0.18;				// m/s: below this (windowed displacement) a foot is a candidate
	double startTime = 0.075;				// s a candidate must hold before it locks
	double speedTau = 0.045;				// s: quick speed low-pass (release)
	double speedWindow = 0.10;				// s: displacement over this window is the start speed, so a
											// jittery input (a millimetre a frame at 60 Hz) can still lock
	// Release (looser than the start band: the hysteresis).
	double releaseY = 0.065, releaseSpeed = 0.30, releaseDistance = 0.12;
	double blendTime = 0.16;				// s: Hermite blend between free and locked
	double strengthOmega = 24.0;			// critically damped hand-over of the pelvis displacement
	double pelvisOmega = 12.0;				// critically damped pelvis drop
	double maxPelvisDrop = 0.04;			// m
	double maxDt = 0.25;					// a longer gap resets
};

struct FootInput {
	std::array<double, 3> sole;		// sole position (x, y up, z)
	std::array<double, 3> hip;		// the hip joint
	double reach;					// the leg's maximum reach (thigh + shin), hip to ankle
	std::array<double, 3> soleToAnkle = {0, 0, 0};	// ankle = target + soleToAnkle
};

struct FootOutput {
	bool locked = false;
	double strength = 0.0;					// 0 free .. 1 locked, smooth
	std::array<double, 3> target{};			// where the sole should be (the input while free and settled)
};

struct FootLockResult {
	std::array<FootOutput, 2> feet;
	double pelvisShift = 0.0;				// add to the pelvis height (<= 0: drop)
};

class FootLock {
public:
	explicit FootLock(FootLockParams p = {}) : params_(p) {}
	void reset();
	void setParams(const FootLockParams& p) { params_ = p; }
	// One frame. dt <= 0 returns the last result; dt > maxDt resets and treats the frame as the first.
	FootLockResult update(const std::array<FootInput, 2>& in, double dt, bool enabled = true);

private:
	struct Contact {
		bool locked = false;
		double candidate = 0.0, age = 1.0, strength = 0.0, strengthV = 0.0, speed = 0.0, windowSpeed = 0.0, clock = 0.0;
		std::deque<std::pair<double, std::array<double, 3>>> history;	// (time, input) within the window
		bool haveInput = false;
		std::array<double, 3> input{}, anchor{}, offset{}, offsetV{};
	};
	FootOutput stepContact(Contact& c, const std::array<double, 3>& p, double dt, bool enabled);

	FootLockParams params_;
	std::array<Contact, 2> feet_;
	double shift_ = 0.0, shiftV_ = 0.0;
	FootLockResult last_;
	bool haveLast_ = false;
};

}  // namespace puppet
