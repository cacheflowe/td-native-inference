"""Maps any humanoid skeleton's bones onto the Mixamo names the Puppet CHOP solves for.

The solver only knows Mixamo bones (`mixamorig_Hips`, `mixamorig_LeftArm`, ...). A character rigged
elsewhere names them its own way, so `auto_map` finds them from the rest pose's joint positions:
the two lowest leaves are the feet, the two leaves furthest out are the hands, the highest is the
head, and the long segments along each limb are the thigh / shin and upper arm / forearm. Names are
used only to tell the fingers apart. No TouchDesigner import: tests run it on dumped skeletons.

A bone is {'name', 'parent' ('' for a root), 'pos': [x, y, z]} in the FBX COMP's space at rest.
The character should stand upright (+Y), facing +Z, its left side at +X, like a Mixamo export.
"""

import math

PREFIX = 'mixamorig_'
FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')
FINGER_WORDS = {'thumb': 'Thumb', 'index': 'Index', 'middle': 'Middle', 'ring': 'Ring', 'pinky': 'Pinky',
	'pinkie': 'Pinky', 'little': 'Pinky'}


def _dist(a, b):
	return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class Skeleton:
	def __init__(self, bones):
		self.pos = {b['name']: tuple(b['pos']) for b in bones}
		self.parent = {b['name']: (b['parent'] if b['parent'] in self.pos else '') for b in bones}
		self.children = {n: [] for n in self.pos}
		for n, p in self.parent.items():
			if p:
				self.children[p].append(n)
		ys = [p[1] for p in self.pos.values()]
		self.height = (max(ys) - min(ys)) if ys else 0.0
		self.eps = self.height * 0.005

	def leaves(self):
		return [n for n, c in self.children.items() if not c]

	def ancestors(self, n):
		out = []
		while self.parent.get(n):
			n = self.parent[n]
			out.append(n)
		return out

	def common(self, a, b):
		up = set([a] + self.ancestors(a))
		for n in [b] + self.ancestors(b):
			if n in up:
				return n
		return None

	def path(self, top, leaf):
		"""Bones from `top` (excluded) down to `leaf`."""
		out = []
		n = leaf
		while n and n != top:
			out.append(n)
			n = self.parent[n]
		return out[::-1] if n == top else []

	def distinct(self, bones, start=None):
		"""Drops a bone sitting on the one before it (a zero-length helper), keeping the first."""
		out, last = [], (self.pos[start] if start else None)
		for n in bones:
			if last is None or _dist(self.pos[n], last) > self.eps:
				out.append(n)
				last = self.pos[n]
		return out

	def limb(self, top, leaf):
		"""Splits the chain top -> leaf at its two longest adjacent segments (thigh + shin, upper arm
		+ forearm): returns (before, a, b, c, after) with a -> b -> c those segments."""
		chain = self.distinct(self.path(top, leaf), top)
		if len(chain) < 3:
			return None
		best, at = -1.0, 0
		for i in range(len(chain) - 2):
			a, b, c = chain[i:i + 3]
			s = min(_dist(self.pos[a], self.pos[b]), _dist(self.pos[b], self.pos[c]))
			if s > best:
				best, at = s, i
		return chain[:at], chain[at], chain[at + 1], chain[at + 2], chain[at + 3:]


def _finger_word(name):
	low = name.lower()
	for word, finger in FINGER_WORDS.items():
		if word in low:
			return finger
	return None


def _fingers(sk, hand, forward):
	"""{finger: [joint1..joint4]} for the chains under a hand: by name, else by position."""
	tips = [l for l in sk.leaves() if hand in sk.ancestors(l)]
	chains = {}
	for tip in tips:
		chain = sk.distinct(sk.path(hand, tip), hand)
		if len(chain) >= 2:
			chains[tip] = chain
	named = {}
	for tip, chain in chains.items():
		word = next((w for w in (_finger_word(n) for n in reversed(chain)) if w), None)
		if word and word not in named:
			named[word] = chain
	if len(named) < len(chains) and len(chains) <= 5 and not named:
		# By position: the thumb leaves the hand furthest forward of the knuckle row; the others
		# run index -> pinky from front to back (palms down, facing +Z).
		order = sorted(chains.values(), key=lambda c: -forward * sk.pos[c[0]][2])
		if len(order) == 5:
			named = dict(zip(FINGERS, order))
		else:
			named = dict(zip(FINGERS[1:], order))
	return {f: c[-4:] for f, c in named.items()}


def auto_map(bones, prefix=PREFIX):
	"""Returns ({bone: 'mixamorig_<Name>'}, [notes]). Empty map if it can't find a body."""
	sk = Skeleton(bones)
	notes = []
	# The body is the biggest tree; IK controls and helpers often sit in small trees of their own.
	trees = {}
	for n in sk.pos:
		up = sk.ancestors(n)
		trees.setdefault(up[-1] if up else n, []).append(n)
	body = set(max(trees.values(), key=len)) if trees else set()
	leaves = [l for l in sk.leaves() if l in body]
	if len(leaves) < 4 or sk.height <= 0:
		return {}, ['too few bones for a body']
	low = lambda side: min((l for l in leaves if side * sk.pos[l][0] > sk.eps), key=lambda l: sk.pos[l][1], default=None)
	feet = {1: low(1), -1: low(-1)}
	if None in feet.values():
		return {}, ['no feet found (two low leaves either side of x = 0)']
	hips = sk.common(feet[1], feet[-1])
	if hips is None:
		return {}, ['the feet share no parent bone']
	out = {hips: 'Hips'}

	legs, forward = {}, 1
	for side in (1, -1):
		leg = sk.limb(hips, feet[side])
		if not leg:
			return {}, ['a leg is too short']
		legs[side] = leg
	foot, toes = legs[1][3], legs[1][4]
	if toes:
		forward = 1 if sk.pos[toes[-1]][2] >= sk.pos[foot][2] else -1
	if forward < 0:
		notes.append('the character faces -Z: rotate the FBX COMP 180 degrees in y (Mixamo faces +Z)')
	side_name = lambda side: 'Left' if side * forward > 0 else 'Right'
	for side, (before, a, b, c, after) in legs.items():
		s = side_name(side)
		out.update({a: s + 'UpLeg', b: s + 'Leg', c: s + 'Foot'})
		if after:
			out[after[0]] = s + 'ToeBase'
		if len(after) > 1:
			out[after[-1]] = s + 'Toe_End'

	far = lambda side: max((l for l in leaves if side * sk.pos[l][0] > sk.eps and sk.pos[l][1] > sk.pos[hips][1]),
		key=lambda l: side * sk.pos[l][0], default=None)
	tips = {1: far(1), -1: far(-1)}
	if None in tips.values():
		notes.append('no arms found')
		return {k: prefix + v for k, v in out.items()}, notes
	chest = sk.common(tips[1], tips[-1])
	if chest is None or chest == hips or hips not in sk.ancestors(chest):
		notes.append('the arms don\'t branch from a spine above the hips')
	else:
		out[chest] = 'Spine2'
		spine = sk.distinct(sk.path(hips, chest)[:-1], hips)
		y0, y1 = sk.pos[hips][1], sk.pos[chest][1]
		for name, f in (('Spine', 1 / 3), ('Spine1', 2 / 3)):
			free = [n for n in spine if n not in out]
			if free:
				pick = min(free, key=lambda n: abs(sk.pos[n][1] - (y0 + f * (y1 - y0))))
				out[pick] = name
		for side in (1, -1):
			arm = sk.limb(chest, tips[side])
			if not arm:
				notes.append(f'{side_name(side)} arm too short')
				continue
			before, a, b, c, _ = arm
			s = side_name(side)
			out.update({a: s + 'Arm', b: s + 'ForeArm', c: s + 'Hand'})
			if before:
				out[before[-1]] = s + 'Shoulder'
			fingers = _fingers(sk, c, forward)
			for finger, joints in fingers.items():
				for i, n in enumerate(joints):
					out.setdefault(n, f'{s}Hand{finger}{i + 1}')
			if len(fingers) < 5:
				notes.append(f'{s} hand: {len(fingers)} fingers found')
		arm_bones = {n for n, m in out.items() if any(w in m for w in ('Shoulder', 'Arm', 'Hand'))}
		heads = [l for l in leaves if chest in sk.ancestors(l) and l not in arm_bones
			and not any(a in arm_bones and a != chest for a in sk.ancestors(l))]
		if heads:
			top = max(heads, key=lambda l: sk.pos[l][1])
			chain = sk.distinct(sk.path(chest, top), chest)
			if len(chain) >= 2:
				out[chain[-2]] = 'Head'
				out[chain[-1]] = 'HeadTop_End'
				if len(chain) >= 3:
					out[chain[0]] = 'Neck'
			elif chain:
				out[chain[0]] = 'Head'
		else:
			notes.append('no head found')
	return {k: prefix + v for k, v in out.items()}, notes
