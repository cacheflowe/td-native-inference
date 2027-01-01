# Builds the GNM Head's AR elements in /project1/GNM/elements (POST to the bridge's /run after build_gnm.py) and
# saves each as tox/components/face_elements/<Name>.tox. python/gnm_elements.py has the contract and the per-frame code.
# Re-runnable: an element is rebuilt in place and keeps its parameter values; COMPs this script doesn't know are
# left alone. ONLY = ['Horns'] rebuilds just those.
import os

import gnm_elements
import gnm_props
import gnm_runtime  # noqa: F401  (fails early if python/ isn't on sys.path)

G = op(globals().get('TARGET') or '/project1/GNM')
ONLY = []
SAVE = not globals().get('TARGET')  # the library is saved from the lab
MESH = 'models/onnx/gnm/gnm_face_uv.obj'  # gnm_head.GNMHead.write_uv_obj: the skin, P.xy = the painted UVs

IMPORT = '''import os, sys
_py = os.path.join(project.folder, 'python')
if _py not in sys.path and os.path.exists(os.path.join(_py, 'gnm_runtime.py')):  # a tox carries its own copy
	sys.path.insert(0, _py)
import gnm_elements
'''

# ---- shared GLSL

# One light rig for every element, so a horn and a gold cheek sit in the same room: soft boxes above and to the
# sides, plus the camera image, blurred, where a reflection looks back at the room.
STUDIO = '''
vec3 studio(vec3 R, float rough) {
	float w = mix(0.04, 0.6, rough);
	vec3 room = texture(sEnv, clamp(R.xy * 0.38 + 0.5, 0.02, 0.98)).rgb;
	room *= room;  // to linear, near enough
	float sky = smoothstep(-0.4 - w, 0.9, R.y);
	float top = smoothstep(0.62 - w, 0.62 + w, R.y) * smoothstep(0.85 + w, 0.6 - w, abs(R.x));
	float side = smoothstep(0.74 - w, 0.74 + w, abs(R.x)) * smoothstep(-0.55 - w, 0.1 + w, R.y) * smoothstep(0.75 + w, 0.45 - w, R.y);
	float strip = smoothstep(0.05 + w, 0.0, abs(R.y - 0.28)) * smoothstep(0.55 + w, 0.3 - w, abs(R.x)) * (1.0 - rough);
	vec3 c = room * 0.9 + mix(vec3(0.015, 0.014, 0.016), vec3(0.20, 0.22, 0.26), sky);
	return c + vec3(1.0, 0.97, 0.92) * top * 1.5 + vec3(0.88, 0.94, 1.0) * side * 1.1 + strip * 0.5;
}
vec3 metal(vec3 N, vec3 V, vec3 F0, float rough) {
	float f = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0);
	return studio(reflect(-V, N), rough) * mix(F0, vec3(1.0), f * (1.0 - rough * 0.7));
}
vec3 toScreen(vec3 c) {  // linear light to the video's space, highlights rolled off
	c = c * (1.0 + c * 0.12) / (1.0 + c * 0.55);
	return pow(max(c, 0.0), vec3(1.0 / 2.0));
}
'''

NOISE = '''
float hash(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float noise(vec3 p) {
	vec3 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
		mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float fbm(vec3 p) { return 0.5 * noise(p) + 0.27 * noise(p * 2.03 + 7.1) + 0.15 * noise(p * 4.1 + 3.7) + 0.08 * noise(p * 8.3); }
'''

# Tilts N by a height field given per pixel (Mikkelsen's surface gradient); scale turns height into meters.
BUMP = '''
vec3 bump(vec3 N, vec3 pos, float h) {
	vec3 dx = dFdx(pos), dy = dFdy(pos);
	vec3 r1 = cross(dy, N), r2 = cross(N, dx);
	float det = dot(dx, r1);
	vec3 g = sign(det) * (dFdx(h) * r1 + dFdy(h) * r2);
	return normalize(abs(det) * N - g);
}
'''

SKIN_IO = '''in Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	vec3 rest;             // template space, meters: stays put while the face moves
	vec4 region;           // lips, blush, eyeshadow, face
	vec2 st;               // the painted UVs
	flat vec3 faceLight;   // the face's average light, from the video
	flat int cameraIndex;
} iVert;
layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];
'''

SKIN_VERT = '''// The skin mesh: uv[0] = the vertex's texel in the deformer textures, P.xy = its painted UVs.
uniform sampler2D sPos;
uniform sampler2D sNrm;
uniform sampler2D sRest;
uniform sampler2D sRegion;
uniform sampler2D sEnv;
out Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	vec3 rest;
	vec4 region;
	vec2 st;
	flat vec3 faceLight;
	flat int cameraIndex;
} oVert;
vec4 at(int v) { return TDWorldToProj(vec4(texelFetch(sPos, ivec2(v % 134, v / 134), 0).xyz, 1.0)); }
void main() {
	ivec2 p = ivec2(uv[0].st * 134.0);
	vec4 wp = vec4(texelFetch(sPos, p, 0).xyz, 1.0);  // the head's own space: the element sits at the origin
	gl_Position = TDWorldToProj(wp);
	oVert.worldPos = wp.xyz;
	oVert.worldNrm = normalize(texelFetch(sNrm, p, 0).xyz);
	oVert.rest = texelFetch(sRest, p, 0).xyz;
	oVert.region = texelFetch(sRegion, p, 0);
	oVert.st = P.xy;
	vec3 sum = vec3(0.0);
	const int V[4] = int[4](LIGHT_VERTS);
	for (int i = 0; i < 4; i++) {
		vec4 h = at(V[i]);
		sum += textureLod(sEnv, clamp(h.xy / h.w * 0.5 + 0.5, 0.0, 1.0), 0.0).rgb;
	}
	oVert.faceLight = sum / 4.0;
	oVert.cameraIndex = TDCameraIndex();
}
'''

TUBE_VERT = '''// Instanced tubes: P.x along the centreline, P.y around it; three texture rows per tube (gnm_props.tube).
uniform sampler2D sTubes;
uniform sampler2D sVideo;
uniform vec4 uOver;        // x: 1 = drawn over the video, y: 1 = tubes of light (b.w is brightness, not flatness)
out Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	flat vec2 info;        // id, brightness
	flat vec3 base;        // the video's color where the tube leaves the head
	vec2 st;               // along, around
	flat int cameraIndex;
} oVert;
void main() {
	int row = TDInstanceID() * 3;
	int n = textureSize(sTubes, 0).x;
	int i = clamp(int(P.x * float(n - 1) + 0.5), 0, n - 1);
	vec4 c = texelFetch(sTubes, ivec2(i, row), 0);
	vec4 b = texelFetch(sTubes, ivec2(i, row + 1), 0);
	vec4 m = texelFetch(sTubes, ivec2(i, row + 2), 0);
	vec4 a0 = texelFetch(sTubes, ivec2(max(i - 1, 0), row), 0), a1 = texelFetch(sTubes, ivec2(min(i + 1, n - 1), row), 0);
	float a = P.y * 6.2831853;
	float flat_ = uOver.y > 0.5 ? 1.0 : max(b.w, 0.01);
	vec3 p = c.xyz + (b.xyz * cos(a) + m.xyz * sin(a) * flat_) * c.w;
	float len = distance(a0.xyz, a1.xyz);
	vec3 t = len > 1e-7 ? (a1.xyz - a0.xyz) / len : vec3(0.0);
	float slope = len > 1e-7 ? clamp((a1.w - a0.w) / len, -3.0, 3.0) : 0.0;
	vec3 N = normalize(b.xyz * cos(a) * flat_ + m.xyz * sin(a) + 1e-9) - t * slope;
	vec4 wp = vec4(p, 1.0);
	gl_Position = TDWorldToProj(wp);
	if (c.w <= 0.0 && a0.w <= 0.0 && a1.w <= 0.0) gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
	oVert.worldPos = wp.xyz;
	oVert.worldNrm = normalize(N + 1e-9);
	oVert.info = vec2(m.w, b.w);
	oVert.st = P.xy;
	oVert.base = vec3(0.72, 0.45, 0.40);
	if (uOver.x > 0.5) {
		vec3 sum = vec3(0.0);
		for (int k = 0; k < 5; k++) {
			vec4 q = texelFetch(sTubes, ivec2(2 + k, row), 0);
			vec4 h = TDWorldToProj(vec4(q.xyz + b.xyz * q.w * 0.3 * float(k - 2), 1.0));
			sum += textureLod(sVideo, h.xy / h.w * 0.5 + 0.5, 0.0).rgb;
		}
		oVert.base = sum / 5.0;
	}
	oVert.cameraIndex = TDCameraIndex();
}
'''

TUBE_IO = '''in Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	flat vec2 info;
	flat vec3 base;
	vec2 st;
	flat int cameraIndex;
} iVert;
layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];
'''

FRAME = '''	vec3 N = normalize(iVert.worldNrm);
	vec3 V = normalize(uTDMats[iVert.cameraIndex].camInverse[3].xyz - iVert.worldPos);
	if (dot(N, V) < 0.0) N = -N;
'''
END = '''	for (int i = 1; i < TD_NUM_COLOR_BUFFERS; i++) fragColor[i] = vec4(0.0);
'''

# ---- Makeup

MAKEUP = '''// Multiplied into the video, so the skin's own texture and shine stay; gloss and glitter are light on top.
uniform vec4 uLips; uniform vec4 uBlush; uniform vec4 uShadow;   // rgb, amount
uniform vec4 uShine;   // lip gloss, glitter amount, glitter size mm, level
uniform vec4 uPaint;   // paint amount, 1 = a paint TOP is set, zw: render size
uniform vec3 uGlitter;
uniform sampler2D sVideo; uniform sampler2D sEnv; uniform sampler2D sPaint;
''' + SKIN_IO + STUDIO + NOISE + BUMP + '''
void main() {
	TDCheckDiscard();
''' + FRAME + '''	float lv = uShine.w;
	vec2 px = gl_FragCoord.xy / uPaint.zw;
	vec3 v = texture(sVideo, px).rgb;
	vec3 c = v;
	c *= mix(vec3(1.0), uLips.rgb, iVert.region.x * uLips.a * lv);
	c *= mix(vec3(1.0), uBlush.rgb, iVert.region.y * uBlush.a * lv);
	c *= mix(vec3(1.0), uShadow.rgb, iVert.region.z * uShadow.a * lv);
	float lum = dot(v, vec3(0.3, 0.59, 0.11));
	if (uShine.x > 0.0 && iVert.region.x > 0.01) {  // gloss: the lips' own creases bend the highlight
		vec3 Nb = bump(N, iVert.worldPos, lum * 0.0012);
		vec3 s = studio(reflect(-V, Nb), 0.12);
		c += max(s - 0.35, 0.0) * 0.32 * uShine.x * lv * iVert.region.x * (0.4 + 0.6 * lum);
	}
	if (uShine.y > 0.0) {  // glitter: one flake per cell, each with its own tilt
		vec3 q = iVert.rest / (uShine.z * 0.001);
		vec3 id = floor(q);
		float r = hash(id + 11.0);
		vec3 tilt = vec3(hash(id), hash(id + 3.7), hash(id + 9.1)) - 0.5;
		float d = length(fract(q) - 0.5 - tilt * 0.3);
		float g = pow(max(dot(normalize(N + tilt * 0.9), normalize(V + vec3(0.2, 0.7, 0.4))), 0.0), 60.0);
		float where_ = max(iVert.region.z * min(1.0, uShadow.a * 2.0), iVert.region.x * 0.6 * min(1.0, uLips.a * 2.0));
		c += uGlitter * g * smoothstep(0.42, 0.2, d) * step(0.35, r) * uShine.y * lv * where_ * 1.6;
	}
	float a = iVert.region.x * uLips.a + iVert.region.y * uBlush.a + iVert.region.z * uShadow.a;
	if (uPaint.y > 0.5) {
		vec4 p = texture(sPaint, iVert.st);
		float k = p.a * uPaint.x * lv;
		vec3 lit = p.rgb * (0.35 + 0.65 * v / max(iVert.faceLight, 0.05));  // the face's light on opaque paint
		c = mix(c, lit, k * iVert.region.w);
		a += k;
	}
	if (a * lv < 0.002) discard;
	fragColor[0] = TDOutputSwizzle(vec4(c, 1.0));
''' + END + '}\n'

# ---- Living Mask

GOLD = '''// Liquid metal spreading over the face. The front is a distance from its origins on the resting face, bent by
// noise and pulled down into drips, so it needs no simulation and stays glued to the skin.
uniform vec4 uGrow;    // level left, level right, flow, drips
uniform vec4 uMetal;   // rgb reflectance, roughness
uniform vec4 uSkin;    // skin detail, edge thickness mm, hammered, face light
uniform vec4 uMisc;    // origin (0 mouth corners, 1 forehead, 2 eyes, 3 chin), time, zw: render size
uniform vec4 uGlow;    // rgb, amount: light at the moving edge
uniform sampler2D sVideo; uniform sampler2D sSoft; uniform sampler2D sEnv;
''' + SKIN_IO + STUDIO + NOISE + BUMP + '''
float lum(vec3 c) { return dot(c, vec3(0.3, 0.59, 0.11)); }
float front(vec3 p, float side, float lv) {
	vec3 o = uMisc.x < 0.5 ? vec3(0.0262, 0.2305, 0.118) : uMisc.x < 1.5 ? vec3(0.012, 0.35, 0.115) : uMisc.x < 2.5 ? vec3(0.044, 0.301, 0.103) : vec3(0.008, 0.197, 0.115);
	o.x *= side;
	vec3 d = p - o;
	d.y *= d.y < 0.0 ? 0.72 : 1.0;                       // it runs down more easily than up
	float n = fbm(p * 46.0 + vec3(0.0, uMisc.y * 0.05, side * 3.0)) - 0.5;
	float fine = noise(p * 210.0) - 0.5;
	float drip = pow(noise(vec3(p.x * 150.0 + side * 9.0, p.z * 60.0, 2.0)), 5.0) * smoothstep(0.02, -0.05, d.y);
	float dist = length(d) + n * 0.055 * uGrow.z + fine * 0.004 * uGrow.z - drip * 0.05 * uGrow.w;
	return lv * lv * (3.0 - 2.0 * lv) * 0.215 - dist - 0.004;
}
void main() {
	TDCheckDiscard();
''' + FRAME + '''	vec2 px = gl_FragCoord.xy / uMisc.zw;
	float h = max(front(iVert.rest, 1.0, uGrow.x), front(iVert.rest, -1.0, uGrow.y));
	float ragged = iVert.region.w + (fbm(iVert.rest * 90.0) - 0.5) * 0.7;  // the hairline and jaw: torn leaf, not a cut
	h = min(h, (ragged - 0.42) * 0.02);
	float edge = uSkin.y * 0.001;
	float w = max(fwidth(h), 1e-5);
	float cover = smoothstep(-w, w, h);
	float shade = smoothstep(-edge * 2.2, 0.0, h) * 0.38;   // contact shadow just outside the metal
	if (cover + shade < 0.004) discard;

	vec3 v = texture(sVideo, px).rgb, soft = texture(sSoft, px).rgb;
	float detail = lum(v) / max(lum(soft), 0.03);            // pores, creases, stubble
	float x = clamp(h / edge, 0.0, 1.0);
	float swell = sqrt(x * (2.0 - x)) * edge;                // a rounded lip of liquid
	float ripple = noise(iVert.rest * 95.0 + uMisc.y * 0.12) * 0.0009;
	vec2 cell = iVert.rest.xy * 230.0;
	float ham = (noise(vec3(cell, 1.0)) + noise(vec3(cell.yx * 1.7, 5.0))) * 0.0014 * uSkin.z;
	float height = swell + ripple * (1.0 - 0.6 * uSkin.x) + ham + clamp(detail - 1.0, -0.4, 0.4) * 0.0011 * uSkin.x;
	vec3 Nb = bump(N, iVert.worldPos, height);
	float rough = clamp(uMetal.a + 0.06 * (noise(iVert.rest * 320.0) - 0.5), 0.02, 1.0);
	vec3 c = metal(Nb, V, uMetal.rgb, rough);
	// the light really on this face: where it's brighter or darker than its average
	float key = clamp(lum(soft) / max(lum(iVert.faceLight), 0.04), 0.25, 2.2);
	c *= mix(1.0, key * key, uSkin.w) * mix(1.0, clamp(detail, 0.45, 1.35), uSkin.x);
	c *= mix(0.75, 1.15, clamp(lum(iVert.faceLight) * 1.8, 0.0, 1.0));
	float rim = exp(-max(h, 0.0) / (edge * 0.7)) * cover;
	vec3 outc = toScreen(c) + uGlow.rgb * uGlow.a * rim;
	float a = max(cover, shade * (1.0 - cover));
	fragColor[0] = TDOutputSwizzle(vec4(outc * cover, a));
''' + END + '}\n'

# ---- light and shadow an element throws on the skin

SPILL = '''// Light or shadow on the skin from up to four points in template space. a > 0 lights (added), a < 0 darkens.
uniform vec4 uAt0; uniform vec4 uAt1; uniform vec4 uAt2; uniform vec4 uAt3;   // xyz, radius (0 = unused)
uniform vec4 uTint;    // rgb, strength
uniform vec4 uLevel;   // one per point
uniform vec4 uSize;    // xy: render size
uniform sampler2D sVideo;
''' + SKIN_IO + '''
float lit(vec4 at, float lv) {
	if (at.w <= 0.0) return 0.0;
	float d = length(iVert.rest - at.xyz) / at.w;
	return exp(-d * d * 2.5) * lv;
}
void main() {
	TDCheckDiscard();
	float k = lit(uAt0, uLevel.x) + lit(uAt1, uLevel.y) + lit(uAt2, uLevel.z) + lit(uAt3, uLevel.w);
	if (k < 0.004) discard;
	vec3 v = texture(sVideo, gl_FragCoord.xy / uSize.xy).rgb;
	if (uTint.a >= 0.0) fragColor[0] = TDOutputSwizzle(vec4(uTint.rgb * (0.15 + v) * k * uTint.a, 0.0));
	else fragColor[0] = TDOutputSwizzle(vec4(0.0, 0.0, 0.0, min(0.85, -uTint.a * k)));
''' + END + '}\n'

# ---- tubes

HORNS = '''uniform vec4 uColor; uniform vec4 uTip; uniform vec4 uLook;  // uLook: roughness, metal, grow
uniform sampler2D sEnv;
''' + TUBE_IO + STUDIO + NOISE + BUMP + '''
void main() {
	TDCheckDiscard();
''' + FRAME + '''	float s = iVert.st.x;
	vec3 q = vec3(s * 34.0, iVert.st.y * 3.0, 0.0);
	float grain = noise(vec3(s * 5.0, iVert.st.y * 34.0, 1.0));       // fibres along the horn
	float ridge = pow(0.5 + 0.5 * sin(pow(s, 0.8) * 62.0 + 1.6 * noise(q)), 3.0) * smoothstep(0.75, 0.05, s);  // growth rings, near the root
	vec3 Nb = bump(N, iVert.worldPos, ridge * 0.00030 + grain * 0.00018);
	vec3 alb = mix(uColor.rgb, uTip.rgb, smoothstep(0.35, 1.0, s)) * (0.7 + 0.5 * grain) * (1.0 - 0.35 * ridge);
	vec3 warm = mix(vec3(dot(studio(Nb, 1.0), vec3(0.333))), studio(Nb, 1.0), 0.4);
	vec3 diff = alb * (warm * 0.9 + 0.08);
	vec3 spec = studio(reflect(-V, Nb), uLook.x) * vec3(1.0, 0.95, 0.88) * (0.05 + 0.6 * pow(1.0 - max(dot(Nb, V), 0.0), 5.0)) * (1.0 - 0.6 * uLook.x);
	vec3 c = mix(diff + spec, metal(Nb, V, uColor.rgb, uLook.x), uLook.y);
	vec3 o = toScreen(c);
	o = mix(iVert.base * 0.6, o, smoothstep(0.05, 0.22, s + (grain - 0.5) * 0.10));  // the head's color creeps up the root
	fragColor[0] = TDOutputSwizzle(vec4(o, 1.0));
''' + END + '}\n'

HALO = '''uniform vec4 uColor; uniform vec4 uLook;  // uLook: roughness, inner glow
uniform sampler2D sEnv;
''' + TUBE_IO + STUDIO + '''
void main() {
	TDCheckDiscard();
''' + FRAME + '''	vec3 c = metal(N, V, uColor.rgb, uLook.x) + uColor.rgb * uLook.y * (0.4 + 0.6 * pow(max(dot(N, V), 0.0), 2.0));
	fragColor[0] = TDOutputSwizzle(vec4(toScreen(c), 1.0));
''' + END + '}\n'

LIGHT = '''// Tubes of light, added (alpha 0). Each layer fades to nothing at its edge; front and back walls both draw.
uniform vec4 uColor;   // rgb, strength
uniform vec4 uLook;    // per id: strength of ids 0, 1, 2; w: how white the core is
''' + TUBE_IO + '''
void main() {
	TDCheckDiscard();
	vec3 V = normalize(uTDMats[iVert.cameraIndex].camInverse[3].xyz - iVert.worldPos);
	float f = abs(dot(normalize(iVert.worldNrm), V));
	int id = int(iVert.info.x + 0.5);
	vec3 c = id == 0 ? mix(uColor.rgb, vec3(1.0), uLook.w) * uLook.x * f : id == 1 ? uColor.rgb * uLook.y * f * f : uColor.rgb * uLook.z * f * f * f;
	fragColor[0] = TDOutputSwizzle(vec4(c * iVert.info.y * uColor.a, 0.0));
''' + END + '}\n'

TONGUE = '''uniform vec4 uLook;     // wetness, tint amount, zw: render size
uniform vec4 uTint; uniform vec4 uOver;
uniform sampler2D sEnv; uniform sampler2D sVideo;
''' + TUBE_IO + STUDIO + NOISE + BUMP + '''
void main() {
	TDCheckDiscard();
''' + FRAME + '''	float s = iVert.st.x, side = abs(sin(iVert.st.y * 6.2831853));      // 1 on the flat faces' center line
	float groove = smoothstep(0.90, 1.0, side);
	vec3 q = vec3(s * 120.0, iVert.st.y * 60.0, 0.0);
	float buds = noise(q) * 0.65 + noise(q * 2.1) * 0.35;
	vec3 Nb = bump(N, iVert.worldPos, buds * 0.00016 - groove * 0.0014);
	vec3 alb = pow(mix(iVert.base, vec3(0.80, 0.42, 0.42), 0.35), vec3(2.0));
	alb = mix(alb, uTint.rgb, uLook.y);
	vec3 c = alb * (studio(Nb, 1.0) * 0.9 + 0.32) * (1.0 - 0.28 * groove) * (0.90 + 0.18 * buds);
	c += alb * vec3(1.0, 0.25, 0.2) * pow(1.0 - max(dot(Nb, V), 0.0), 2.0) * 0.5;   // light through the thin edges
	c += max(studio(reflect(-V, Nb), 0.25) - 0.45, 0.0) * 0.16 * uLook.x;
	vec3 o = toScreen(c);
	if (uOver.x > 0.5)  // grows out of the real tongue
		o = mix(texture(sVideo, gl_FragCoord.xy / uLook.zw).rgb, o, smoothstep(0.05, 0.2, s));
	fragColor[0] = TDOutputSwizzle(vec4(o, 1.0));
''' + END + '}\n'

OBJECT_VERT = '''uniform vec4 uGrow;
out Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	flat int cameraIndex;
} oVert;
void main() {
	vec4 wp = TDDeform(P * uGrow.x);
	gl_Position = TDWorldToProj(wp);
	oVert.worldPos = wp.xyz;
	oVert.worldNrm = normalize(TDDeformNorm(N));
	oVert.cameraIndex = TDCameraIndex();
}
'''

OBJECT = '''uniform vec4 uColor;   // rgb, roughness
uniform vec4 uLook;    // metal, facets, glow
uniform sampler2D sEnv;
in Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	flat int cameraIndex;
} iVert;
layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];
''' + STUDIO + '''
void main() {
	TDCheckDiscard();
	vec3 V = normalize(uTDMats[iVert.cameraIndex].camInverse[3].xyz - iVert.worldPos);
	vec3 N = normalize(mix(iVert.worldNrm, normalize(cross(dFdx(iVert.worldPos), dFdy(iVert.worldPos))), uLook.y));
	if (dot(N, V) < 0.0) N = -N;
	vec3 m = metal(N, V, uColor.rgb, uColor.a);
	// a cut stone: its color from inside, seen through the facet behind, and a clear coat
	vec3 T = refract(-V, N, 0.6);
	vec3 stone = uColor.rgb * (studio(-T, 0.2) * 1.1 + 0.05) + studio(reflect(-V, N), uColor.a) * (0.06 + 0.94 * pow(1.0 - max(dot(N, V), 0.0), 5.0));
	vec3 c = mix(stone, m, uLook.x) + uColor.rgb * uLook.z;
	fragColor[0] = TDOutputSwizzle(vec4(toScreen(c), 1.0));
''' + END + '}\n'

# ---- building blocks

OVER = "1 if parent.Face.par.Mode == 'overlay' and parent.Face.par.Look == 'filter' else 0"
OVERLAY = "parent.Face.par.Mode == 'overlay'"
W, H = "parent.Face.op('view_size')['w']", "parent.Face.op('view_size')['h']"
FACE = lambda n: f"parent.Face.op('{n}')"


def pars(c, page, specs):
	"""specs: (kind, name, label, default[, lo, hi or menu]). Values already there stay."""
	pg = next((p for p in c.customPages if p.name == page), None) or c.appendCustomPage(page)
	for kind, name, label, value, *rng in specs:
		if hasattr(c.par, name) or hasattr(c.par, name + 'r'):
			continue
		p = getattr(pg, 'append' + kind)(name, label=label)
		if kind == 'Menu':
			p[0].menuNames, p[0].menuLabels = rng[0], [m.replace('_', ' ').title() for m in rng[0]]
		for q, v in zip(p, value if isinstance(value, (tuple, list)) else [value]):
			q.default = q.val = v
			if kind == 'Float' and rng:
				q.normMin, q.normMax = rng
				q.clampMin = rng[0] >= 0


def trigger_pars(c, trigger, threshold=0.35, softness=0.3, attack=8, release=6, linear=False):
	pars(c, 'Trigger', [('Toggle', 'On', 'On', True), ('Menu', 'Trigger', 'Trigger', trigger, gnm_elements.MENU),
		('Float', 'Threshold', 'Threshold', threshold, 0, 1), ('Float', 'Softness', 'Softness', softness, 0, 1),
		('Float', 'Attack', 'Attack (1/s)', attack, 0, 20), ('Float', 'Release', 'Release (1/s)', release, 0, 20),
		('Toggle', 'Linear', 'Steady Rate (Grows)', linear), ('Float', 'Amount', 'Amount', 1, 0, 1)])
	c.par.On.help = 'Off hides the element; it then costs nothing.'


def element(name, note):
	"""An empty element COMP, keeping the parameter values of the one it replaces."""
	E = G.op('elements')
	old, keep = E.op(name), {}
	if old is not None:
		keep = {p.name: (p.mode, p.expr if p.mode == ParMode.EXPRESSION else p.val) for p in old.customPars if not p.isDefault}
		x, y = old.nodeX, old.nodeY
		old.destroy()
	c = E.create(baseCOMP, name)
	c.comment = note
	c.nodeX, c.nodeY = (x, y) if old is not None else (len(E.children) * 200, 0)
	c.store('_keep', keep)
	return c


def finish(c):
	for n, (mode, v) in c.fetch('_keep', {}).items():
		if hasattr(c.par, n):
			if mode == ParMode.EXPRESSION:
				c.par[n].expr = v
			else:
				c.par[n].val = v
	c.unstore('_keep')
	lv = c.create(scriptCHOP, 'level')
	script(lv, "absTime.frame\n\tgnm_elements.cook_level(scriptOp, parent(), parent.Face)")
	return c


def script(o, body):
	ready = '' if o.name in ('level', 'anchor') else 'if not gnm_elements.rt.ready(parent.Face):\n\t\treturn\n\t'
	o.par.callbacks.eval().text = f'{IMPORT}\ndef onSetupParameters(scriptOp):\n\treturn\n\ndef onCook(scriptOp):\n\t{ready}{body}\n'


def glsl(c, name, vert, pixel, samplers, vecs, blend=None):
	"""A GLSL MAT; samplers {name: expression for a TOP}, vecs {name: 4 values or expressions}."""
	m = c.create(glslMAT, name)
	for extra in list(m.docked):
		extra.destroy()
	for kind, src in (('vert', vert), ('pixel', pixel)):
		t = c.create(textDAT, f'{name}_{kind}')
		t.text = src
		t.dock = m
		m.par['vdat' if kind == 'vert' else 'pdat'] = t
	m.seq.sampler.numBlocks = len(samplers)
	for i, (n, e) in enumerate(samplers.items()):
		m.par[f'sampler{i}name'] = n
		m.par[f'sampler{i}top'].expr = e
	m.seq.vec.numBlocks = max(1, len(vecs))
	for i, (n, vals) in enumerate(vecs.items()):
		m.par[f'vec{i}name'] = n
		for a, v in zip('xyzw', vals):
			p = m.par[f'vec{i}value{a}']
			if isinstance(v, str):
				p.expr = v
			else:
				p.val = v
	if blend:  # over the face: 'over' takes premultiplied colors, 'add' light with alpha 0
		m.par.blending = True
		m.par.srcblend, m.par.destblend = 'one', 'one' if blend == 'add' else 'omsa'
		m.par.depthwriting = False
	return m


def geo(c, name, mat, priority, show):
	g = c.create(geometryCOMP, name)
	for o in g.children:
		o.destroy()
	g.par.material = mat
	g.par.drawpriority = priority
	g.par.render.expr = show
	return g


def skin_geo(c, name, mat, priority, show):
	g = geo(c, name, mat, priority, show)
	f = g.create(fileinSOP, 'mesh')
	f.par.file.expr = f"mod.gnm_runtime.model_file(parent.Face, '{MESH}')"
	f.render = f.display = True
	mat.par.depthfunc = 'lessorequal'  # the same vertices as the head under it
	mat.par.polygonoffset = True
	mat.par.polygonoffsetfactor, mat.par.polygonoffsetunits = -1, -1
	return g


def light_verts():
	"""Forehead, both cheeks, chin: where the face's light is read."""
	k = gnm_elements.kit(G)
	return ', '.join(str(k.nearest(gnm_elements.ANCHORS[a])) for a in ('forehead', 'cheek_left', 'cheek_right', 'chin'))


SKIN = {'sPos': FACE('deform'), 'sNrm': FACE('normals'), 'sRest': FACE('bind'), 'sRegion': FACE('region'), 'sEnv': FACE('env')}


def skin_mat(c, name, pixel, samplers, vecs, blend=None):
	return glsl(c, name, SKIN_VERT.replace('LIGHT_VERTS', light_verts()), pixel, {**SKIN, **samplers}, vecs, blend)


def tubes(c, name, count, fill, cols=gnm_props.SAMPLES, sides=25):
	t = c.create(scriptTOP, f'{name}_tubes')
	t.par.format = 'rgba32float'
	script(t, f"parent.Face.op('coeffs')['found'].eval(), op('level')['level'].eval()\n\tgnm_elements.cook_tubes(scriptOp, parent(), parent.Face, {count}, gnm_elements.{fill}(parent(), parent.Face))")
	return t


def tube_geo(c, name, mat, count, priority, show, first=0, sides=25):
	g = geo(c, name, mat, priority, show)
	s = g.create(gridSOP, 'tube')
	s.par.sizex = s.par.sizey = 1
	s.par.tx = s.par.ty = 0.5
	s.par.cols, s.par.rows = gnm_props.SAMPLES, sides
	s.render = s.display = True
	g.par.instancing = True
	g.par.instancecountmode = 'manual'
	g.par.numinstances = count
	return g


P_ = lambda n: f'parent().par.{n}'
RGB = lambda n: [P_(n + a) for a in 'rgb']
LV = lambda n='level': f"op('level')['{n}']"
SHOWN = "op('level')['level'] > 0.005"


def spill(c, points, tint, levels, blend, show=SHOWN):
	vecs = {f'uAt{i}': points[i] if i < len(points) else (0, 0, 0, 0) for i in range(4)}
	m = skin_mat(c, 'spill_mat', SPILL, {'sVideo': FACE('video_full')}, {**vecs, 'uTint': tint, 'uLevel': levels, 'uSize': [W, H, 0, 0]}, blend)
	return skin_geo(c, 'geo_spill', m, 2, f'({show}) and ({OVER})')


# ---- the elements

def build_makeup():
	c = element('Makeup', 'Lipstick, blush, eyeshadow, gloss, glitter, and any image painted on the UV guide')
	pars(c, 'Makeup', [('Float', 'Lipstick', 'Lipstick', 0.7, 0, 1), ('RGB', 'Lipcolor', 'Lipstick Color', (0.69, 0.07, 0.23)),
		('Float', 'Gloss', 'Lip Gloss', 0.35, 0, 1), ('Float', 'Blush', 'Blush', 0.35, 0, 1), ('RGB', 'Blushcolor', 'Blush Color', (0.88, 0.44, 0.48)),
		('Float', 'Eyeshadow', 'Eyeshadow', 0.5, 0, 1), ('RGB', 'Eyecolor', 'Eyeshadow Color', (0.42, 0.29, 0.54)),
		('Float', 'Glitter', 'Glitter', 0.0, 0, 1), ('RGB', 'Glittercolor', 'Glitter Color', (1.0, 0.9, 0.75)), ('Float', 'Glittersize', 'Glitter Size (mm)', 0.9, 0.3, 3),
		('TOP', 'Paint', 'Paint (UV Layout Image)', ''), ('Float', 'Paintamount', 'Paint Amount', 1, 0, 1)])
	trigger_pars(c, 'always', attack=4, release=4)
	blank = c.create(constantTOP, 'no_paint')
	blank.par.alpha = 0
	blank.par.colorr = blank.par.colorg = blank.par.colorb = 0
	m = skin_mat(c, 'mat', MAKEUP, {'sVideo': FACE('video_full'), 'sPaint': "parent().par.Paint.eval() or op('no_paint')"}, {
		'uLips': RGB('Lipcolor') + [P_('Lipstick')], 'uBlush': RGB('Blushcolor') + [P_('Blush')], 'uShadow': RGB('Eyecolor') + [P_('Eyeshadow')],
		'uShine': [P_('Gloss'), P_('Glitter'), P_('Glittersize'), LV()], 'uPaint': [P_('Paintamount'), '1 if parent().par.Paint.eval() else 0', W, H],
		'uGlitter': RGB('Glittercolor')}, 'over')
	skin_geo(c, 'geo_makeup', m, 5, f'({SHOWN}) and ({OVER})')  # it repaints the video: only over it
	return finish(c)


MASK_LOOKS = {  # Metal r g b, Roughness, Hammered, Edge Glow
	'gold': (1.0, 0.70, 0.27, 0.32, 0.0, 0.0), 'rose_gold': (0.98, 0.56, 0.44, 0.30, 0.0, 0.0), 'silver': (0.85, 0.86, 0.90, 0.14, 0.0, 0.0),
	'hammered_bronze': (0.62, 0.33, 0.14, 0.38, 1.0, 0.0), 'obsidian': (0.05, 0.05, 0.07, 0.08, 0.0, 1.5)}
MASK_PRESET = '''LOOKS = %r

def onValueChange(par, prev):
	r, g, b, rough, ham, glow = LOOKS[par.eval()]
	p = parent().par
	p.Metalr, p.Metalg, p.Metalb, p.Roughness, p.Hammered, p.Edgeglow = r, g, b, rough, ham, glow
''' % MASK_LOOKS


def build_living_mask():
	c = element('LivingMask', 'Liquid metal that spreads over the skin while you hold an expression')
	pars(c, 'Living Mask', [('Menu', 'Preset', 'Material Preset', 'gold', list(MASK_LOOKS)), ('Menu', 'Origin', 'Spreads From', 'mouth_corners', ['mouth_corners', 'forehead', 'eyes', 'chin']),
		('RGB', 'Metal', 'Metal Color', (1.0, 0.70, 0.27)), ('Float', 'Roughness', 'Roughness', 0.32, 0, 1), ('Float', 'Skindetail', 'Skin Detail', 0.6, 0, 1),
		('Float', 'Facelight', 'Light From the Face', 0.7, 0, 1), ('Float', 'Hammered', 'Hammered', 0.0, 0, 1), ('Float', 'Edge', 'Edge Thickness (mm)', 1.8, 0.2, 6),
		('Float', 'Flow', 'Flow', 1.0, 0, 2), ('Float', 'Drips', 'Drips', 1.0, 0, 2),
		('Float', 'Edgeglow', 'Edge Glow', 0.0, 0, 2), ('RGB', 'Glowcolor', 'Edge Glow Color', (1.0, 0.45, 0.1))])
	trigger_pars(c, 'smile', threshold=0.3, softness=0.25, attack=0.45, release=0.12, linear=True)
	m = skin_mat(c, 'mat', GOLD, {'sVideo': FACE('video_full'), 'sSoft': FACE('soft')}, {
		'uGrow': [LV('level_l'), LV('level_r'), P_('Flow'), P_('Drips')], 'uMetal': RGB('Metal') + [P_('Roughness')],
		'uSkin': [P_('Skindetail') + f' * ({OVERLAY})', P_('Edge'), P_('Hammered'), P_('Facelight') + f' * ({OVERLAY})'],  # the video is only behind the head in Overlay
		'uMisc': [P_('Origin') + '.menuIndex', 'absTime.seconds % 10000', W, H], 'uGlow': RGB('Glowcolor') + [P_('Edgeglow')]}, 'over')
	skin_geo(c, 'geo_mask', m, 4, SHOWN)
	finish(c)
	pe = c.create(parameterexecuteDAT, 'preset')
	pe.par.op = c
	pe.par.pars = 'Preset'
	pe.par.valuechange = True
	pe.par.onpulse = False
	pe.text = MASK_PRESET
	return c


def build_horns():
	c = element('Horns', 'Push out of the head when the eyebrows go up')
	pars(c, 'Horns', [('Float', 'Length', 'Length (m)', 0.09, 0.02, 0.25), ('Float', 'Thickness', 'Thickness (m)', 0.016, 0.004, 0.04), ('Float', 'Curl', 'Curl', 1.3, 0, 4),
		('Float', 'Splay', 'Splay', 0.35, 0, 1.5), ('RGB', 'Color', 'Color', (0.045, 0.026, 0.018)), ('RGB', 'Tipcolor', 'Tip Color', (0.24, 0.15, 0.09)),
		('Float', 'Roughness', 'Roughness', 0.25, 0, 1), ('Float', 'Metal', 'Metal', 0, 0, 1)])
	trigger_pars(c, 'brows', threshold=0.4, softness=0.3, attack=7, release=4)
	t = tubes(c, 'horns', 2, 'horns')
	m = glsl(c, 'mat', TUBE_VERT, HORNS, {'sTubes': f"op('{t.name}')", 'sVideo': FACE('video_full'), 'sEnv': FACE('env')},
		{'uColor': RGB('Color') + [1], 'uTip': RGB('Tipcolor') + [1], 'uLook': [P_('Roughness'), P_('Metal'), LV(), 0], 'uOver': [OVER, 0, 0, 0]})
	tube_geo(c, 'geo_horns', m, 2, 6, SHOWN)
	T = gnm_runtime.model(G).T
	at = [[float(x) for x in T[v]] + [0.032] for v in gnm_elements.kit(G).horns]
	spill(c, at, (0, 0, 0, -0.45), [LV(), LV(), 0, 0], 'over')
	return finish(c)


def build_halo():
	c = element('Halo', 'A ring of light above the head')
	pars(c, 'Halo', [('Float', 'Radius', 'Radius (m)', 0.075, 0.03, 0.2), ('Float', 'Thickness', 'Thickness (m)', 0.0045, 0.001, 0.02), ('Float', 'Height', 'Height (m)', 0.05, 0, 0.2),
		('Float', 'Tilt', 'Tilt', -18, -90, 90), ('RGB', 'Color', 'Color', (1.0, 0.76, 0.36)), ('Float', 'Roughness', 'Roughness', 0.12, 0, 1), ('Float', 'Glow', 'Glow', 0.8, 0, 2)])
	trigger_pars(c, 'brows', threshold=0.4, softness=0.3, attack=5, release=3)
	c.par.On = c.par.On.default = False
	t = tubes(c, 'halo', 3, 'halo')
	s = {'sTubes': f"op('{t.name}')", 'sVideo': FACE('video_full')}
	m = glsl(c, 'mat', TUBE_VERT, HALO, {**s, 'sEnv': FACE('env')}, {'uColor': RGB('Color') + [1], 'uLook': [P_('Roughness'), P_('Glow') + ' * 0.5', 0, 0], 'uOver': [0, 0, 0, 0]})
	tube_geo(c, 'geo_ring', m, 1, 6, SHOWN)
	m = glsl(c, 'glow_mat', TUBE_VERT, LIGHT, s, {'uColor': RGB('Color') + [P_('Glow')], 'uLook': [0, 0.30, 0.13, 0], 'uOver': [0, 1, 0, 0]}, 'add')
	tube_geo(c, 'geo_glow', m, 3, -1, SHOWN)
	spill(c, [(0, 0.42, 0.03, 0.10)], RGB('Color') + [P_('Glow') + ' * 0.7'], [LV(), 0, 0, 0], 'add')
	return finish(c)


def build_lasers():
	c = element('LaserEyes', 'Beams along the gaze; each eyebrow fires its own eye')
	pars(c, 'Laser Eyes', [('RGB', 'Color', 'Color', (1.0, 0.08, 0.05)), ('Float', 'Width', 'Width', 1, 0.2, 5), ('Float', 'Brightness', 'Brightness', 1, 0, 3),
		('Float', 'Spill', 'Light on the Face', 0.45, 0, 2)])
	trigger_pars(c, 'brows', threshold=0.4, softness=0.3, attack=18, release=14)
	t = tubes(c, 'beam', 6, 'lasers')
	m = glsl(c, 'mat', TUBE_VERT, LIGHT, {'sTubes': f"op('{t.name}')", 'sVideo': FACE('video_full')},
		{'uColor': RGB('Color') + [P_('Brightness')], 'uLook': [0.6, 0.40, 0.16, 0.72], 'uOver': [0, 1, 0, 0]}, 'add')
	tube_geo(c, 'geo_beams', m, 6, -2, SHOWN)
	J = gnm_runtime.model(G).J
	spill(c, [[float(x) for x in J[j]] + [0.045] for j in (2, 3)], RGB('Color') + [P_('Spill')], [LV('level_l'), LV('level_r'), 0, 0], 'add')
	return finish(c)


def build_rope():
	c = element('RopeTongue', 'Stick your tongue out with your mouth open and it unrolls')
	pars(c, 'Rope Tongue', [('Float', 'Length', 'Length (m)', 0.14, 0.04, 0.4), ('Float', 'Gravity', 'Gravity', 1, 0, 2), ('Float', 'Wetness', 'Wetness', 1, 0, 2),
		('RGB', 'Tint', 'Tint', (0.10, 0.55, 0.20)), ('Float', 'Tintamount', 'Tint Amount', 0, 0, 1)])
	trigger_pars(c, 'tongue_out', threshold=0.45, softness=0.25, attack=5, release=10)
	t = tubes(c, 'rope', 1, 'rope')
	m = glsl(c, 'mat', TUBE_VERT, TONGUE, {'sTubes': f"op('{t.name}')", 'sVideo': FACE('video_full'), 'sEnv': FACE('env')},
		{'uLook': [P_('Wetness'), P_('Tintamount'), W, H], 'uTint': RGB('Tint') + [1], 'uOver': [OVER, 0, 0, 0]})
	tube_geo(c, 'geo_rope', m, 1, 6, "op('level')['level'] > 0.02", sides=33)
	return finish(c)


def build_attachment(name='Attachment', note='Any model on the face: a file, or geometry you build in geo_object', anchor='brow_center', on=False):
	c = element(name, note)
	pars(c, 'Attachment', [('File', 'Model', 'Model File (empty = Gem)', ''), ('Menu', 'Anchor', 'Anchor', anchor, list(gnm_elements.ANCHORS)),
		('Menu', 'Ride', 'Rides On', 'skin', ['skin', 'skull']), ('XYZ', 'Offset', 'Offset (mm)', (0, 0, 1)), ('XYZ', 'Rotate', 'Rotate', (0, 0, 0)),
		('Float', 'Size', 'Size (mm)', 9, 1, 200), ('RGB', 'Color', 'Color', (0.75, 0.02, 0.10)), ('Float', 'Roughness', 'Roughness', 0.05, 0, 1),
		('Float', 'Metal', 'Metal (0 = Stone)', 0, 0, 1), ('Float', 'Facets', 'Facets', 1, 0, 1), ('Float', 'Glow', 'Glow', 0, 0, 2)])
	trigger_pars(c, 'always', attack=6, release=6)
	c.par.On = c.par.On.default = on
	a = c.create(scriptCHOP, 'anchor')
	script(a, "parent.Face.op('coeffs')['found'].eval()\n\tgnm_elements.cook_anchor(scriptOp, parent(), parent.Face)")
	m = glsl(c, 'mat', OBJECT_VERT, OBJECT, {'sEnv': FACE('env')}, {'uGrow': [LV(), 0, 0, 0], 'uColor': RGB('Color') + [P_('Roughness')], 'uLook': [P_('Metal'), P_('Facets'), P_('Glow'), 0]})
	g = geo(c, 'geo_object', m, 6, SHOWN)
	for n in ('tx', 'ty', 'tz', 'rx', 'ry', 'rz'):
		g.par[n].expr = f"op('anchor')['{n}']"
	gem = g.create(sphereSOP, 'gem')
	gem.par.type, gem.par.freq = 'poly', 1
	gem.par.radx, gem.par.rady, gem.par.radz = 0.5, 0.5, 0.28
	f = g.create(fileinSOP, 'model')
	f.par.file.expr = 'parent(2).par.Model'
	sw = g.create(switchSOP, 'pick')
	sw.inputConnectors[0].connect(gem)
	sw.inputConnectors[1].connect(f)
	sw.par.input.expr = '1 if parent(2).par.Model.eval() else 0'
	fit = g.create(transformSOP, 'size')
	fit.inputConnectors[0].connect(sw)
	for i, n in enumerate('xyz'):
		fit.par[f'r{n}'].expr = f'parent(2).par.Rotate{n}'
	fit.par.scale.expr = 'parent(2).par.Size / 1000'
	fit.render = fit.display = True
	return finish(c)


BUILD = {'Makeup': build_makeup, 'LivingMask': build_living_mask, 'Horns': build_horns, 'Halo': build_halo, 'LaserEyes': build_lasers,
	'RopeTongue': build_rope, 'Attachment': build_attachment}


def link(names):
	"""One switch per element on the head's own Elements page."""
	pg = next((p for p in G.customPages if p.name == 'Elements'), None) or G.appendCustomPage('Elements')
	for n in names:
		par = 'El' + n.lower()
		if not hasattr(G.par, par):
			pg.appendToggle(par, label=n)
		q = G.par[par]
		q.bindExpr = f"op('./elements/{n}').par.On"


def main():
	G.par.parentshortcut = 'Face'
	path = os.path.join(project.folder, MESH)
	gnm_runtime.model(G).write_uv_obj(path)
	if G.op('elements') is None:
		G.create(baseCOMP, 'elements')
	done = []
	for name, fn in BUILD.items():
		if not ONLY or name in ONLY:
			fn()
			done.append(name)
	link(BUILD)
	if SAVE:
		folder = os.path.join(project.folder, 'tox', 'components', 'face_elements')
		os.makedirs(folder, exist_ok=True)
		for n in done:
			G.op(f'elements/{n}').save(os.path.join(folder, f'{n}.tox'))
	return done


try:
	print(main())
except Exception:
	import traceback
	print('ERR', traceback.format_exc()[-900:])
