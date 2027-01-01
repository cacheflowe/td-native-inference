"""The add-ons of GNMBodyPuppet: a text band and growth worn by the person in the image, hidden where their body is in
front. gnm_body_builder.build() calls add(comp); the geometry is gnm_body_wear.py, the per-frame numbers
gnm_body_wear_runtime.py. Ported from r3f-examples' src/body/occlusion.js and augments/.

Two sources decide what hides an add-on, because neither is enough alone: the GNM body's depth knows front from back but
has no clothes or hair, and a person mask knows the outline but not depth. A pixel is hidden where the mask says
"person" and the body is nearer; where the person sticks out of the mesh, the nearest mesh pixel's depth is used
(a jump flood finds it).
"""
import gnm_body_wear as wear
import wrapper_builder as wb

GRID = 193  # gnm_body.GRID
FLOOD = (384, 216)
PASSES = 6

BAND_DEFORM = f'''// The ribbon's points on the posed body: 8 bones each. Buffer 0 = point + width, 1 = outward normal + u.
uniform samplerBuffer uPose;  // 88 bones x 12 (row-major 3x4)
uniform vec4 uBand;  // time, float, chase (1 = no lag), 0
layout(location = 0) out vec4 outPoint;
layout(location = 1) out vec4 outNormal;
vec4 row(int i) {{
	return vec4(texelFetch(uPose, i).r, texelFetch(uPose, i + 1).r, texelFetch(uPose, i + 2).r, texelFetch(uPose, i + 3).r);
}}
void main() {{
	int x = int(gl_FragCoord.x);
	vec4 P = texelFetch(sTD2DInputs[0], ivec2(x, 0), 0), N = texelFetch(sTD2DInputs[0], ivec2(x, 1), 0);
	vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0);
	for (int half4 = 0; half4 < 2; half4++) {{
		vec4 b = texelFetch(sTD2DInputs[0], ivec2(x, 2 + half4), 0), w = texelFetch(sTD2DInputs[0], ivec2(x, 4 + half4), 0);
		for (int k = 0; k < 4; k++) {{
			int i = int(b[k] + 0.5) * 12;
			r0 += w[k] * row(i); r1 += w[k] * row(i + 4); r2 += w[k] * row(i + 8);
		}}
	}}
	vec3 n = normalize(vec3(dot(r0.xyz, N.xyz), dot(r1.xyz, N.xyz), dot(r2.xyz, N.xyz)));
	vec4 rest = vec4(P.xyz, 1.0);
	vec3 p = vec3(dot(r0, rest), dot(r1, rest), dot(r2, rest)) + n * 0.012 * uBand.y * sin(N.w * 2.1 - uBand.x * 2.4);
	// The ribbon trails a little: chase the last frame's point, never more than 7 cm behind.
	vec4 last = texelFetch(sTD2DInputs[1], ivec2(x, 0), 0);
	vec3 lag = last.w > 0.0 ? mix(last.xyz, p, uBand.z) - p : vec3(0.0);
	float l = length(lag);
	// Written so that a NaN from before the body was loaded gives no lag, instead of feeding back forever.
	p += l <= 0.07 ? lag : l <= 0.25 ? lag * 0.07 / l : vec3(0.0);
	outPoint = vec4(p, P.w);
	outNormal = vec4(n, N.w);
}}
'''

BAND_VERTEX = '''uniform sampler2D sPoint;
uniform sampler2D sOut;
out Vertex { vec3 worldPos; vec3 worldNrm; vec2 st; float u; float z; flat int cameraIndex; } oVert;
vec3 at(int i) { return texelFetch(sPoint, ivec2(clamp(i, 0, textureSize(sPoint, 0).x - 1), 0), 0).xyz; }
void main() {
	int i = int(uv[0].s * float(textureSize(sPoint, 0).x));
	vec4 p = texelFetch(sPoint, ivec2(i, 0), 0), n = texelFetch(sOut, ivec2(i, 0), 0);
	vec3 t = at(i + 1) - at(i - 1);
	if (dot(t, t) < 1e-10) t = at(i) - at(i - 3);
	t = normalize(t + vec3(1e-9));
	vec3 N = normalize(n.xyz - t * dot(n.xyz, t));
	vec4 world = TDDeform(p.xyz + cross(N, t) * p.w * (uv[0].t - 0.5));
	gl_Position = TDWorldToProj(world);
	oVert.worldPos = world.xyz;
	oVert.worldNrm = TDDeformNorm(N);
	oVert.st = vec2(n.w, uv[0].t);
	oVert.u = uv[0].s;
	oVert.cameraIndex = TDCameraIndex();
	oVert.z = -(uTDMats[TDCameraIndex()].cam * world).z;
}
'''

LIGHT = '''vec3 lit(vec3 color, vec3 N, vec3 V, float gloss) {
	vec3 key = normalize(vec3(0.45, 0.7, 0.8)), fill = normalize(vec3(-0.8, 0.1, 0.5));
	float d = 0.85 * max(dot(N, key), 0.0) + 0.3 * max(dot(N, fill), 0.0) + 0.3 * (0.6 + 0.4 * N.y);
	float s = pow(max(dot(N, normalize(key + V)), 0.0), mix(8.0, 90.0, gloss)) * gloss;
	return color * d + s;
}
'''

BAND_PIXEL = '''uniform sampler2D sText;
uniform vec3 uColor;
uniform vec4 uRun;  // shown (share of the length), scroll, repeats per band width, mirrored
in Vertex { vec3 worldPos; vec3 worldNrm; vec2 st; float u; float z; flat int cameraIndex; } iVert;
layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];
''' + LIGHT + '''void main() {
	TDCheckDiscard();
	if (iVert.u > uRun.x) discard;
	vec3 V = normalize(uTDMats[iVert.cameraIndex].camInverse[3].xyz - iVert.worldPos);
	vec3 N = normalize(iVert.worldNrm);
	bool front = dot(N, V) > 0.0;
	if (!front) N = -N;
	// The inside is plain, not mirror writing.
	vec3 c = front ? texture(sText, vec2(fract(iVert.st.x * uRun.z * uRun.w + uRun.y), iVert.st.y)).rgb : uColor * 0.35;
	c = pow(c, vec3(2.2));
	c = pow(max(lit(c, N, V, 0.25) + c * 0.3, 0.0), vec3(0.4545));
	fragColor[0] = TDOutputSwizzle(vec4(c, 1.0));
	for (int i = 1; i < TD_NUM_COLOR_BUFFERS; i++) fragColor[i] = vec4(iVert.z, 0.0, 0.0, 1.0);
}
'''

GROWTH_VERTEX = f'''// One plant per instance, standing on the posed skin: the triangle it grows from is read from the body's vertices.
uniform sampler2D sPos;
uniform sampler2D sNrm;
uniform sampler2D sWhere;  // triangle's vertices, when it grows
uniform sampler2D sHow;  // barycentric u v, size, random
uniform vec4 uGrow;  // grown 0..1, time, size (m), 0
uniform vec3 uWind;  // how far tips are blown, m
out Vertex {{ vec3 worldPos; vec3 worldNrm; vec3 kind; float z; flat int cameraIndex; }} oVert;

vec3 skin(sampler2D s, float i) {{ int k = int(i + 0.5); return texelFetch(s, ivec2(k % {GRID}, k / {GRID}), 0).xyz; }}
vec2 heading(float t, float open, float bow, float sway) {{
	float a = mix(9.0 * t, bow * sin(3.14159265 * pow(t, 0.8)) + sway * t, open);
	return vec2(sin(a), cos(a));
}}

void main() {{
	int id = TDInstanceID();
	ivec2 cell = ivec2(id % {wear.ROOT_GRID[0]}, id / {wear.ROOT_GRID[0]});
	vec4 where = texelFetch(sWhere, cell, 0), how = texelFetch(sHow, cell, 0);
	vec3 bary = vec3(1.0 - how.x - how.y, how.xy);
	vec3 root = skin(sPos, where.x) * bary.x + skin(sPos, where.y) * bary.y + skin(sPos, where.z) * bary.z;
	vec3 up = normalize(skin(sNrm, where.x) * bary.x + skin(sNrm, where.y) * bary.y + skin(sNrm, where.z) * bary.z);

	const float SPREAD = 0.22;  // share of the whole growth that one plant takes
	float g = clamp((uGrow.x * (1.0 + SPREAD) - where.w) / SPREAD, 0.0, 1.0);
	float pop = g < 1.0 ? 1.0 + 2.2 * pow(g - 1.0, 3.0) + 1.2 * pow(g - 1.0, 2.0) : 1.0;  // overshoots a little
	float hue = how.w, turn = fract(how.w * 97.0) * 6.2831853, phase = hue * 40.0 + float(id % 97);
	vec3 p = P, n = N;
	float part = uv[0].s * 4.0, along = P.y;
	if (part > 0.5 && part < 2.5) {{  // petal or leaf: opens like a book, hinged at the heart
		bool leaf = part > 1.5;
		float open = leaf ? 1.25 : mix(0.12, 1.12 + 0.12 * sin(uGrow.y * 1.3 + phase), smoothstep(0.35, 1.0, g));
		float a = open * (0.62 + 0.5 * P.y), s = sin(P.z), c = cos(P.z);
		vec2 rise = vec2(sin(a), cos(a)) * P.y * (leaf ? 1.15 : 1.0);
		p = vec3(s * rise.x + c * P.x, rise.y + P.x * P.x * (leaf ? 0.3 : 0.9), c * rise.x - s * P.x);
		n = normalize(vec3(-s * cos(a) - c * P.x * 1.2, sin(a), -c * cos(a) + s * P.x * 1.2));
		if (leaf) p.y -= 0.12;
	}} else if (part > 2.5) {{  // tendril: a tight curl that unrolls into a reaching S, then sways
		float open = smoothstep(0.1, 1.0, g), t = P.y;
		float bow = 0.55 + 0.6 * fract(hue * 13.0), sway = 0.22 * sin(uGrow.y * 1.1 + phase);
		vec2 c = vec2(0.0);
		for (int i = 0; i < 8; i++) c += heading(t * (float(i) + 0.5) / 8.0, open, bow, sway);
		c *= t / 8.0;
		vec2 d = heading(t, open, bow, sway);
		p = vec3(c.x + P.x * d.y, c.y - P.x * d.x, P.z);
		n = vec3(N.x * d.y, -N.x * d.x, N.z);
	}}
	// It leans toward the light and with the wind the body's own movement makes.
	vec3 lean = normalize(up + vec3(0.0, 0.3, 0.0) + 0.22 * vec3(sin(phase), 0.0, cos(phase * 1.7)));
	vec3 side = normalize(cross(lean, abs(lean.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
	vec3 across = cos(turn) * side + sin(turn) * cross(side, lean);
	mat3 B = mat3(across, lean, cross(across, lean));
	float size = uGrow.z * how.z * max(pop, 0.0) * step(1e-4, g);
	vec4 world = TDDeform(root - up * 0.002 + B * p * size + uWind * p.y * p.y * size * 6.0);
	gl_Position = TDWorldToProj(world);
	oVert.worldPos = world.xyz;
	oVert.worldNrm = TDDeformNorm(B * n);
	oVert.kind = vec3(part, along, hue);
	oVert.cameraIndex = TDCameraIndex();
	oVert.z = -(uTDMats[TDCameraIndex()].cam * world).z;
}}
'''

GROWTH_PIXEL = '''uniform vec3 uColor0;
uniform vec3 uColor1;
uniform vec3 uColor2;
uniform vec4 uLook;  // solid colour (crystals), metal, 0, 0
in Vertex { vec3 worldPos; vec3 worldNrm; vec3 kind; float z; flat int cameraIndex; } iVert;
layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];
''' + LIGHT + '''void main() {
	TDCheckDiscard();
	vec3 V = normalize(uTDMats[iVert.cameraIndex].camInverse[3].xyz - iVert.worldPos);
	vec3 N = normalize(iVert.worldNrm);
	if (dot(N, V) < 0.0) N = -N;
	float part = iVert.kind.x, along = iVert.kind.y, hue = iVert.kind.z;
	vec3 a = pow(uColor0, vec3(2.2)), b = pow(uColor1, vec3(2.2)), leaf = pow(uColor2, vec3(2.2)), c;
	if (part > 2.5) c = mix(leaf, a, smoothstep(0.0, 0.8, along));
	else if (part > 1.5) c = leaf * (0.65 + 0.6 * hue) * (0.75 + 0.35 * along);
	else if (part > 0.5) {  // deep at the heart, pale at the rim; some flower in the second colour
		vec3 k = mix(a, b, step(0.78, hue));
		c = mix(k * k * 0.45, mix(k, vec3(1.0), 0.55 * fract(hue * 7.0)), smoothstep(0.1, 0.75, along));
	} else c = uLook.x > 0.5 ? mix(mix(a, b, hue), vec3(1.0), 0.45 * smoothstep(0.4, 1.0, along)) : b;
	if (uLook.y > 0.5) {
		vec3 R = reflect(-V, N);
		float box = smoothstep(0.55, 0.62, R.y) * smoothstep(0.75, 0.6, abs(R.x)) + 0.8 * smoothstep(0.72, 0.8, abs(R.x)) * smoothstep(-0.5, 0.0, R.y);
		c = c * (mix(0.05, 0.5, smoothstep(-0.25, 0.9, R.y)) + box) + 0.3 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
	} else c = lit(c, N, V, uLook.x > 0.5 ? 0.9 : 0.12) + c * 0.2;
	fragColor[0] = TDOutputSwizzle(vec4(pow(max(c, 0.0), vec3(0.4545)), 1.0));
	for (int i = 1; i < TD_NUM_COLOR_BUFFERS; i++) fragColor[i] = vec4(iVert.z, 0.0, 0.0, 1.0);
}
'''

DEPTH_PIXEL = '''// The body's distance from the camera, nothing else: it is never seen.
in Vertex { vec3 worldPos; vec3 worldNrm; float bare; flat int part; flat int cameraIndex; } iVert;
layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];
void main() {
	TDCheckDiscard();
	for (int i = 0; i < TD_NUM_COLOR_BUFFERS; i++)
		fragColor[i] = vec4(-(uTDMats[iVert.cameraIndex].cam * vec4(iVert.worldPos, 1.0)).z, 0.0, 0.0, 1.0);
}
'''

FLOOD_PIXEL = f'''// Jump flood: every pixel learns the nearest body pixel (uv) and its depth. One pass per halving of the step.
out vec4 fragColor;
void main() {{
	vec2 uv = vUV.st;
	if (uTDPass == 0) {{
		vec4 b = texture(sTD2DInputs[0], uv);
		fragColor = b.a > 0.5 ? vec4(uv, b.r / b.a, 1.0) : vec4(0.0);  // edges average with the background
		return;
	}}
	vec2 res = uTDOutputInfo.res.zw;
	float jump = float(1 << ({PASSES} - uTDPass));
	vec4 best = vec4(0.0);
	float nearest = 1e9;
	for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {{
		vec2 at = uv + vec2(x, y) * jump / res;
		if (any(lessThan(at, vec2(0.0))) || any(greaterThan(at, vec2(1.0)))) continue;
		vec4 s = texture(sTD2DInputs[0], at);
		if (s.a < 0.5) continue;
		vec2 d = (s.xy - uv) * res;
		if (dot(d, d) < nearest) {{ nearest = dot(d, d); best = s; }}
	}}
	fragColor = best;
}}
'''

COMPOSE = '''// The add-ons where nothing hides them. Inputs: add-ons, their depth, body depth, flood, person mask.
uniform vec4 uOptions;  // use the mask, shadow
out vec4 fragColor;
const float REACH = 0.14;  // how far past the mesh its depth still counts, x picture height
float wornZ(vec2 uv) { vec4 d = texture(sTD2DInputs[1], uv); return d.a > 0.01 ? d.r / d.a : 1e4; }  // edges average with the background
float bodyZ(vec2 uv) {
	vec4 b = texture(sTD2DInputs[2], uv);
	if (b.a > 0.5) return b.r / b.a;
	vec4 s = texture(sTD2DInputs[3], uv);
	float aspect = uTDOutputInfo.res.z / uTDOutputInfo.res.w;
	return uOptions.x > 0.5 && s.a > 0.5 && length((s.xy - uv) * vec2(aspect, 1.0)) < REACH ? s.b : 1e4;
}
float hides(vec2 uv, float z) { return smoothstep(0.0, 0.008, z - bodyZ(uv)); }
void main() {
	vec2 uv = vUV.st, px = uTDOutputInfo.res.xy;
	vec4 worn = texture(sTD2DInputs[0], uv);
	float person = uOptions.x > 0.5 ? smoothstep(0.35, 0.65, texture(sTD2DInputs[4], uv).r) : 1.0;
	if (worn.a > 0.0) {
		float z = wornZ(uv);
		float hidden = 0.25 * (hides(uv + px * vec2(0.5, 0.25), z) + hides(uv + px * vec2(-0.25, 0.5), z)
			+ hides(uv + px * vec2(-0.5, -0.25), z) + hides(uv + px * vec2(0.25, -0.5), z));
		worn *= 1.0 - hidden * person;
	}
	// A soft contact shadow on the person: something worn close in front, a little toward the light.
	float dark = 0.0, here = bodyZ(uv);
	if (uOptions.y > 0.0 && worn.a < 1.0 && here < 1e3) {
		vec2 reach = vec2(-0.02, 0.035) / here * 2.0;
		for (int i = 1; i <= 8; i++) {
			float ahead = here - wornZ(uv + reach * float(i) / 8.0);
			dark += step(0.0, ahead) * step(ahead, 0.25) * (1.0 - float(i - 1) / 8.0) / 4.5;
		}
		dark *= uOptions.y * person * (uOptions.x > 0.5 ? 1.0 : step(0.5, texture(sTD2DInputs[2], uv).a)) * (1.0 - worn.a);
	}
	fragColor = TDOutputSwizzle(vec4(worn.rgb, worn.a + dark));
}
'''

KINDS = (['flowers', 'crystals', 'tendrils'], ['Flowers', 'Crystals', 'Tendrils'])
PALETTES = (['own', 'blossom', 'ice', 'acid', 'chrome'], ['Its Own', 'Blossom', 'Ice', 'Acid', 'Chrome'])


def _menu(page, name, label, options, default, text):
	p = page.appendMenu(name, label=label)[0]
	p.menuNames, p.menuLabels = options
	p.default = p.val = default
	p.help = text
	return p


def pages(comp):
	page = comp.appendCustomPage('Wear')
	wb._page_par(page, 'Toggle', 'Hidebody', 'Hide Body', False, 'Over Image: the body is not drawn, it only hides what the '
		'person wears, so the add-ons pass behind them and come out in front.')
	wb._page_par(page, 'Toggle', 'Usemask', 'Use Person Mask', True, "With a mask in the fourth input (MediaPipe Segment, a "
		"matte), the person's own outline hides the add-ons, clothes and hair included. Without one, the body's outline does.")
	wb._page_par(page, 'Float', 'Wearshadow', 'Shadow', 0.4, 'A soft shadow of the add-ons on the person.', 0.0, 1.0)
	p = wb._page_par(page, 'Toggle', 'Band', 'Text Band', False, 'A printed ribbon wound around the body.')
	p.startSection = True
	wb._page_par(page, 'Str', 'Bandtext', 'Text', 'GNM BODY', '')
	_menu(page, 'Route', 'Route', (list(wear.ROUTES), ['Torso', 'Torso + Right Arm', 'Torso + Left Arm']), 'torso', 'Where it runs.')
	wb._page_par(page, 'Float', 'Turns', 'Turns', 2.0, 'Times around the torso.', 0.5, 4.0)
	wb._page_par(page, 'Float', 'Bandwidth', 'Width (m)', 0.1, '', 0.04, 0.2)
	wb._page_par(page, 'Float', 'Bandgap', 'Distance (m)', 0.03, 'From the skin: raise it over thick clothes.', 0.01, 0.12)
	wb._page_par(page, 'Float', 'Bandfloat', 'Float', 0.3, 'How loosely it follows: 0 = fixed to the body.', 0.0, 1.0)
	wb._page_par(page, 'Float', 'Bandscroll', 'Scroll (m/s)', 0.15, 'How fast the text runs along it.', -1.0, 1.0)
	wb._page_par(page, 'Toggle', 'Bandmirror', 'Mirrored Image', False, 'The input picture is a mirror image: the letters run '
		'the other way, so they still read on screen.')
	for name, label, color in (('Bandcolor', 'Color', (0.95, 0.9, 0.1)), ('Bandink', 'Text Color', (0.04, 0.04, 0.05))):
		for p, v in zip(page.appendRGB(name, label=label), color):
			p.default = p.val = v
	p = wb._page_par(page, 'Toggle', 'Growth', 'Growth', False, 'Plants that sprout from the skin and follow it.')
	p.startSection = True
	_menu(page, 'Kind', 'What Grows', KINDS, 'flowers', '')
	_menu(page, 'Palette', 'Colors', PALETTES, 'own', '')
	_menu(page, 'Origin', 'Spreads', (['heart', 'feet', 'hands'], ['Heart Out', 'Feet Up', 'Hands In']), 'heart', 'Where it starts.')
	_menu(page, 'When', 'Grows', (['always', 'still'], ['Always', 'Standing Still']), 'always',
		'Standing Still: it creeps over whoever holds still, and shrinks back when they move.')
	wb._page_par(page, 'Float', 'Seconds', 'Seconds to Cover', 6.0, '', 1.0, 30.0)
	wb._page_par(page, 'Float', 'Coverage', 'Coverage', 1.0, '', 0.0, 1.0)
	wb._page_par(page, 'Float', 'Density', 'Density', 0.6, '', 0.05, 1.0)
	wb._page_par(page, 'Float', 'Growthsize', 'Size', 1.0, '', 0.3, 2.5)


def _glsl(comp, name, shader, size, fmt, x, y, tops):
	node = comp.create('glslTOP', name)
	node.par.pixeldat.eval().text = shader
	if size:
		node.par.outputresolution = 'custom'
		node.par.resolutionw, node.par.resolutionh = size
	node.par.format = fmt
	node.par.tops = tops
	node.nodeX, node.nodeY = x, y
	return node


def _mat(comp, name, vertex, pixel, x, y, samplers, vecs):
	mat = comp.create('glslMAT', name)
	for docked in list(mat.docked):
		docked.destroy()
	for kind, text in (('vertex', vertex), ('pixel', pixel)):
		dat = comp.create('textDAT', f'{name}_{kind}')
		dat.text = text
		dat.dock = mat
	mat.par.vdat, mat.par.pdat = f'{name}_vertex', f'{name}_pixel'
	if samplers:
		mat.seq.sampler.numBlocks = len(samplers)
		for i, (uniform, top, wrap) in enumerate(samplers):
			mat.par[f'sampler{i}name'], mat.par[f'sampler{i}top'] = uniform, top
			if wrap:
				mat.par[f'sampler{i}extendu'] = 'repeat'
	if vecs:
		mat.seq.vec.numBlocks = len(vecs)
		for i, (uniform, values) in enumerate(vecs):
			mat.par[f'vec{i}name'] = uniform
			for axis, e in zip('xyzw', values):
				wb_expr(mat.par[f'vec{i}value{axis}'], e)
	mat.nodeX, mat.nodeY = x, y
	return mat


def wb_expr(par, expression):
	par.mode = type(par.mode).EXPRESSION
	par.expr = expression


def _geometry(comp, name, mat, x, y):
	geo = comp.create('geometryCOMP', name)
	for child in list(geo.children):
		child.destroy()
	mesh = geo.create('fileinSOP', 'mesh')
	mesh.par.file = ''
	mesh.render = mesh.display = True
	geo.par.material = mat.name
	geo.nodeX, geo.nodeY = x, y
	return geo


def add(comp, script):
	"""The add-ons' nodes, right of and below the body's. script(comp, kind, name, call): a Script OP whose cook is
	component.<call>."""
	mask = comp.create('inTOP', 'in_mask')
	mask.par.connectorder = 4
	mask.nodeX, mask.nodeY = 0, 450
	clock = comp.create('constantCHOP', 'clock')
	clock.par.const0name = 'time'
	wb_expr(clock.par.const0value, 'absTime.seconds if parent().par.Band or parent().par.Growth or '
		"op('wear')['active'] else 0")
	clock.nodeX, clock.nodeY = 400, 500
	state = script(comp, 'scriptCHOP', 'wear', 'cook_wear')
	state.inputConnectors[0].connect(clock)
	state.nodeX, state.nodeY = 600, 500
	for i, name in enumerate(('band_rest', 'plant_where', 'plant_how')):
		t = script(comp, 'scriptTOP', name, 'cook_wear_texture')
		t.par.format = 'rgba32float'
		t.nodeX, t.nodeY = 800, 500 + i * 150

	w = lambda c: f"op('wear')['{c}']"
	band = _glsl(comp, 'band', BAND_DEFORM, (wear.MAX_POINTS, 1), 'rgba32float', 1200, 500, '')
	band.par.numcolorbufs = 2
	band.par.inputfiltertype = 'nearest'
	band.par.array0name, band.par.array0type, band.par.array0arraytype, band.par.array0chop = 'uPose', 'float', 'texturebuffer', 'pose'
	band.par.vec0name = 'uBand'
	for axis, e in zip('xyz', (w('time'), 'parent().par.Bandfloat', w('chase'))):
		wb_expr(band.par[f'vec0value{axis}'], e)
	last = comp.create('feedbackTOP', 'band_last')
	last.par.top = 'band'
	last.nodeX, last.nodeY = 1000, 350
	last.inputConnectors[0].connect(comp.op('band_rest'))
	band.par.tops = 'band_rest band_last'
	outward = comp.create('renderselectTOP', 'band_normal')
	outward.par.top, outward.par.bufferindex = 'band', 1
	outward.nodeX, outward.nodeY = 1400, 400
	text = comp.create('textTOP', 'band_text')
	text.par.outputresolution = 'custom'
	text.par.resolutionh = 256
	text.par.fontautosize = 'none'
	text.par.fontsizex = 180
	text.par.fontsizexunit = 'pixels' if 'pixels' in text.par.fontsizexunit.menuNames else text.par.fontsizexunit.menuNames[0]
	text.par.bold = True
	text.par.text = ''
	wb_expr(text.par.text, "(parent().par.Bandtext.eval().strip() or ' ') + '   '")
	text.par.alignx, text.par.aligny = 'left', 'center'
	text.par.bgalpha = 1
	for c in 'rgb':
		wb_expr(text.par[f'fontcolor{c}'], f'parent().par.Bandink{c}')
		wb_expr(text.par[f'bgcolor{c}'], f'parent().par.Bandcolor{c}')
	text.nodeX, text.nodeY = 1200, 650
	band_mat = _mat(comp, 'band_mat', BAND_VERTEX, BAND_PIXEL, 1600, 400,
		[('sPoint', 'band', False), ('sOut', 'band_normal', False), ('sText', 'band_text', True)],
		[('uColor', [f'parent().par.Bandcolor{c}' for c in 'rgb']),
			('uRun', [w('shown'), w('scroll'), "op('band_text').height / max(1, op('band_text').width)", '-1 if parent().par.Bandmirror else 1'])])
	band_geo = _geometry(comp, 'band_geo', band_mat, 1600, 550)
	wb_expr(band_geo.par.render, f"{w('shown')} > 0")

	growth_mat = _mat(comp, 'growth_mat', GROWTH_VERTEX, GROWTH_PIXEL, 1600, 700,
		[('sPos', 'deform', False), ('sNrm', 'normals', False), ('sWhere', 'plant_where', False), ('sHow', 'plant_how', False)],
		[('uGrow', [w('grown'), w('time'), w('size')]), ('uWind', [w(f'wind{a}') for a in 'xyz']),
			*((f'uColor{i}', [w(f'c{i}{c}') for c in 'rgb']) for i in range(3)), ('uLook', [w('solid'), w('metal')])])
	growth = _geometry(comp, 'growth_geo', growth_mat, 1600, 850)
	growth.par.instancing = True
	growth.par.instancecountmode = 'manual'
	wb_expr(growth.par.numinstances, f"max(1, int({w('plants')}))")
	wb_expr(growth.par.render, f"{w('grown')} > 0.001")

	size = {'resolutionw': "op('render').width", 'resolutionh': "op('render').height"}

	def render(name, geometry, fmt, aa, y):
		r = comp.create('renderTOP', name)
		wb_expr(r.par.camera, "op('render').par.camera.eval()")
		r.par.geometry, r.par.lights = geometry, ''
		r.par.outputresolution = 'custom'
		for p, e in size.items():
			wb_expr(r.par[p], e)
		r.par.bgcolora, r.par.antialias, r.par.format = 0, aa, fmt
		r.nodeX, r.nodeY = 1800, y
		return r
	worn = render('worn', 'band_geo growth_geo', 'rgba16float', 'aa4', 500)
	worn.par.numcolorbufs = 2
	depth_mat = _mat(comp, 'depth_mat', comp.op('mat_vertex').text, DEPTH_PIXEL, 1600, 250,
		[('sPos', 'deform', False), ('sNrm', 'normals', False), ('sSurface', 'surface', False)], [])
	body_depth = render('body_depth', 'body', 'rgba32float', 'aa1', 350)
	body_depth.par.overridemat = depth_mat.name
	worn_depth = comp.create('renderselectTOP', 'worn_depth')
	worn_depth.par.top, worn_depth.par.bufferindex = 'worn', 1
	worn_depth.nodeX, worn_depth.nodeY = 2000, 600
	flood = _glsl(comp, 'flood', FLOOD_PIXEL, FLOOD, 'rgba32float', 2000, 350, 'body_depth')
	flood.par.npasses = PASSES + 1
	flood.par.inputfiltertype = 'nearest'
	wearing = _glsl(comp, 'wearing', COMPOSE, None, 'rgba16float', 2200, 500, 'worn worn_depth body_depth flood in_mask')
	wearing.par.outputresolution = 'custom'
	for p, e in size.items():
		wb_expr(wearing.par[p], e)
	wearing.par.vec0name = 'uOptions'
	wb_expr(wearing.par.vec0valuex, "1 if parent().par.Usemask and len(op('in_mask').inputs) + len(parent().inputConnectors[3].connections) else 0")
	wb_expr(wearing.par.vec0valuey, 'parent().par.Wearshadow')
	return wearing
