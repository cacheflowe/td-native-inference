"""Build /project1/Demos/FlowFlowed (run inside TD through the bridge's /run): optical flow that flows on itself. NeuFlow v2
or TouchDesigner's own Optical Flow TOP (**Flow Source**) measures how the picture moves; a small fluid solver carries that motion along itself, so it spreads and swirls on after
the movement that caused it.

	camera -> NeuFlowV2 | optical_flow -> flow -> push -> swirl -> divergence -> pressure -> field -> (feedback to push)
	picture + field -> liquid (the picture carried by the field)

The field keeps the flow's format (R right, G up, screen widths per second, 32-bit float), so out1 works wherever an
Optical Flow TOP does. out2 is the picture. Rebuilds the inside only: the COMP, its wires and its settings are kept.
"""
import json
import sys
from pathlib import Path

HOME = globals().get('HOME') or '/project1/Demos'
NAME = 'FlowFlowed'

python_dir = (Path(project.folder) / 'python').as_posix()
if python_dir not in sys.path:
	sys.path.insert(0, python_dir)
import wrapper_builder

HEAD = '''out vec4 fragColor;
#define TEX(i, p) texelFetch(sTD2DInputs[i], clamp(p, ivec2(0), textureSize(sTD2DInputs[i], 0) - 1), 0)
'''
ARRIVED = '''// One pixel: did a new picture arrive this frame? R: 1 = yes, G: seconds since the last one, B: gap before it.
// Input 0: last frame's answer, 1: the picture, 2: last frame's picture.
uniform vec4 uStep;	// seconds per project frame
''' + HEAD + '''void main()
{
	float gap = TEX(0, ivec2(0)).g + uStep.x;
	bool fresh = false;
	for (int i = 0; i < 64 * 36 && !fresh; i++) {
		vec2 uv = (vec2(i % 64, i / 64) + 0.5) / vec2(64.0, 36.0);
		ivec2 p = ivec2(uv * vec2(textureSize(sTD2DInputs[1], 0)));
		fresh = TEX(1, p).rgb != TEX(2, p).rgb;
	}
	fragColor = fresh ? vec4(1.0, 0.0, gap, 1.0) : vec4(0.0, gap, TEX(0, ivec2(0)).b, 1.0);
}
'''
HOLD = '''// The Optical Flow TOP assumes a new picture every project frame. A 24 or 30 fps source in a 60 fps project then reads
// too fast on new pictures and zero between them: scale by the real gap, and hold until the next picture.
// Input 0: last frame's result, 1: the Optical Flow TOP, 2: arrived.
uniform vec4 uStep;	// seconds per project frame
''' + HEAD + '''void main()
{
	vec4 arrived = TEX(2, ivec2(0));
	vec2 v = arrived.g < 0.25 ? texture(sTD2DInputs[0], vUV.st).xy : vec2(0.0);
	if (arrived.r > 0.5) {
		v = vec2(0.0);
		for (int i = 0; i < 16; i++)	// average over this pixel's area
			v += texture(sTD2DInputs[1], vUV.st + (vec2(i % 4, i / 4) - 1.5) * 0.25 * uTDOutputInfo.res.xy).xy / 16.0;
		v *= uStep.x / clamp(arrived.b, uStep.x, 0.1);
	}
	fragColor = vec4(v, 0.0, 1.0);
}
'''
PUSH = '''// 1. The field carries itself (looks back along its own motion), spreads a little, fades, and takes the new flow.
// Input 0: last frame's field, input 1: the optical flow. Velocities are screen widths per second.
uniform vec4 uMove;	// dt, carry speed, aspect (w / h), reset
uniform vec4 uFeel;	// push, persistence (share left after a second), spread, unused
''' + HEAD + '''void main()
{
	vec2 px = uTD2DInfos[0].res.xy;
	vec2 v = texture(sTD2DInputs[0], vUV.st).xy;
	vec2 from = vUV.st - v * uMove.x * uMove.y * vec2(1.0, uMove.z);
	v = texture(sTD2DInputs[0], from).xy;
	vec2 around = texture(sTD2DInputs[0], from + vec2(px.x, 0)).xy + texture(sTD2DInputs[0], from - vec2(px.x, 0)).xy
		+ texture(sTD2DInputs[0], from + vec2(0, px.y)).xy + texture(sTD2DInputs[0], from - vec2(0, px.y)).xy;
	v = mix(v, around * 0.25, uFeel.z);
	v *= pow(max(uFeel.y, 1e-4), uMove.x);
	vec2 flow = texture(sTD2DInputs[1], vUV.st).xy;
	// Where the picture moves the field follows it; where it's still the field is left alone (no brake).
	v = mix(v, flow * uFeel.x, smoothstep(0.02, 0.15, length(flow)) * min(uFeel.x, 1.0) * (1.0 - exp(-uMove.x * 20.0)));
	float speed = length(v);
	if (speed > 4.0) v *= 4.0 / speed;
	vec2 wall = smoothstep(vec2(0.0), px * 2.0, min(vUV.st, 1.0 - vUV.st));
	v *= wall.x * wall.y * (1.0 - uMove.w);
	if (any(isnan(v)) || any(isinf(v))) v = vec2(0.0);
	fragColor = vec4(v, 0.0, 1.0);
}
'''
SWIRL = '''// 2. Vorticity confinement: gives back the small eddies the grid blurs away.
uniform vec4 uSwirl;	// amount
''' + HEAD + '''float curl(ivec2 p)
{
	return 0.5 * (TEX(0, p + ivec2(1, 0)).y - TEX(0, p - ivec2(1, 0)).y - TEX(0, p + ivec2(0, 1)).x + TEX(0, p - ivec2(0, 1)).x);
}
void main()
{
	ivec2 p = ivec2(gl_FragCoord.xy);
	vec2 v = TEX(0, p).xy;
	vec2 n = 0.5 * vec2(abs(curl(p + ivec2(1, 0))) - abs(curl(p - ivec2(1, 0))), abs(curl(p + ivec2(0, 1))) - abs(curl(p - ivec2(0, 1))));
	n /= length(n) + 1e-5;
	v += uSwirl.x * curl(p) * vec2(n.y, -n.x);
	fragColor = vec4(v, 0.0, 1.0);
}
'''
DIVERGENCE = '''// 3. How much the field piles up or thins out at each pixel (B). Alpha is the pressure, solved next.
''' + HEAD + '''void main()
{
	ivec2 p = ivec2(gl_FragCoord.xy);
	float d = 0.5 * (TEX(0, p + ivec2(1, 0)).x - TEX(0, p - ivec2(1, 0)).x + TEX(0, p + ivec2(0, 1)).y - TEX(0, p - ivec2(0, 1)).y);
	fragColor = vec4(TEX(0, p).xy, d, 0.0);
}
'''
PRESSURE = '''// 4. Jacobi steps, one per pass (the GLSL TOP's Passes): each pass reads the one before. More passes reach farther.
''' + HEAD + '''void main()
{
	ivec2 p = ivec2(gl_FragCoord.xy);
	vec4 c = TEX(0, p);
	float sum = TEX(0, p + ivec2(1, 0)).a + TEX(0, p - ivec2(1, 0)).a + TEX(0, p + ivec2(0, 1)).a + TEX(0, p - ivec2(0, 1)).a;
	fragColor = vec4(c.xyz, (sum - c.b) * 0.25);
}
'''
FIELD = '''// 5. The pressure pushes the field outward: motion moves what is around it, like a fluid.
''' + HEAD + '''void main()
{
	ivec2 p = ivec2(gl_FragCoord.xy);
	vec2 g = 0.5 * vec2(TEX(0, p + ivec2(1, 0)).a - TEX(0, p - ivec2(1, 0)).a, TEX(0, p + ivec2(0, 1)).a - TEX(0, p - ivec2(0, 1)).a);
	fragColor = vec4(TEX(0, p).xy - g, 0.0, 1.0);
}
'''
LIQUID = '''// The picture carried by the field. Input 0: last frame's result, 1: the picture, 2: the field.
uniform vec4 uMove;	// dt, carry speed, aspect (w / h), reset
uniform vec4 uRefresh;	// how fast the live picture comes back (per second)
out vec4 fragColor;
void main()
{
	vec2 v = texture(sTD2DInputs[2], vUV.st).xy;
	vec4 carried = texture(sTD2DInputs[0], vUV.st - v * uMove.x * uMove.y * vec2(1.0, uMove.z));
	vec4 live = texture(sTD2DInputs[1], vUV.st);
	fragColor = mix(carried, live, max(uMove.w, 1.0 - exp(-uMove.x * uRefresh.x)));
}
'''
COLOR = '''// The field as color, to look at: hue = direction, brightness = speed.
out vec4 fragColor;
void main()
{
	vec2 v = texture(sTD2DInputs[0], vUV.st).xy;
	vec3 hue = 0.5 + 0.5 * cos(atan(v.y, v.x) - vec3(0.0, 2.094, 4.189));
	fragColor = TDOutputSwizzle(vec4(hue * (1.0 - exp(-3.0 * length(v))), 1.0));
}
'''


def build(home):
	comp = home.op(NAME) or home.create(baseCOMP, NAME)
	kept = {p.name: p.val for p in comp.customPars if p.mode == ParMode.CONSTANT and not p.isPulse and not p.readOnly}
	for node in comp.children:
		if node.valid and node.name not in ('in1', 'in2', 'out1', 'out2', 'icon'):
			node.destroy()
	comp.destroyCustomPars()
	page = comp.appendCustomPage('Fluid')
	par = lambda *a: wrapper_builder._page_par(page, *a)
	par('Toggle', 'Active', 'Active', False, 'Measures the motion and drives the fluid. Off: the fluid runs out.')
	menu = page.appendMenu('Flowsource', label='Flow Source')[0]
	menu.menuNames, menu.menuLabels = ['neuflow', 'opticalflow'], ['NeuFlow v2 (model)', 'Optical Flow TOP (no model)']
	menu.val = menu.default = 'neuflow'
	menu.help = 'What measures the motion. The Optical Flow TOP loads no model; it needs an NVIDIA card with hardware optical flow (RTX or GTX 16).'
	par('Float', 'Speed', 'Carry Speed', 1.5, 'How fast motion travels along itself. 1 = its real speed.', 0, 4)
	par('Float', 'Push', 'Push', 1.5, 'How hard the picture\'s motion drives the fluid.', 0, 4)
	par('Float', 'Persistence', 'Persistence', 0.5, 'Share of the motion left after one second.', 0, 1)
	par('Float', 'Spread', 'Spread', 0.05, 'Blurs the motion into its neighbors each frame: higher = thicker.', 0, 1)
	par('Float', 'Swirl', 'Swirl', 0.3, 'Strengthens small eddies.', 0, 1)
	par('Int', 'Passes', 'Pressure Passes', 40, 'How far motion pushes what is around it. 0-1 turns it off.', 1, 80)
	par('Int', 'Simheight', 'Field Height', 180, 'Resolution of the fluid, in rows.', 90, 540)
	par('Float', 'Refresh', 'Picture Refresh', 1.5, 'How fast the live picture comes back in TOP 2, per second.', 0, 10)
	page.appendPulse('Reset', label='Reset')[0].help = 'Stops the fluid.'
	for name, value in kept.items():
		if hasattr(comp.par, name):
			comp.par[name] = value

	def make(kind, name, x, y, *inputs):
		node = comp.op(name) or comp.create(kind, name)
		node.nodeX, node.nodeY = x, y
		for index, source in enumerate(inputs):
			node.inputConnectors[index].connect(source)
		return node

	def shader(name, x, y, code, inputs, uniforms=(), size=None):
		node = make(glslTOP, name, x, y, *inputs)
		dat = node.par.pixeldat.eval() or comp.create(textDAT, f'{name}_pixel')
		dat.name, dat.text = f'{name}_pixel', code
		node.par.pixeldat = dat.name
		for extra in [d for d in node.docked if d != dat]:	# the unused compute and info DATs
			extra.destroy()
		dat.nodeX, dat.nodeY = x, y - 130
		node.par.format = 'rgba32float'
		node.par.inputextenduv = 'hold'
		width, height = size or ("2 * round(parent().par.Simheight * op('source').width / max(1, op('source').height) / 2)", 'parent().par.Simheight')
		node.par.outputresolution = 'custom'
		node.par.resolutionw.expr, node.par.resolutionh.expr = width, height
		node.seq.vec.numBlocks = max(1, len(uniforms))
		for index, (uniform, values) in enumerate(uniforms):
			node.par[f'vec{index}name'] = uniform
			for axis, value in zip('xyzw', values):
				node.par[f'vec{index}value{axis}'].expr = value
		return node

	camera = make(inTOP, 'in1', 0, 0)
	picture_in = make(inTOP, 'in2', 0, 300)
	source = make(nullTOP, 'source', 150, 0, camera)
	picture = make(switchTOP, 'picture', 300, 300, source, picture_in)
	picture.par.index.expr = 'len(parent().inputConnectors[1].connections) > 0'

	flow = wrapper_builder.build(wrapper_builder.load_spec('NeuFlowV2'), comp)
	flow.nodeX, flow.nodeY = 300, 0
	flow.inputConnectors[0].connect(source)
	flow.par.Active.expr = "parent().par.Active and parent().par.Flowsource == 'neuflow'"
	optical = make(opticalflowTOP, 'optical_flow', 300, -150, source)

	dt = 'min(absTime.stepSeconds, 0.05)'
	aspect = 'me.width / max(1, me.height)'
	move = ('uMove', (dt, 'parent().par.Speed', aspect, "1 if absTime.frame - parent().fetch('reset_frame', -99, search=False) < 3 else 0"))
	start = make(constantTOP, 'empty', 450, -150)
	for channel in ('colorr', 'colorg', 'colorb'):
		start.par[channel] = 0
	start.par.format, start.par.outputresolution = 'rgba32float', 'custom'
	step = ('uStep', (dt,))
	last_source = make(feedbackTOP, 'last_source', 300, -450, source)
	last_source.par.top = 'source'
	last_arrived = make(feedbackTOP, 'last_arrived', 300, -600, start)
	arrived = shader('arrived', 450, -450, ARRIVED, [last_arrived, source, last_source], [step], ('1', '1'))
	last_arrived.par.top = 'arrived'
	last_held = make(feedbackTOP, 'last_held', 600, -600, start)
	held = shader('held', 600, -300, HOLD, [last_held, optical, arrived], [step])
	last_held.par.top = 'held'
	# Only the chosen source cooks; with Active off neither does, and the fluid gets no push.
	flow_out = make(switchTOP, 'flow', 600, 0, start, next(c for c in flow.outputConnectors if c.outOP.isTOP), held)
	flow_out.par.index.expr = '(1 + parent().par.Flowsource.menuIndex) if parent().par.Active else 0'
	last = make(feedbackTOP, 'last_field', 600, -150, start)
	push = shader('push', 750, 0, PUSH, [last, flow_out], [move, ('uFeel', ('parent().par.Push', 'parent().par.Persistence', 'parent().par.Spread'))])
	swirl = shader('swirl', 900, 0, SWIRL, [push], [('uSwirl', ('parent().par.Swirl',))])
	divergence = shader('divergence', 1050, 0, DIVERGENCE, [swirl])
	pressure = shader('pressure', 1200, 0, PRESSURE, [divergence])
	pressure.par.npasses.expr = 'parent().par.Passes'
	field = shader('field', 1350, 0, FIELD, [pressure])
	start.par.resolutionw.expr, start.par.resolutionh.expr = "op('field').par.resolutionw", "op('field').par.resolutionh"
	last.par.top = 'field'
	make(outTOP, 'out1', 1500, 0, field)

	full = ("op('picture').width", "op('picture').height")
	last_picture = make(feedbackTOP, 'last_picture', 900, 300, picture)
	liquid = shader('liquid', 1350, 300, LIQUID, [last_picture, picture, field], [move, ('uRefresh', ('parent().par.Refresh',))], full)
	liquid.par.format = 'rgba16float'
	last_picture.par.top = 'liquid'
	make(outTOP, 'out2', 1500, 300, liquid)
	view = shader('field_color', 1500, -150, COLOR, [field])
	view.viewer = True

	watch = make(parameterexecuteDAT, 'watch', 0, -300)
	watch.par.op, watch.par.pars, watch.par.onpulse, watch.par.valuechange = '..', 'Reset', True, False
	watch.text = "def onPulse(par):\n\tparent().store('reset_frame', absTime.frame)\n"
	comp.par.opviewer = './out2'
	comp.viewer = True
	return comp


comp = build(op(HOME))
print(json.dumps({'built': comp.path, 'errors': comp.errors(recurse=True)[-500:], 'field': [comp.op('field').width, comp.op('field').height]}))
