# Adds a rotated-quad layer to tox/shared/DebugBB.tox (run once through the bridge's /run).
# When the incoming tracks table has tl_u..bl_v corner columns (PaddleOCR's debug_table), each row is
# drawn as a closed polygon through those four points, in the row's r/g/b, instead of the instanced
# axis-aligned rectangle. Without the columns nothing changes. The labels stay as they are.
import json

PATH = project.folder + '/tox/shared/DebugBB.tox'
RESULT = project.folder + '/build/debugbb_quads.json'

CALLBACKS = '''def onCook(scriptOp):
	scriptOp.clear()
	scriptOp.pointAttribs.create('Cd')
	src = parent(2).op('in2')
	if src is None or src.numRows < 2:
		return
	cols = {c.val: i for i, c in enumerate(src.row(0))}
	if 'tl_u' not in cols:
		return
	names = ('tl_u', 'tl_v', 'tr_u', 'tr_v', 'br_u', 'br_v', 'bl_u', 'bl_v')
	for r in range(1, src.numRows):
		try:
			pts = [float(src[r, cols[n]].val) for n in names]
			color = [float(src[r, cols[c]].val) for c in ('r', 'g', 'b')]
		except (KeyError, ValueError):
			continue
		poly = scriptOp.appendPoly(4, closed=True, addPoints=True)
		for k in range(4):
			point = poly[k].point
			point.P = (pts[2 * k], pts[2 * k + 1], 0)
			point.Cd = (color[0], color[1], color[2], 1)
'''

HAS_QUADS = "(op('in2').numRows > 0 and 'tl_u' in [c.val for c in op('in2').row(0)])"

try:
	for name in ('tmp_bb',):
		if op('/project1/' + name):
			op('/project1/' + name).destroy()
	bb = op('/project1').loadTox(PATH)
	bb.name = 'tmp_bb'
	for old in ('geo_quads',):
		if bb.op(old):
			bb.op(old).destroy()
	geo = bb.create(geometryCOMP, 'geo_quads')
	for child in list(geo.children):
		child.destroy()
	quads = geo.create(scriptSOP, 'quads')
	geo.op('quads_callbacks').text = CALLBACKS
	quads.display = True
	quads.render = True
	geo.par.material = 'wireframe1'
	geo.nodeX, geo.nodeY = bb.op('geo1').nodeX, bb.op('geo1').nodeY - 150
	render = bb.op('render_debug')
	render.par.geometry = 'geo1 geotext1 geo_quads'
	bb.op('geo1').par.render.expr = 'not ' + HAS_QUADS
	geo.par.render.expr = HAS_QUADS
	bb.save(PATH)
	result = {'saved': PATH, 'geo_quads': [c.name for c in geo.children], 'errors': (bb.errors() + geo.errors())[:200]}
	bb.destroy()
except Exception as e:
	result = {'error': str(e)}
open(RESULT, 'w').write(json.dumps(result))
print(json.dumps(result)[:300])
