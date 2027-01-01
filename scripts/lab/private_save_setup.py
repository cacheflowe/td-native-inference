"""One-off, in the dev project: all non-public work saves to private/ (untracked) with the project.

- /project1/Demos/<Name> -> private/demos/<Name>.tox (was demos/<Name>.tox)
- the labs (LABS) -> private/labs/<Name>.tox
Each keeps only its path in the .toe (external tox, Save Backup of External off). /project1/save_private (an Execute DAT,
on project pre-save) saves them all; it replaces Demos/save_demos. Run it through the bridge, then save the project.
"""
import json
import os

LABS = ('AudioLab', 'PuppetLab', 'Components', 'WrapperLab', 'TrackingLab', 'TrackerDATLab')

SAVE_PRIVATE = '''# Non-public work is saved to private/ (untracked) whenever this project is saved: each hand-built demo in
# /project1/Demos to private/demos/<Name>.tox, each lab in LABS to private/labs/<Name>.tox. The .toe keeps only the
# path (external tox, Save Backup of External off). A new demo becomes private on the next save; add a new lab to LABS.
# The public demos are exported separately (scripts/export_hand_built.py -> tox/demos/).
import os

LABS = %r


def _save(comp, relative):
	if comp.par.externaltox.eval() != relative:
		comp.par.externaltox = relative
	comp.par.enableexternaltox = True
	comp.par.savebackup = False
	path = os.path.join(project.folder, relative)
	os.makedirs(os.path.dirname(path), exist_ok=True)
	comp.save(path)
	return relative


def save_all():
	saved = []
	demos = op('/project1/Demos')
	if demos is not None:
		for demo in demos.findChildren(type=COMP, depth=1):
			if demo.OPType == 'annotateCOMP':	# the labels (scripts/lab/label_demos.py)
				continue
			saved.append(_save(demo, f'private/demos/{demo.name}.tox'))
	for name in LABS:
		lab = op('/project1/' + name)
		if lab is not None:
			saved.append(_save(lab, f'private/labs/{name}.tox'))
	return saved


def onProjectPreSave():
	save_all()
''' % (LABS,)

result = {}
try:
	root = op('/project1')
	old = root.op('Demos/save_demos')
	if old is not None:
		old.destroy()
	dat = root.op('save_private') or root.create(executeDAT, 'save_private')
	dat.text = SAVE_PRIVATE
	dat.par.projectpresave = True
	dat.par.start = dat.par.create = dat.par.framestart = dat.par.frameend = False
	dat.nodeX, dat.nodeY = root.op('Demos').nodeX, root.op('Demos').nodeY - 160
	result['saved'] = dat.module.save_all()
	result['sizes_kb'] = {p: round(os.path.getsize(os.path.join(project.folder, p)) / 1024) for p in result['saved']}
except Exception as error:
	result['error'] = str(error)
print(json.dumps(result))
