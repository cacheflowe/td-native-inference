"""Build the GNMBodyPuppet COMP in /project1/WrapperLab and export tox/components/GNMBodyPuppet.tox. Run inside TD:

	curl -X POST --data-binary @scripts/build_gnm_body_tox.py http://127.0.0.1:3031/run

Needs models/gnm_body/ (docs/PUPPETS.md, GNM Body). The project is not saved."""

import importlib
import sys
from pathlib import Path

LAB = globals().get('LAB') or '/project1/WrapperLab'
EXPORT = globals().get('EXPORT', True)

python_dir = (Path(project.folder) / 'python').as_posix()
if python_dir not in sys.path:
	sys.path.insert(0, python_dir)
import wrapper_builder
import puppet_builder
import gnm_body
import gnm_body_wear
import gnm_body_wear_builder
import gnm_body_builder
for module in (wrapper_builder, puppet_builder, gnm_body, gnm_body_wear, gnm_body_wear_builder, gnm_body_builder):
	importlib.reload(module)

comp = gnm_body_builder.build(op(LAB))
report = {'built': comp.path, 'status': comp.par.Status.eval()}
if EXPORT:
	destination = Path(project.folder) / 'tox' / 'components' / 'GNMBodyPuppet.tox'
	gnm_body_builder.export(comp, destination)
	report['export_problems'] = wrapper_builder.check_export(destination)
print(report)
