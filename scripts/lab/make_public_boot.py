# POST to the dev project's bridge: writes build/PublicBuild.tox, the bootstrap that scripts/lab/build_public_toe.ps1
# launches (its code: scripts/lab/public_toe_boot.py).
import json
from pathlib import Path

repo = Path(project.folder)
root = op('/project1')
if root.op('PublicBuild'):
	root.op('PublicBuild').destroy()
comp = root.create(baseCOMP, 'PublicBuild')
comp.nodeX, comp.nodeY = 4000, 4000
boot = comp.create(executeDAT, 'boot')
boot.text = (repo / 'scripts' / 'lab' / 'public_toe_boot.py').read_text(encoding='utf-8')
boot.par.start = True
boot.par.create = True
destination = repo / 'build' / 'PublicBuild.tox'
comp.save(destination.as_posix())
comp.destroy()
print(json.dumps({'boot': destination.relative_to(repo).as_posix()}))
