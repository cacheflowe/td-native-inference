"""Rebuild the model wrappers inside every hand-built network (the private demos, the labs) from their specs, safely.

Run inside TD in two calls, at least 60 frames apart (CLAUDE.md: destroying a running ONNX wrapper that feeds a live
network crashed TD):

	PHASE = 'quiesce'	# record each wrapper's cooking flag and output wires, cut the outputs, Active off, unload,
						# cooking off
	PHASE = 'refresh'	# rebuild each from its spec (wrapper_builder.refresh_wrappers keeps position, inputs and the
						# parameters changed on it), reconnect the outputs, restore the cooking flags

The generated networks (VisionDemo, AudioDemo, WrapperLab) are rebuilt by scripts/build_wrappers.py instead.
Result: build/refresh_hand_built.json (the state between the phases too). Save the project afterwards.
"""
import json
import sys
from pathlib import Path

PHASE = 'quiesce'
SKIP = ('VisionDemo', 'AudioDemo', 'WrapperLab', 'TdHttpApi', 'Components', 'Demos')
STATE = Path(project.folder) / 'build' / 'refresh_hand_built.json'

python_dir = (Path(project.folder) / 'python').as_posix()
if python_dir not in sys.path:
	sys.path.insert(0, python_dir)
import wrapper_builder


def containers():
	"""Each private demo, and each top-level lab network."""
	found = [c for c in op('/project1/Demos').findChildren(type=COMP, depth=1)] if op('/project1/Demos') else []
	found += [c for c in op('/project1').findChildren(type=COMP, depth=1) if c.name not in SKIP]
	return [c for c in found if c.OPType != 'annotateCOMP']


def quiesce():
	state = {}
	for container in containers():
		for wrapper in wrapper_builder.demo_wrappers(container):
			outputs = [[index, connection.owner.path, connection.index] for index, connector in enumerate(wrapper.outputConnectors)
				for connection in connector.connections]
			state[wrapper.path] = {'cooking': bool(wrapper.allowCooking), 'outputs': outputs}
			for connector in wrapper.outputConnectors:
				connector.disconnect()
			if wrapper.par.Active.mode == ParMode.CONSTANT:
				wrapper.par.Active = False
			for name in ('inference', 'detector'):
				node = wrapper.op(name)
				if node is not None and hasattr(node.par, 'Unload'):
					node.par.Unload.pulse()
				if node is not None and node.isCOMP and node.op('inference') is not None and hasattr(node.op('inference').par, 'Unload'):
					node.op('inference').par.Unload.pulse()
			wrapper.allowCooking = False
	STATE.write_text(json.dumps({'phase': 'quiesced', 'wrappers': state}, indent=1))
	return {'quiesced': len(state)}


def refresh():
	saved = json.loads(STATE.read_text())
	assert saved.get('phase') == 'quiesced', 'run PHASE = quiesce first'
	wrappers = saved['wrappers']
	done, problems = [], []
	for container in containers():
		try:
			done += wrapper_builder.refresh_wrappers(container)
		except Exception as error:
			problems.append(f'{container.path}: {error}')
	for path, info in wrappers.items():
		fresh = op(path)
		if fresh is None:
			problems.append(f'{path}: gone after the refresh')
			continue
		for index, owner, input_index in info['outputs']:
			target = op(owner)
			if target is None:
				problems.append(f'{path}: output target {owner} missing')
				continue
			fresh.outputConnectors[index].connect(target.inputConnectors[input_index])
		fresh.allowCooking = info['cooking']
	STATE.write_text(json.dumps({'phase': 'refreshed', 'refreshed': done, 'problems': problems}, indent=1))
	return {'refreshed': len(done), 'problems': problems[:5]}


try:
	result = quiesce() if PHASE == 'quiesce' else refresh()
except Exception as error:
	result = {'error': str(error)}
print(json.dumps(result))
