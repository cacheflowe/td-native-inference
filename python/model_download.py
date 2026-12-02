"""A wrapper's own model download. Embedded in every wrapper tox whose model isn't in the release zip
(python/wrapper_builder.py adds it with the `model_manifest` DAT: this wrapper's pinned files).

On load the wrapper checks that its model files exist (where the plugin looks: the project's models/, then the
folder holding the plugin DLLs). If not it holds the model off (`Modelready` 0), starts modelfetch.exe (cpp/ModelFetch,
its own process: never a thread inside TD) and polls its status file every few frames. The node's viewer becomes a
status card and the node is tinted while the model isn't ready, so it is obvious why there is no output yet.
When the files are there `Modelready` goes to 1 and the plugin loads (Reload).

No heavy work here: file existence checks, one subprocess, one small JSON read per poll.
"""
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000
POLL_FRAMES = 12
# Download page values for the Downloadview parameter (what the node's viewer shows).
VIEW_ICON, VIEW_DOWNLOADING, VIEW_ACTION, VIEW_ERROR = 0, 1, 2, 3
TINTS = {VIEW_DOWNLOADING: (0.15, 0.45, 0.95), VIEW_ACTION: (0.95, 0.6, 0.1), VIEW_ERROR: (0.85, 0.2, 0.2)}

_procs = {}	# comp path -> Popen (kept while this module lives; the status file is the source of truth)


# ---------------------------------------------------------------- where things are

def _entry():
	return json.loads(parent().op('model_manifest').text)['models'][0]


def _documents():
	"""The user's Documents folder (it can be redirected, e.g. to OneDrive)."""
	try:
		import ctypes
		import uuid

		class GUID(ctypes.Structure):
			_fields_ = [('d1', ctypes.c_ulong), ('d2', ctypes.c_ushort), ('d3', ctypes.c_ushort), ('d4', ctypes.c_ubyte * 8)]

		known = uuid.UUID('FDD39AD0-238F-46AF-ADB4-6C85480369C7')	# FOLDERID_Documents
		guid = GUID(known.time_low, known.time_mid, known.time_hi_version, (ctypes.c_ubyte * 8)(*known.bytes[8:]))
		path = ctypes.c_wchar_p()
		if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(path)) == 0:
			folder = path.value
			ctypes.windll.ole32.CoTaskMemFree(path)
			return Path(folder)
	except Exception:
		pass
	return Path(os.path.expanduser('~')) / 'Documents'


def find_exe():
	"""modelfetch.exe: the project's plugins/ (a source checkout), then Documents/Derivative/Plugins/<folder>/."""
	project_folder = Path(project.folder)
	candidates = [project_folder / 'plugins', project_folder / 'Plugins']
	plugins = _documents() / 'Derivative' / 'Plugins'
	if plugins.is_dir():
		candidates += [plugins] + sorted(p for p in plugins.iterdir() if p.is_dir())
	for folder in candidates:
		exe = folder / 'modelfetch.exe'
		if exe.exists():
			return exe
	return None


def model_roots(exe=None):
	"""Folders the plugin looks for `models/...` in, in its order."""
	roots = [Path(project.folder) / 'models']
	exe = exe or find_exe()
	if exe is not None:
		roots.append(exe.parent / 'models')
	return roots


def destination(exe):
	"""Where downloads go: the checkout's models/ when running from its plugins/, else next to the DLLs."""
	project_folder = Path(project.folder)
	if exe.parent.resolve() == (project_folder / 'plugins').resolve():
		return project_folder / 'models'
	return exe.parent / 'models'


def license_gate(entry):
	"""The accept entry when it carries license terms (the tox asks for Accept License). Without terms it is only
	fetch_models.ps1's "are you sure?" before a large download, and the tox downloads by itself."""
	accept = entry.get('accept')
	return accept if accept and accept.get('terms') else None


def needed_files():
	"""The files the plugin's model parameters point at now (Speech to Text embeds Moonshine and Whisper and needs the
	one Transcriber Model names). All of them if the plugin can't be read; none if it points somewhere else."""
	files = _entry()['files']
	plugin = parent().op('inference')
	if plugin is None:
		return files
	values = set()
	for parameter in plugin.pars():
		try:
			value = parameter.eval()
		except Exception:
			continue
		if isinstance(value, str) and value.replace('\\', '/').startswith('models/'):
			values.add(value.replace('\\', '/'))
	return [f for f in files if any(('models/' + f['path']) == v or ('models/' + f['path']).startswith(v + '_') for v in values)]


def missing_files():
	roots = model_roots()
	return [f for f in needed_files() if not any((root / f['path']).exists() for root in roots)]


def status_path():
	folder = Path(tempfile.gettempdir()) / 'td-native-inference'
	folder.mkdir(parents=True, exist_ok=True)
	return folder / (_entry()['id'] + '.json')


def read_status():
	try:
		return json.loads(status_path().read_text(encoding='utf-8'))
	except (OSError, ValueError):
		return None


# ---------------------------------------------------------------- showing it

def _mb(n):
	return f'{n / 1048576:.0f} MB' if n < 1073741824 else f'{n / 1073741824:.1f} GB'


def _show(view, text, progress=0.0, ready=None):
	"""Set the Download page, the node's viewer and its tint. ready: the plugin may load."""
	comp = parent()
	comp.par.Modelstatus = text
	comp.par.Downloadprogress = progress
	comp.par.Downloadview = view
	if ready is not None:
		changed = bool(comp.par.Modelready.eval()) != ready
		comp.par.Modelready = ready
		if ready and changed:
			inference = comp.op('inference')
			if inference is not None and hasattr(inference.par, 'Reload'):
				inference.par.Reload.pulse()
	tint = TINTS.get(view)
	if tint:
		if comp.fetch('model_tint_saved', None) is None:
			comp.store('model_tint_saved', tuple(comp.color))
		comp.color = tint
	else:
		saved = comp.fetch('model_tint_saved', None)
		if saved is not None:
			comp.color = saved
			comp.unstore('model_tint_saved')


def _license_text(entry):
	return entry.get('accept', {}).get('terms') or entry.get('license', '')


def check(start=True):
	"""Called when the wrapper loads and when a Download parameter changes: decide what happens next."""
	comp = parent()
	try:
		entry = _entry()
		missing = missing_files()
		if not missing:
			_show(VIEW_ICON, 'Model ready', 1.0, ready=True)
			return 'ready'
		size = sum(f['size'] for f in missing)
		name = entry.get('name', entry['id'])
		exe = find_exe()
		if exe is None:
			_show(VIEW_ERROR, f'{name}: model missing ({_mb(size)}) and modelfetch.exe was not found next to the plugins. '
				'Install the release, or build cpp/ModelFetch.', 0.0, ready=False)
			return 'no_tool'
		running = _running()
		if running:
			poll()
			return 'downloading'
		accept = license_gate(entry)
		if accept and not comp.par.Acceptlicense.eval():
			_show(VIEW_ACTION, f'{name}: {_mb(size)} to download. Tick Accept License ({entry.get("license", "")}) on the Download page.',
				0.0, ready=False)
			return 'needs_accept'
		if not start:
			_show(VIEW_ACTION, f'{name}: {_mb(size)} to download. Pulse Download Model.', 0.0, ready=False)
			return 'idle'
		if not accept and not entry.get('auto', True) and not comp.fetch('model_download_requested', False):
			_show(VIEW_ACTION, f'{name}: {_mb(size)} to download. Pulse Download Model on the Download page.', 0.0, ready=False)
			return 'needs_click'
		if not accept and entry.get('auto', True) and not comp.par.Autodownload.eval():
			_show(VIEW_ACTION, f'{name}: {_mb(size)} to download. Pulse Download Model on the Download page.', 0.0, ready=False)
			return 'auto_off'
		begin(bool(entry.get('accept')), missing)	# the tox's own gate is passed (or there is none): accept for modelfetch
		return 'started'
	except Exception as error:
		_show(VIEW_ERROR, f'Model check failed: {error}', 0.0, ready=False)
		return 'error'


def _running():
	process = _procs.get(parent().path)
	if process is not None and process.poll() is None:
		return True
	status = read_status()
	if status and status.get('state') in ('downloading', 'verifying') and status.get('pid'):
		# Started by another wrapper with the same model (modelfetch allows one at a time), or before a reload.
		return _alive(status['pid'])
	return False


def _alive(pid):
	try:
		import ctypes
		handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))	# PROCESS_QUERY_LIMITED_INFORMATION
		if not handle:
			return False
		code = ctypes.c_ulong()
		ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
		ctypes.windll.kernel32.CloseHandle(handle)
		return code.value == 259	# STILL_ACTIVE
	except Exception:
		return False


def begin(accept, files=None):
	"""Start modelfetch.exe for this wrapper's missing files (or all its files) and begin polling."""
	comp = parent()
	exe = find_exe()
	manifest = Path(tempfile.gettempdir()) / 'td-native-inference' / (_entry()['id'] + '.manifest.json')
	manifest.parent.mkdir(parents=True, exist_ok=True)
	entry = dict(_entry(), files=files or _entry()['files'])
	manifest.write_text(json.dumps({'models': [entry]}, indent=1), encoding='utf-8')
	status_path().unlink(missing_ok=True)
	args = [str(exe), '--models', str(destination(exe)), '--model', _entry()['id'], '--manifest', str(manifest),
		'--status', str(status_path())]
	if accept:
		args.append('--accept')
	_procs[comp.path] = subprocess.Popen(args, creationflags=CREATE_NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
	_show(VIEW_DOWNLOADING, 'Starting download...', 0.0, ready=False)
	_schedule()


def cancel():
	"""Stop the download; the partial file stays, so the next start resumes it."""
	comp = parent()
	process = _procs.pop(comp.path, None)
	if process is not None and process.poll() is None:
		process.terminate()
	status = read_status()
	if status and status.get('pid') and _alive(status['pid']):
		try:
			os.kill(int(status['pid']), 15)
		except OSError:
			pass
	comp.unstore('model_download_requested')
	_show(VIEW_ACTION, 'Download cancelled. Pulse Download Model to resume.', 0.0, ready=False)


def _schedule():
	# The DAT itself is the argument, not its path: a tox dropped in and then renamed keeps polling.
	run('args[0].module.poll()', parent().op('model_download'), delayFrames=POLL_FRAMES)


def poll():
	"""Read modelfetch's status and update the wrapper; keeps itself scheduled while it works."""
	comp = parent()
	try:
		status = read_status()
		process = _procs.get(comp.path)
		if status is None:
			if process is not None and process.poll() is not None:
				_show(VIEW_ERROR, f'Downloader exited with code {process.returncode} before reporting.', 0.0, ready=False)
				return
			_schedule()
			return
		state = status.get('state')
		total = max(1, status.get('total', 0))
		fraction = min(1.0, status.get('bytes', 0) / total)
		name = _entry().get('name', _entry()['id'])
		if state == 'ready':
			check(start=False)
		elif state == 'error':
			_show(VIEW_ERROR, f'{name}: {status.get("error", "download failed")}. Pulse Download Model to retry.', fraction, ready=False)
		elif state == 'needs_accept':
			_show(VIEW_ACTION, f'{name}: tick Accept License on the Download page.', 0.0, ready=False)
		else:
			verb = 'Checking' if state == 'verifying' else 'Downloading'
			files = f' (file {status.get("file_index", 1)}/{status.get("files", 1)})' if status.get('files', 1) > 1 else ''
			_show(VIEW_DOWNLOADING, f'{verb} {name}  {fraction * 100:.0f}%   {_mb(status.get("bytes", 0))} / {_mb(total)}{files}',
				fraction, ready=False)
			if process is not None and process.poll() is not None and state not in ('ready', 'error'):
				_show(VIEW_ERROR, f'Downloader exited with code {process.returncode}. Pulse Download Model to retry.', fraction, ready=False)
				return
			_schedule()
	except Exception as error:
		_show(VIEW_ERROR, f'Download status failed: {error}', 0.0, ready=False)


# ---------------------------------------------------------------- parameter callbacks

def on_pulse(par):
	comp = parent()
	if par.name == 'Downloadmodel':
		comp.store('model_download_requested', True)
		check()
	elif par.name == 'Canceldownload':
		cancel()


def on_value(par):
	# Acceptlicense, Autodownload, or a model file parameter (Transcriber Model): what's needed may have changed.
	check()
