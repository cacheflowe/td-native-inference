"""Runtime support embedded in every generated model wrapper (the wrapper's `component` DAT).

Only what a wrapper needs while it runs. Building and exporting live in wrapper_builder.py.
"""

import td	# imported modules don't get TD's globals (absTime)


# Segmentation wrappers with Matte Encoding = Instances: the matte's G channel holds each pixel's
# detection (Info DAT id + 1). The tracks table's det_index links a track to this frame's detection.

def write_instance_colors(script_op, comp):
	"""A lookup row for the instances GLSL TOP: sample i = the color of the track whose
	detection is i - 1 (r, g, b, a = 1); sample 0 (background) and untracked detections are
	transparent. Empty while Matte Encoding is Grayscale."""
	script_op.clear()
	tracks = comp.op('tracks')
	colors = {}
	if comp.par.Matteencoding.eval() == 'instances' and tracks.numRows > 1:
		header = [cell.val for cell in tracks.row(0)]
		if {'det_index', 'r', 'g', 'b'} <= set(header):
			for row in range(1, tracks.numRows):
				index = int(float(tracks[row, 'det_index'].val or -1))
				if index >= 0:
					colors[index + 1] = [float(tracks[row, name].val) for name in ('r', 'g', 'b')]
	script_op.numSamples = max(colors, default=0) + 1
	for channel, name in enumerate(('r', 'g', 'b', 'a')):
		values = script_op.appendChan(name)
		for sample, rgb in colors.items():
			values[sample] = rgb[channel] if channel < 3 else 1.0


# Sound classification wrappers. `scores` is a Lag CHOP of every class score (channel names are
# the class labels made CHOP-safe: "Child speech, kid speaking" -> Child_speech_kid_speaking).

def write_top(script_op, comp):
	"""rank, class (channel name), label, score: the Top Results highest smoothed scores."""
	scores = comp.op('scores')
	script_op.clear()
	script_op.appendRow(['rank', 'class', 'label', 'score'])
	if not scores.numChans:
		return
	values = scores.numpyArray()[:, -1]
	count = max(1, comp.par.Topcount.eval())
	for rank, index in enumerate(values.argsort()[::-1][:count], 1):
		name = scores[int(index)].name
		script_op.appendRow([rank, name, name.replace('_', ' '), f'{values[index]:.4f}'])


def write_events(script_op, comp):
	"""Per watched class: <name> (smoothed score), <name>_active (above Active Threshold) and
	<name>_onset (1 on the cook it becomes active). Unknown names are skipped."""
	scores = comp.op('scores')
	threshold = comp.par.Threshold.eval()
	previous = script_op.storage.setdefault('active', {})
	script_op.clear()
	script_op.numSamples = 1
	for name in comp.par.Watch.eval().replace(',', ' ').split():
		channel = scores[name]
		if channel is None:
			continue
		value = float(channel[channel.owner.numSamples - 1])
		active = value > threshold
		script_op.appendChan(name)[0] = value
		script_op.appendChan(name + '_active')[0] = float(active)
		script_op.appendChan(name + '_onset')[0] = float(active and not previous.get(name, False))
		previous[name] = active


def write_top_lines(script_op, comp):
	"""The debug display: one line per top result, label, bar and score."""
	top = comp.op('top')
	script_op.clear()
	lines = []
	for row in range(1, top.numRows):
		score = float(top[row, 'score'].val or 0)
		label = top[row, 'label'].val
		label = label if len(label) <= 22 else label[:21] + '…'
		# ASCII bar: block characters aren't in Consolas, and a fallback font breaks the columns.
		lines.append(f"{label:<22} {'#' * int(round(score * 10)):<10} {score:.2f}")
	script_op.appendRow(['\n'.join(lines)])


# Text to speech wrappers. `info` is the native node's Info DAT: line, state (speaking /
# queued), voice, text.

def speak_input(comp):
	"""Called every frame: speak the newest row of the wired-in DAT when it changes. The row's
	'text' column if the DAT has a header with one (e.g. MediaPipeSpeechToText's latest DAT), else
	its last non-empty cell. What's there when the wrapper starts isn't spoken (reopening a
	project doesn't replay the last line); each new text is spoken once."""
	if not comp.par.Speakinput.eval():
		return
	source = comp.op('input')
	text = ''
	if source.numRows:
		header = [cell.val for cell in source.row(0)]
		if 'text' in header:
			text = source[source.numRows - 1, 'text'].val if source.numRows > 1 else ''
		else:
			cells = [cell.val for cell in source.row(source.numRows - 1) if cell.val.strip()]
			text = cells[-1] if cells else ''
	text = text.strip()
	if 'spoken_input' not in comp.storage:
		comp.storage['spoken_input'] = text	# already there at startup: not new
		return
	if not text or text == comp.storage['spoken_input']:
		return
	comp.storage['spoken_input'] = text
	comp.par.Text = text
	if not comp.par.Speakonchange.eval():	# else the new Text is spoken already
		comp.op('inference').par.Speak.pulse()


def write_speaking(script_op, comp):
	"""The line being spoken, for the caption."""
	info = comp.op('info')
	text = ''
	if info.numRows > 1 and [cell.val for cell in info.row(0)][:2] == ['line', 'state']:
		text = next((info[row, 'text'].val for row in range(1, info.numRows) if info[row, 'state'].val == 'speaking'), '')
	script_op.clear()
	script_op.appendRow([text])


# Speech to text wrappers. The transcript Info DAT has columns segment (running number), final (1/0),
# start_ms, end_ms, text: final sentences oldest first, then the interim guess if there is one.

def _transcript_rows(transcript):
	"""(segment, final, start_ms, end_ms, text) for rows with any letter or digit (Whisper writes
	'♪♪' for music and silence)."""
	rows = []
	if transcript.numRows > 1 and [cell.val for cell in transcript.row(0)][:1] == ['segment']:
		for row in range(1, transcript.numRows):
			text = transcript[row, 'text'].val.strip()
			if any(ch.isalnum() for ch in text):
				rows.append((int(transcript[row, 'segment'].val or 0), transcript[row, 'final'].val == '1',
					transcript[row, 'start_ms'].val, transcript[row, 'end_ms'].val, text))
	return rows


def write_latest(script_op, comp):
	"""One row: the newest final sentence and the current interim guess."""
	rows = _transcript_rows(comp.op('transcript'))
	final = next((row for row in reversed(rows) if row[1]), None)
	interim = next((row[4] for row in reversed(rows) if not row[1]), '')
	script_op.clear()
	script_op.appendRow(['segment', 'start_ms', 'end_ms', 'text', 'interim'])
	script_op.appendRow([final[0], final[2], final[3], final[4], interim] if final else ['', '', '', '', interim])


def write_captions(script_op, comp):
	"""Closed captions: the newest sentences plus the interim guess, trimmed to the last Max
	Characters at a word boundary. Text arriving after New Caption After seconds of quiet starts a
	fresh caption; the caption clears after Hold seconds without new text. Must cook every frame."""
	rows = [(number, final, text) for number, final, _, _, text in _transcript_rows(comp.op('transcript'))]
	state = script_op.storage
	now = td.absTime.seconds
	signature = tuple(rows)
	newest = max((number for number, final, _ in rows if final), default=0)
	hold = comp.par.Hold.eval()
	if now - state.get('cooked', -1e9) > hold:
		# Not shown for a while (or never): what arrived meanwhile is old news, not a caption.
		state.update(cutoff=newest, signature=signature, changed=now)
	state['cooked'] = now
	if newest < state.get('cutoff', 0):
		state['cutoff'] = 0	# transcript cleared or restarted
	if signature != state.get('signature'):
		gap = comp.par.Newcaption.eval()
		if gap > 0 and now - state.get('changed', now) > gap:
			state['cutoff'] = state.get('newest', 0)	# new speech after a quiet gap: fresh caption
		state['signature'] = signature
		state['changed'] = now
	elif now - state.get('changed', now) > hold:
		state['cutoff'] = newest	# caption timed out: only segments after this one from now on
	state['newest'] = newest
	cutoff = state.get('cutoff', 0)
	visible = ' '.join(text for number, final, text in rows if not final or number > cutoff)
	limit = max(1, comp.par.Maxchars.eval())
	if len(visible) > limit:
		cut = visible[-limit:]
		space = cut.find(' ')
		visible = cut[space + 1:] if 0 <= space < len(cut) - 1 else cut
	script_op.clear()
	script_op.appendRow([visible])


# The node's status card (wrapper_builder._build_status_card) and the Model page's Acceleration readout.
# Card states: 0 the icon, 1-3 the model download (model_download.py's Downloadview), 4 a TensorRT engine building.
STATE_BUILDING = 4


def _stat(comp, path, name):
	"""An info channel of the wrapper's (or its nested detector's) OnnxTOP, 0 if it isn't there."""
	stats = comp.op(path)
	channel = stats[name] if stats is not None else None
	return float(channel.eval()) if channel is not None else 0.0


def _building_seconds(comp):
	"""-1 when no TensorRT build runs, else how long it has been running (the slower of model and detector)."""
	seconds = -1.0
	for path in ('inference_stats', 'detector/inference_stats'):
		if _stat(comp, path, 'trt_building') > 0:
			seconds = max(seconds, _stat(comp, path, 'trt_build_s'))
	return seconds


def card_state(comp):
	download = comp.par.Downloadview.eval() if hasattr(comp.par, 'Downloadview') else 0
	if download:
		return int(download)
	return STATE_BUILDING if _building_seconds(comp) >= 0 else 0


def _clock(seconds):
	seconds = int(max(seconds, 0))
	return f'{seconds // 60}:{seconds % 60:02d}'


def card_text(comp):
	if card_state(comp) == STATE_BUILDING:
		return (f'{_clock(_building_seconds(comp))} so far. Running on CUDA meanwhile, at a lower frame rate. '
			'First run only: the engine is cached for next time.')
	return comp.par.Modelstatus.eval() if hasattr(comp.par, 'Modelstatus') else ''


def acceleration(comp):
	"""What the model runs on now: TensorRT (fully accelerated), CUDA (still building, or the build failed), or not loaded."""
	if _stat(comp, 'inference_stats', 'loaded') <= 0:
		return 'Loading...' if _stat(comp, 'inference_stats', 'loading') > 0 else 'Not loaded'
	building = _building_seconds(comp)
	if building >= 0:
		return f'CUDA, TensorRT engine building ({_clock(building)})'
	if _stat(comp, 'inference_stats', 'tensorrt') > 0:
		return 'TensorRT'
	return 'CUDA'	# set to CUDA (RVM), or the TensorRT build failed (the node's warning says so)
