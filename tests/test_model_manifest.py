"""models/manifest.json: well formed, and every wrapper that lists a model gets files from its preset (what
python/wrapper_builder.py's _model_entry does when it embeds a wrapper's download list)."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((ROOT / 'models' / 'manifest.json').read_text(encoding='utf-8'))


def preset_files(model, wrapper):
	spec = json.loads((ROOT / 'wrappers' / f'{wrapper}.json').read_text(encoding='utf-8'))
	refs = [v.replace('\\', '/') for v in spec.get('preset', {}).values() if isinstance(v, str) and v.replace('\\', '/').startswith('models/')]
	return [f for f in model['files'] if any(('models/' + f['path']) == r or ('models/' + f['path']).startswith(r + '_') for r in refs)]


class ModelManifest(unittest.TestCase):
	def test_entries_are_complete(self):
		ids = set()
		for model in MANIFEST['models']:
			self.assertNotIn(model['id'], ids)
			ids.add(model['id'])
			self.assertTrue(model['wrappers'] and model['files'], model['id'])
			if 'accept' in model:
				self.assertTrue(model['accept']['switch'].startswith('Accept'))
				self.assertTrue(model['accept']['prompt'])
			for f in model['files']:
				self.assertRegex(f['sha256'], r'^[0-9a-f]{64}$', f['path'])
				self.assertGreater(f['size'], 0, f['path'])
				self.assertTrue(f['url'].startswith('https://'), f['path'])
				self.assertNotIn('\\', f['path'])

	def test_every_wrapper_finds_its_files(self):
		for model in MANIFEST['models']:
			for wrapper in model['wrappers']:
				spec = ROOT / 'wrappers' / f'{wrapper}.json'
				if not spec.exists() and any((ROOT / 'tox' / kind / f'{wrapper}.tox').exists() for kind in ('demos', 'components')):
					continue	# FaceFilterDemo and GNMBodyPuppet download their own models and have no spec
				self.assertTrue(spec.exists(), f'{model["id"]}: no wrapper {wrapper}')
				files = preset_files(model, wrapper)
				self.assertTrue(files, f'{wrapper}: its preset points at none of {model["id"]}\'s files')

	def test_wrappers_download_only_their_own_files(self):
		david = next(m for m in MANIFEST['models'] if m['id'] == 'david')
		sizes = {w: sum(f['size'] for f in preset_files(david, w)) for w in david['wrappers']}
		self.assertLess(sizes['DAViDNormals'], 500e6)	# not all 2.1 GB
		self.assertEqual(len(preset_files(david, 'DAViDNormals')), 1)

	def test_onnx_external_data_travels_with_its_model(self):
		da3 = next(m for m in MANIFEST['models'] if m['id'] == 'depth-anything-3')
		names = [f['path'] for f in preset_files(da3, 'DepthAnything3')]
		self.assertTrue(any(n.endswith('model.onnx_data') for n in names), names)

	def test_every_downloadable_model_file_is_gitignored_or_text(self):
		ignore = (ROOT / '.gitignore').read_text(encoding='utf-8')
		for model in MANIFEST['models']:
			for f in model['files']:
				ext = Path(f['path']).suffix
				self.assertTrue(ext in ('.txt',) or re.search(r'\*' + re.escape(ext) + r'\b', ignore), f'{f["path"]} is not gitignored')


if __name__ == '__main__':
	unittest.main()
