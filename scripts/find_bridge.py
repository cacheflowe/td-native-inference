"""Find the td-http-api bridge of a running TouchDesigner project: prints its port.

	python scripts/find_bridge.py [label]

The bridges listen on 3031-3040 (the first free one when TD starts), so the port of a project changes between
sessions. `label` is matched against /server-info's `label` (default: td-native-inference-dev, the working file);
exit code 1 and the labels found when there is no match. Usage from bash:

	PORT=$(python scripts/find_bridge.py) && curl -s localhost:$PORT/server-info
"""
import json
import sys
import urllib.request

PORTS = range(3031, 3041)


def bridges(timeout=0.4):
	found = {}
	for port in PORTS:
		try:
			with urllib.request.urlopen(f'http://localhost:{port}/server-info', timeout=timeout) as response:
				found[port] = json.loads(response.read().decode('utf-8')).get('label', '')
		except (OSError, ValueError):
			continue
	return found


def main():
	label = sys.argv[1] if len(sys.argv) > 1 else 'td-native-inference-dev'
	found = bridges()
	for port, name in found.items():
		if name == label:
			print(port)
			return 0
	print(f'no bridge labelled {label!r}; found {found or "none"}', file=sys.stderr)
	return 1


if __name__ == '__main__':
	sys.exit(main())
