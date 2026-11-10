"""Release portability and integrity checks use temporary files only."""
import importlib.util
from pathlib import Path
import hashlib
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('release_reproduce', Path(__file__).resolve().parents[1] / 'scripts/reproduce.py')
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


class ReleaseTests(unittest.TestCase):
    def test_checksum_detects_modified_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data.csv').write_text('value\n1\n')
            digest = hashlib.sha256((root / 'data.csv').read_bytes()).hexdigest()
            (root / 'SHA256SUMS').write_text(digest + '  data.csv\n')
            release.verify(root)
            (root / 'data.csv').write_text('value\n2\n')
            with self.assertRaisesRegex(ValueError, 'Release file changed'):
                release.verify(root)

    def test_network_guard_blocks_connections(self):
        import subprocess, sys
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'connect.py'
            path.write_text("import socket\nsocket.create_connection(('example.invalid', 443))\n")
            result = subprocess.run([sys.executable, '-c', release.OFFLINE, directory, 'script', str(path)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Network access is disabled', result.stderr)
