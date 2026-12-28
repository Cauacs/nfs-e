import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('kaggle_publish', ROOT / 'scripts/kaggle_publish.py')
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)


class KagglePublishTests(unittest.TestCase):
    def test_allowlisted_archive_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(publish, 'STAGING', Path(directory) / 'stage'):
                stage = publish.stage()
            metadata = json.loads((stage / 'dataset-metadata.json').read_text())
            self.assertEqual(metadata['id'], 'causene/nfse-code')
            with zipfile.ZipFile(stage / 'nfse-code.zip') as archive:
                names = archive.namelist()
                self.assertIn('src/nfse/__init__.py', names)
                expected_scripts = {
                    'scripts/train_functiongemma.py',
                    'scripts/merge_and_export.py',
                    'scripts/compare_mitigation_levers.py',
                    'scripts/benchmark_serving.py',
                }
                for script_rel in expected_scripts:
                    self.assertIn(script_rel, names)
                    self.assertTrue((stage / Path(script_rel).name).is_file())
                self.assertTrue(all(n.startswith('src/nfse/') or n in (
                    {'README.md', 'pyproject.toml', 'requirements.txt'} | expected_scripts
                ) for n in names))
                manifest = json.loads((stage / 'source-manifest.json').read_text())
                self.assertEqual(set(names), set(manifest['sha256']))

    def test_bootstrap_local_and_both_kaggle_layouts(self):
        notebook = json.loads((ROOT / 'nfs-e-gemmafunction-finetunning.ipynb').read_text())
        source = next(''.join(cell['source']) for cell in notebook['cells']
                      if '# Prefer local source' in ''.join(cell['source']))
        bootstrap = '\n'.join(line for line in source.splitlines() if not line.startswith('%'))
        bootstrap = bootstrap.split('from nfse.resources import')[0]
        bootstrap = 'from pathlib import Path\n' + bootstrap
        bootstrap += '\nimport nfse.parsing\nprint(nfse.parsing.__file__)\n'
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for layout in ('local', 'legacy', 'new', 'archive'):
                with self.subTest(layout=layout):
                    work = base / layout
                    work.mkdir()
                    mount = work / 'input'
                    target = work if layout == 'local' else mount / (
                        'datasets/causene/nfse-code' if layout == 'new' else 'nfse-code')
                    if layout == 'archive':
                        target.mkdir(parents=True)
                        with zipfile.ZipFile(target / 'nfse-code.zip', 'w') as archive:
                            for name in ('__init__.py', 'parsing.py'):
                                archive.write(ROOT / 'src/nfse' / name, 'src/nfse/' + name)
                    else:
                        package = target / 'src/nfse'
                        package.mkdir(parents=True)
                        for name in ('__init__.py', 'parsing.py'):
                            (package / name).write_bytes((ROOT / 'src/nfse' / name).read_bytes())
                    code = bootstrap.replace('/kaggle/input', str(mount))
                    result = subprocess.run([sys.executable, '-I', '-S', '-c', code],
                                            cwd=work, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(str(target), result.stdout)


if __name__ == '__main__':
    unittest.main()
