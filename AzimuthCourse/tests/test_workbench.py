import sys
import unittest
from pathlib import Path
import tempfile
import base64

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from workbench.data import paths, inspect_case, import_input
from workbench.server import Studio


class Desktop(unittest.TestCase):
    def test_examples(self):
        for name in ('fresh_rest','fresh_lap','test_high','improve','failure'):
            x=inspect_case(*paths(name,ROOT,ROOT))
            self.assertEqual(len(x['cameras']),3)
            self.assertTrue(x['faces'])

    def test_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            v,c=paths('fresh_rest',ROOT,root)
            files={p.name:base64.b64encode(p.read_bytes()).decode()
                   for p in [*v.rglob('*.png'),*v.glob('*.json'),c,c.with_suffix('.obj')]}
            user=import_input(files,root)
            self.assertEqual(inspect_case(v,c)['identity'],inspect_case(*paths(user,ROOT,root))['identity'])
            files['../out']=files.pop('registration.json')
            with self.assertRaises(ValueError):
                import_input(files,root)

    def test_no_foreign_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            studio=Studio(ROOT,Path(temp),None)
            with self.assertRaises(ValueError):
                studio.start(None,'export','foreign')
            with self.assertRaises(ValueError):
                studio.start(None,'shell')
