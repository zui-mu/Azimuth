import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from workbench.server import Studio, ROOT


class Jobs(unittest.TestCase):
    def test_isolated_history(self):
        with tempfile.TemporaryDirectory() as t:
            index=Path(t)/('1'*32+'.json')
            index.write_text('{')
            studio=Studio(ROOT,Path(t),None)
            self.assertIn(index.stem,studio.invalid)
            self.assertFalse(studio.history)
            self.assertEqual(index.read_text(),'{')

    def test_check_cancel(self):
        with tempfile.TemporaryDirectory() as t:
            studio=Studio(ROOT,Path(t),None)
            studio.profiles['A']='OK'
            pause=threading.Event()
            with patch.object(studio,'execute',side_effect=lambda *a:pause.wait(3)):
                studio.start(None,'check')
                with self.assertRaises(ValueError):studio.start(None,'check')
                studio.stop()
                pause.set()
                studio.thread.join()
                self.assertFalse(studio.profiles)
                self.assertEqual(studio.job['state'],'cancelled')
                self.assertFalse(studio.history)

    def test_failed_check(self):
        with tempfile.TemporaryDirectory() as t:
            studio=Studio(ROOT,Path(t),None)
            with patch.object(studio,'execute',side_effect=ValueError('unavailable')):
                studio.start(None,'check')
                studio.thread.join()
                self.assertEqual(studio.job['state'],'failed')
                self.assertNotIn('OK',studio.profiles.values())
