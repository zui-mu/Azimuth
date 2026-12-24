import unittest
from unittest.mock import patch
import main
from azimuth.candidates import resolve_candidate


class Profiles(unittest.TestCase):
    def test_unknown(self):
        with self.assertRaises(ValueError):
            resolve_candidate('latest')

    def test_no_overrides(self):
        for extra in (['--solver-policy','legacy'],['--regression-checkpoint','x'],
                      ['--demo-all'],['--model-bundle','x']):
            with self.assertRaises(SystemExit):
                main.main(['--candidate','P3',*extra])

    def test_registry_digest(self):
        with patch('azimuth.candidates.hashlib.sha256') as digest:
            digest.return_value.hexdigest.return_value='wrong'
            with self.assertRaises(ValueError):
                resolve_candidate('D300')
