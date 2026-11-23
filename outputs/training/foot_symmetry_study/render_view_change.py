"""Rephotograph held-out poses after reflecting the cameras' horizontal azimuth."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render_matched import RIGS, images

images.HERE = HERE / 'view_change'
images.RIGS = {'test': tuple((-azimuth, elevation, distance, lens, roll)
                             for azimuth, elevation, distance, lens, roll in RIGS['test'])}
images.render('test')
