"""Render paired foot references with two camera groups for the diagnostic."""
from pathlib import Path
import argparse
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name('paired_foot_study')))
import render_pairs as images

PILOT_LEFT = ((-59, 13, 2.85, 30.2, 0.), (-19, 22, 2.90, 30.4, 0.), (35, 16, 2.93, 30., 0.))
PILOT_RIGHT = tuple((-yaw, el, distance, lens, roll) for yaw, el, distance, lens, roll in PILOT_LEFT)
RIGS = {
    'pilot': PILOT_LEFT + PILOT_RIGHT,
    'train': ((-70, 12, 2.81, 30.5, -.3), (-23, 19, 2.77, 29.8, .4), (38, 16, 2.89, 30.2, .1),
              (64, 15, 2.93, 30.7, -.2), (25, 21, 2.80, 29.6, .3), (-33, 13, 2.91, 30.2, -.2)),
    'val': ((-53, 18, 2.89, 30.3, .3), (-5, 14, 2.83, 29.9, -.2), (56, 22, 2.90, 30.6, 0.)),
    'test': ((-60, 16, 2.80, 30.1, -.3), (12, 19, 2.94, 30.5, .3), (51, 11, 2.87, 30., -.1)),
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', choices=tuple(RIGS), nargs='+')
    images.HERE = HERE
    images.RIGS = RIGS
    images.renderer.scene_tools.PALETTES['pilot'] = images.renderer.scene_tools.PALETTES['val']
    for split in parser.parse_args(sys.argv[sys.argv.index('--') + 1:]).splits:
        images.render(split)
