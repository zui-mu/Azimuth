"""Render two calibrated camera triplets under each of two appearances."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name('foot_symmetry_study')))
from render_matched import images

FIRST = {
    'view_val': ((-65, 16, 2.91, 30.35, -.2), (-11, 20, 2.80, 29.95, .3), (41, 13, 2.88, 30.6, -.1)),
    'view_test': ((-63, 12, 2.90, 30.55, -.15), (-16, 23, 2.82, 29.85, .1), (47, 15, 2.86, 30.45, .3)),
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=tuple(FIRST))
    split = parser.parse_args(sys.argv[sys.argv.index('--') + 1:]).split
    rig = FIRST[split]
    images.HERE = HERE
    images.RIGS = {split: (*rig, *((-yaw, el, radius, lens, roll) for yaw, el, radius, lens, roll in rig))}
    palettes = images.renderer.scene_tools.PALETTES
    palettes[split] = palettes['val' if split == 'view_val' else 'test']
    images.render(split)
