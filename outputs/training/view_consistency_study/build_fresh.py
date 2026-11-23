"""Generate independent validation and test families for the cross-view experiment."""
import argparse
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name('foot_symmetry_study')))
import build_matched as builder

FRESH = {
    'view_val': (2, {'bench': ((.412, 1.06, .438), (.447, 1.20, .453)),
                    'bed': ((.426, 1.14, 1.65), (.446, 1.27, 1.77))}),
    'view_test': (4, {'bench': ((.420, 1.05, .432), (.448, 1.21, .466)),
                     'bed': ((.429, 1.19, 1.68), (.451, 1.26, 1.81))}),
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', nargs='+', choices=tuple(FRESH))
    builder.HERE = HERE
    builder.SPLITS = {**builder.SPLITS, **FRESH}
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.no_grad():
        for split in parser.parse_args().splits:
            builder.build(split)
