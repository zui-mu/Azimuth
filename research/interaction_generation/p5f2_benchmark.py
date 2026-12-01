"""P5F-2 locked controls and one-read batch benchmark."""

import argparse
from pathlib import Path

from .p4_stage2_pilot import AUDIT
from .p5f2_controls import controls


PREFIX = 'p5f2-ablation-and-384-'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--phase', choices=('controls','batch','report'), required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.parent != AUDIT.resolve() or not output.name.startswith(PREFIX) or args.workers<1:
        parser.error('Use a P5F-2 audit directory and a positive worker count.')
    if args.phase=='controls':
        output.mkdir()
        controls(output,args.workers)
    else:
        from .p5f2_batch import batch, report_only

        (batch if args.phase=='batch' else report_only)(output)


if __name__=='__main__':
    main()
