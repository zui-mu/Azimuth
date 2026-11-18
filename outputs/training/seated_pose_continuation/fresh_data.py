"""Generate independent references for final seated-pose acceptance."""
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name('full_body_pose_study')))
import build_data

if __name__ == '__main__':
    torch.set_num_threads(4)
    build_data.STUDY = HERE
    build_data.COUNTS = {'acceptance': 4}
    build_data.SEEDS = {'acceptance': 261117981}
    build_data.main()
