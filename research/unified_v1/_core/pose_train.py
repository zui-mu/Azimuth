"""Frozen inference subset of pose_train.py."""

from .body import JOINT_INDEX

from .detect import JOINT_NAMES

EVAL_JOINTS = [JOINT_INDEX[name] for name in ('pelvis', *JOINT_NAMES)]
