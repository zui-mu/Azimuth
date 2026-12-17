"""Decode raw FullBodyNet output into full neutral SMPL-X pose and translation."""

from azimuth.reconstruction.pose_codec import unpack_pose


def decode(model, tokens, normal):
    raw = model(tokens)
    q, t = unpack_pose(raw * normal['scale'] + normal['mean'], normal['fixed'])
    return q, t, raw
