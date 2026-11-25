"""Frozen inference subset of mirror_frame.py."""

import torch

def sagittal_basis(pelvis_world_rotation, hip_right_minus_left=None):
    """Return right, forward and up columns based on the frozen world pelvis frame.

    The input rotation maps native SMPL-X coordinates into the registered
    furniture coordinates. Native negative X points toward the sitter's right.
    Hips then furniture positive X are fallbacks for a nearly vertical axis.
    """
    if pelvis_world_rotation.ndim < 2 or pelvis_world_rotation.shape[-2:] != (3, 3):
        raise ValueError('Expected native-to-world pelvis frames [...,3,3]')
    right = -pelvis_world_rotation[..., 0]
    projector = right.new_tensor([1.0, 1.0, 0.0])
    horizontal = right * projector
    default = right.new_tensor([1.0, 0.0, 0.0]).expand_as(horizontal)
    usable = horizontal.norm(dim=-1, keepdim=True) >= 0.0001
    if hip_right_minus_left is None:
        fallback = default
    else:
        if hip_right_minus_left.shape != right.shape:
            raise ValueError('Expected matching world hip difference [...,3]')
        hips = hip_right_minus_left * projector
        fallback = torch.where(hips.norm(dim=-1, keepdim=True) >= 0.0001, hips, default)
    right = torch.where(usable, horizontal, fallback)
    right = right / right.norm(dim=-1, keepdim=True)
    up = right.new_tensor([0.0, 0.0, 1.0]).expand_as(right)
    return torch.stack((right, torch.linalg.cross(up, right, dim=-1), up), dim=-1)

class SagittalFrame:
    """Map between registered world space and the same right-hand convention.

    Batch axes come from `basis` with shape [...,3,3]. Inputs with both sides
    use anatomical left/right on the first following axis, and can then have
    further axes for landmarks or candidates. Pass an explicit Boolean mask
    to use a custom side layout or a single hand.
    """

    def __init__(self, basis):
        if basis.ndim < 2 or basis.shape[-2:] != (3, 3):
            raise ValueError('Expected a gravity-aligned yaw basis [...,3,3]')
        self.basis = basis
        self.batch = basis.shape[:-2]

    def _geometry(self, value, tail):
        shape = value.shape[:-tail] if tail else value.shape
        if shape[:len(self.batch)] != self.batch:
            raise ValueError('Input must share the yaw basis batch dimensions')
        trailing = len(shape) - len(self.batch)
        return (shape, self.basis.reshape(*self.batch, *(1,) * trailing, 3, 3))

    def _sign(self, value, shape, left):
        if left is None:
            axis = len(self.batch)
            if len(shape) <= axis or shape[axis] != 2:
                raise ValueError('Default side handling expects an anatomical [left,right] axis')
            left = torch.tensor([True, False], device=value.device)
            mask_shape = (1,) * axis + (2,) + (1,) * (len(shape) - axis - 1)
            left = left.reshape(mask_shape)
        else:
            left = torch.as_tensor(left, device=value.device)
            if left.dtype != torch.bool or left.ndim > len(shape):
                raise ValueError('Use a Boolean side mask on the leading coordinate axes')
            left = left.reshape(*left.shape, *(1,) * (len(shape) - left.ndim)) if len(shape) else left
        return torch.where(left, value.new_tensor(-1.0), value.new_tensor(1.0))

    @staticmethod
    def _polar_parity(sign):
        one = torch.ones_like(sign)
        return torch.stack((sign, one, one), dim=-1)

    def vectors(self, value, left=None, *, inverse=False):
        """Transform polar directions, including already-oriented surface normals."""
        if value.ndim < 1 or value.shape[-1] != 3:
            raise ValueError('Expected vector values ending in XYZ')
        shape, basis = self._geometry(value, 1)
        parity = self._polar_parity(self._sign(value, shape, left))
        if inverse:
            return (basis @ (value * parity).unsqueeze(-1)).squeeze(-1)
        return (basis.transpose(-1, -2) @ value.unsqueeze(-1)).squeeze(-1) * parity

    def points(self, value, origin, left=None, *, inverse=False):
        """Transform positions using a physical origin such as the side's wrist."""
        if origin.ndim < 1 or origin.shape[-1] != 3 or origin.ndim > value.ndim:
            raise ValueError('Origin must be in world metres and end in XYZ')
        anchor = origin.reshape(*origin.shape[:-1], *(1,) * (value.ndim - origin.ndim), 3)
        if inverse:
            return self.vectors(value, left, inverse=True) + anchor
        return self.vectors(value - anchor, left)

    def rotations(self, value, left=None, *, inverse=False, relative=False):
        """Transform proper rotations without introducing a reflected matrix.

        With `relative=False`, columns of each input frame describe native
        joint axes in world coordinates. With `relative=True`, the rotation
        acts on world vectors and is conjugated into the canonical basis.
        """
        if value.ndim < 2 or value.shape[-2:] != (3, 3):
            raise ValueError('Expected rotation values ending in [3,3]')
        shape, basis = self._geometry(value, 2)
        parity = self._polar_parity(self._sign(value, shape, left))
        rows, columns = (parity.unsqueeze(-1), parity.unsqueeze(-2))
        if inverse:
            world = basis @ (value * rows * columns)
            return world @ basis.transpose(-1, -2) if relative else world
        local = basis.transpose(-1, -2) @ value
        if relative:
            local = local @ basis
        return local * rows * columns

    def axial(self, value, left=None, *, inverse=False):
        """Transform pseudovectors such as axis-angle rotation increments."""
        shape, _ = self._geometry(value, 1)
        sign = self._sign(value, shape, left)
        return self.vectors(value, left, inverse=inverse) * sign.unsqueeze(-1)

    def swivel(self, value, left=None):
        """Transform an angle about a polar arm axis. Its inverse is the same flip."""
        shape, _ = self._geometry(value, 0)
        return value * self._sign(value, shape, left)
