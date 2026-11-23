"""Constrain floor and furniture support without forcing a lifted foot down."""
import torch

SIDES = ('left','right')
PITCH = [1,2,4,5,7,8,10,11]


def floor_heights(mesh,vertices):
    return torch.stack([min_for_side(mesh,vertices,side)-mesh.floor_z for side in SIDES])


def min_for_side(mesh,vertices,side):
    return torch.minimum(vertices[getattr(mesh,f'{side}_heel'),2].min(),
                         vertices[getattr(mesh,f'{side}_forefoot'),2].min())


def fit_support(mesh,q,t,target_foot_m,*,seated_sides=(),image_loss=None,max_updates=44,reference=False):
    _, original_joints = mesh.surface(q,t)
    low, high = mesh.chair_boxes.unbind(1)
    deltas = torch.zeros(11,dtype=q.dtype,requires_grad=True)
    desired = q.new_tensor(target_foot_m)
    solver = torch.optim.LBFGS([deltas],max_iter=max_updates,line_search_fn='strong_wolfe')

    def decode():
        p = q.clone()
        p[PITCH,0] += (.52 if reference else .40)*deltas[:8].tanh()
        translation = t + q.new_tensor([.025,.075,.095 if reference else .040])*deltas[8:].tanh()
        return p,translation

    def closure():
        solver.zero_grad()
        pose,translation = decode()
        vertices,joints = mesh.surface(pose,translation)
        points = vertices[:,None,:]
        distance = torch.minimum(points-low,high-points).amin(-1).amax(0)
        collision = (distance+.00025).relu().square().sum()
        floor = (mesh.floor_z+.0003-vertices[:,2].min()).relu().square()
        height = ((floor_heights(mesh,vertices)-desired)/.004).square().mean()
        seat = []
        for side in seated_sides or SIDES:
            pelvis = vertices[getattr(mesh,f'{side}_seat')]
            xy = pelvis[:,:2]
            miss = (mesh.seat_low-xy).relu()+(xy-mesh.seat_high).relu()
            vertical = (pelvis[:,2]-mesh.seat_z-.0008)
            seat.append((miss.square().sum(-1)+vertical.square()).min())
        support = torch.stack(seat)
        seat_cost = (support.mean() if seated_sides else support.min()) / .004**2
        drift = ((joints[:22]-original_joints[:22])/.025).square().sum(-1).mean()
        loss = (.35 if reference else .7)*drift + .75*height + .85*seat_cost + 65e6*(collision+floor)
        if image_loss is not None:
            loss = loss + .28*image_loss(joints)
        loss.backward()
        return loss

    with torch.enable_grad():
        solver.step(closure)
        pose, translation = decode()
    return pose.detach(),translation.detach()
