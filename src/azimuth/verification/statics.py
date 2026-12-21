"""StaticVerifier/1 unit-weight, fixed-object feasibility with independent wrench audit."""
import numpy as np


FRICTION = .5
RESIDUAL = 1e-7


def estimated_com(joints):
    """Symmetric segmented centre-of-mass proxy using furniture-frame joints."""
    segments = [
        (0, 9, .32, .43), (9, 12, .13, .5), (12, 15, .078, .74),
        (1, 4, .10, .43), (2, 5, .10, .43), (4, 7, .0465, .43), (5, 8, .0465, .43),
        (7, 10, .0145, .5), (8, 11, .0145, .5),
        (16, 18, .028, .44), (17, 19, .028, .44),
        (18, 20, .016, .43), (19, 21, .016, .43),
        (20, 20, .006, 0.), (21, 21, .006, 0.),
    ]
    total = sum(mass for _, _, mass, _ in segments)
    return sum(mass * ((1-alpha) * joints[a] + alpha * joints[b])
               for a, b, mass, alpha in segments) / total


def equilibrium(com, points, normals, groups, minimum_loads=None):
    """Four rays inscribed in each Coulomb cone. Forces in BW, moments in BW m."""
    com = np.asarray(com, dtype=float)
    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    meta = dict(friction=FRICTION, rays=4, residual_limit=RESIDUAL, point_count=len(points))
    if com.shape != (3,) or not np.isfinite(com).all():
        return dict(**meta, status="UNCERTAIN", reason="invalid_com")
    meta.update(estimated_com_m=com.tolist())
    if not len(points):
        return dict(**meta, status="NOT_CHECKED", reason="no_support_samples")
    if (points.shape != (len(groups), 3) or normals.shape != points.shape
            or not np.isfinite([points, normals]).all()
            or np.any(abs(np.linalg.norm(normals, axis=1) - 1) > 1e-10)):
        return dict(**meta, status="UNCERTAIN", reason="invalid_support_geometry")
    names = list(dict.fromkeys(groups))
    requested = minimum_loads or {}
    if set(requested) - set(names) or any(not 0 <= x <= 1 for x in requested.values()):
        raise ValueError("Unbound or invalid support floor")
    floors = np.array([max(.01, requested.get(k, .01)) for k in names])
    selector = np.array([[k == g for g in groups] for k in names], dtype=float)
    meta.update(points_m=points.tolist(), normals=normals.tolist(), groups=groups,
                minimum_normal_loads=dict(zip(names, floors.tolist())))
    matrix = []
    for point, normal in zip(points, normals, strict=True):
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        tangent = np.cross(axis, normal)
        tangent /= np.linalg.norm(tangent)
        bitangent = np.cross(normal, tangent)
        for direction in (tangent, -tangent, bitangent, -bitangent):
            force = normal + FRICTION * direction
            matrix.append(np.r_[force, np.cross(point - com, force)])
    matrix = np.array(matrix).T
    gravity = np.array([0., 0., 1., 0., 0., 0.])
    if not np.isfinite(matrix).all():
        return dict(**meta, status="UNCERTAIN", reason="invalid_wrench")
    try:
        from scipy.optimize import linprog
        fit = linprog(np.ones(matrix.shape[1]), A_eq=matrix, b_eq=gravity,
                      A_ub=-selector.repeat(4, axis=1), b_ub=-floors,
                      bounds=(0, None), method="highs")
    except (ImportError, OSError):
        return dict(**meta, status="NOT_CHECKED", reason="missing_solver")
    except (RuntimeError, ValueError, ArithmeticError):
        return dict(**meta, status="UNCERTAIN", reason="solver_failure")
    meta.update(solver_status=int(fit.status), solver_message=str(fit.message))
    if not fit.success or fit.status != 0:
        if fit.status == 2 and not fit.success:
            return dict(**meta, status="FAIL", reason="infeasible")
        return dict(**meta, status="UNCERTAIN", reason="not_converged")
    try:
        x = np.asarray(fit.x, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return dict(**meta, status="UNCERTAIN", reason="invalid_solution")
    if x.shape != (matrix.shape[1],) or not np.isfinite(x).all():
        return dict(**meta, status="UNCERTAIN", reason="invalid_solution")
    # Reconstruct physical forces; do not trust the solver's own reported slacks.
    with np.errstate(over="ignore", invalid="ignore"):
        forces = (matrix[:3] * x).reshape(3, -1, 4).sum(axis=2).T
        normal = (forces * normals).sum(axis=1)
        friction_error = np.linalg.norm(forces - normal[:, None]*normals, axis=1) - FRICTION*normal
        residual = np.r_[forces.sum(axis=0), np.cross(points-com, forces).sum(axis=0)] - gravity
        loads = selector @ normal
        magnitudes = np.linalg.norm(forces, axis=1)
    if not np.isfinite(np.r_[residual, friction_error, loads, magnitudes]).all():
        return dict(**meta, status="UNCERTAIN", reason="nonfinite_wrench")
    error = float(max(abs(residual).max(), (floors-loads).max(), -x.min(), friction_error.max()))
    return dict(**meta, status="PASS" if error <= RESIDUAL else "UNCERTAIN",
                reason=None if error <= RESIDUAL else "invalid_residual",
                forces=forces.tolist(), vertical=forces[:, 2].tolist(), magnitude=magnitudes.tolist(),
                normal_load_fractions=dict(zip(names, loads.tolist())), max_violation=error,
                force_residual=residual[:3].tolist(), moment_residual_m=residual[3:].tolist())
