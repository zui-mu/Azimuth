"""Opt-in pinhole registration from visible furniture pixels in the original RGB frame."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .batch_conditions import _raster
from .camera_registration import project
from .p6b_image_gate import _shell
from .p6b_kit import REGION, _rim
from .p6e_rim import arm_occlusion, measure_rim


SCALE_BOUNDS = (.75, 1.25)
MAX_CENTER_SHIFT_PX = 72
MAX_ANGLE_DEG = 8.
CENTER_TRAVEL_FRACTION = .08


def _bounds(mask):
    yy, xx = np.nonzero(mask)
    return int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)


def _observed(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
    border = np.concatenate([lab[:5].reshape(-1,3), lab[-5:].reshape(-1,3),
                             lab[:,:5].reshape(-1,3), lab[:,-5:].reshape(-1,3)])
    background = np.median(border, axis=0)
    noise = np.quantile(np.linalg.norm(border-background,axis=1), .9)
    return np.linalg.norm(lab-background,axis=2) > max(16.,2.5*noise), noise <= 26.


def _subpixel_similarity(mask, observed, visible, scale, delta, ymin):
    """Refine the raster search on the visible leg boundaries in original RGB pixels."""
    ref_y, ref_x = np.nonzero(_shell(mask))
    lower = ref_y >= ymin
    reference = np.column_stack((ref_x[lower], ref_y[lower])) + .5
    yy, xx = np.nonzero(_shell(observed) & visible)
    target = np.column_stack((xx, yy)) + .5
    if min(len(target), len(reference)) < 80:
        return scale, delta
    tree = cKDTree(target)
    centre = reference.mean(axis=0)
    start_scale, start_centre = scale, scale * centre + delta
    guard = cv2.erode(visible.astype('uint8'), None, iterations=2).astype(bool)
    for _ in range(12):
        positions = scale * reference + delta
        pixels = np.floor(positions).astype(int)
        inside = ((pixels >= 0) & (pixels < mask.shape[::-1])).all(axis=1)
        valid = np.flatnonzero(inside)
        valid = valid[guard[pixels[valid, 1], pixels[valid, 0]]]
        distances, indices = tree.query(positions[valid])
        close = distances < 3.5
        if close.sum() < 80:
            break
        a, b = reference[valid[close]], target[indices[close]]
        a0, b0 = a.mean(axis=0), b.mean(axis=0)
        denominator = np.square(a-a0).sum()
        if denominator < 1:
            break
        new_scale = float(((a-a0)*(b-b0)).sum() / denominator)
        new_delta = b0 - new_scale * a0
        displacement = new_scale * centre + new_delta - start_centre
        if (not SCALE_BOUNDS[0] <= new_scale <= SCALE_BOUNDS[1]
                or abs(new_scale-start_scale) > .025 or np.linalg.norm(displacement) > 3):
            break
        change = np.max(np.abs(positions-(new_scale*reference+new_delta)))
        scale, delta = new_scale, new_delta
        if change < .01:
            break
    return scale, delta


def _fit_similarity(mask, observed, visible):
    """Search scales with exact masked intersection/union over bounded integer shifts.

    Fit the lower furniture silhouette. Keep the interaction rim out of the fit.
    Report the translation in the image-corner convention of the camera intrinsics.
    """
    x0,y0,x1,y1 = _bounds(mask)
    y0 += round(.48*(y1-y0))
    pad = 4
    x0,y0 = max(0,x0-pad),max(0,y0-pad)
    x1,y1 = min(mask.shape[1],x1+pad),min(mask.shape[0],y1+pad)
    patch = mask[y0:y1,x0:x1].astype('float32')
    origin = np.array([x0,y0])
    height,width = patch.shape
    image = (observed & visible).astype('float32')
    valid = visible.astype('float32')
    best = (0.,1.,np.zeros(2))
    def search(scale):
        shape = np.rint(np.array([width,height])*scale).astype(int)
        if np.any(shape < 3):
            return
        sw,sh = shape
        template = cv2.resize(patch,(int(sw),int(sh)),interpolation=cv2.INTER_AREA)
        # Bound the displacement of this window's centre regardless of zoom.
        expected = origin + .5*(np.array([width,height])-shape)
        lo = np.maximum(0,np.ceil(expected-MAX_CENTER_SHIFT_PX).astype(int))
        hi = np.minimum(np.array(mask.shape[::-1])-shape,np.floor(expected+MAX_CENTER_SHIFT_PX).astype(int))
        if np.any(hi<lo):
            return
        region = np.s_[lo[1]:hi[1]+sh, lo[0]:hi[0]+sw]
        intersection = cv2.matchTemplate(image[region],template,cv2.TM_CCORR)
        area = cv2.matchTemplate(valid[region],template,cv2.TM_CCORR)
        integral = cv2.integral(image[region])
        total = integral[sh:,sw:]-integral[:-sh,sw:]-integral[sh:,:-sw]+integral[:-sh,:-sw]
        scores = intersection/np.maximum(area+total-intersection,1.)
        scores[area < max(80., .45*template.sum())] = 0.
        iy,ix = np.unravel_index(scores.argmax(),scores.shape)
        # Correct the subpixel origin for rounding the resized template dimensions.
        delta = lo+[ix,iy]-scale*origin+.5*(shape-scale*np.array([width,height]))
        nonlocal best
        if scores[iy,ix] > best[0]:
            best = (float(scores[iy,ix]), float(scale), delta)
    for s in np.linspace(*SCALE_BOUNDS,21):
        search(s)
    coarse = best[1]
    for s in np.arange(max(SCALE_BOUNDS[0],coarse-.025),min(SCALE_BOUNDS[1],coarse+.025)+.001,.0025):
        search(s)
    real = mask[y0:y1,x0:x1] & visible[y0:y1,x0:x1]
    seen = image[y0:y1,x0:x1].astype(bool)
    base = (real & seen).sum()/max((real|seen).sum(),1)
    score,scale,delta = best
    if score < .50 or score < base+.012:
        return 1., np.zeros(2), float(base), score
    scale, delta = _subpixel_similarity(mask, observed, visible, scale, delta, y0+pad)
    return scale,delta,float(base),score


def _cad_frame(cad, camera):
    k,r,t = (np.asarray(camera[key]) for key in ('K','R','t'))
    if (not np.isclose(k[0, 0], k[1, 1]) or not np.allclose(k[[0, 1], [1, 0]], 0)
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError('The calibrated table raster requires square pixels and zero skew.')
    # The shared CAD rasterizer expects the look-at representation of the same R,t.
    distance = t[2]
    target = -r.T@(t-np.array([0.,0.,distance]))
    return _raster(cad.vertices,cad.faces,(camera['width'],camera['height']),
                   (k,r,t,target,distance,None))


def _raster_camera(cad, camera):
    _,depth,mask = _cad_frame(cad, camera)
    return mask,depth


def _quality(mask, observed, visible):
    a,b = _shell(mask)&visible, _shell(observed)&visible
    union = ((mask|observed)&visible).sum()
    if min(a.sum(), b.sum())<30 or not union:
        return 100.,0.
    pa,pb = np.argwhere(a),np.argwhere(b)
    distances = [cKDTree(pa).query(pb)[0],cKDTree(pb).query(pa)[0]]
    return sum(d.mean() for d in distances)*.5, float((mask&observed&visible).sum()/union)


def _bounded_pose(cad,camera,mask,observed,visible):
    """Fit a small SE(3) correction to leg edges. Reserve distal legs for validation."""
    r,t,k = (np.asarray(camera[key],dtype=float) for key in ('R','t','K'))
    centre = -r.T@t
    travel = CENTER_TRAVEL_FRACTION*np.linalg.norm(np.ptp(cad.vertices,axis=0))
    angle = np.deg2rad(MAX_ANGLE_DEG)
    start_error,start_iou = _quality(mask,observed,visible)
    x0,y0,x1,y1 = _bounds(mask)
    y = np.arange(mask.shape[0])[:,None]
    train = visible & (y>=y0+.38*(y1-y0)) & (y<y0+.78*(y1-y0))
    foot = visible & (y>=y0+.78*(y1-y0))
    base_leg = []
    for side in (np.arange(mask.shape[1])<(x0+x1)/2, np.arange(mask.shape[1])>=(x0+x1)/2):
        v=foot & side
        base_leg.append((_quality(mask,observed,v),v))
    if start_error < 1.5 or any(q[0]>=100 for q,_ in base_leg):
        return camera,mask,0.,0.
    target = np.argwhere(_shell(observed)&train)[:,::-1]+.5
    if len(target)<80:
        return camera,mask,0.,0.
    tree=cKDTree(target)
    def unpack(p):
        rot=Rotation.from_rotvec(angle*p[:3]).as_matrix()@r
        pos=centre+travel*r.T@p[3:]
        return {**camera,'R':rot.tolist(),'t':(-rot@pos).tolist()}
    params=np.zeros(6)
    current=camera
    for _ in range(8):
        raster,depth = _raster_camera(cad,current)
        iy,ix = np.nonzero(_shell(raster)&train)
        if len(ix)<80:
            break
        pix = np.column_stack((ix+.5,iy+.5))
        xyz = (np.column_stack((pix,np.ones(len(ix))))@np.linalg.inv(k).T)*depth[iy,ix,None]
        world = (xyz-np.array(current['t']))@np.array(current['R'])
        fd,j=tree.query(pix)
        rd,i=cKDTree(pix).query(target)
        # Reject gross silhouette mismatches as correspondences, keep depth under the CAD lock.
        forward,reverse=fd<15.,rd<15.
        if min(forward.sum(),reverse.sum())<50:
            break
        a=np.vstack((world[forward],world[i[reverse]]))
        b=np.vstack((target[j[forward]],target[reverse]))
        def residual(p):
            uv,_=project(a,unpack(p))
            return np.r_[(uv-b).ravel(),np.sqrt(len(a))*p*.6]
        step=least_squares(residual,params,bounds=(-1,1),loss='soft_l1',f_scale=2.,max_nfev=24).x
        if max(np.linalg.norm(step[:3]),np.linalg.norm(step[3:]))>1.:
            break
        jump=np.linalg.norm(step-params)
        current,params=unpack(step),step
        if jump<.005:
            break
    candidate,_=_raster_camera(cad,current)
    error,iou=_quality(candidate,observed,visible)
    if error>start_error-.35 or iou<start_iou+.01:
        return camera,mask,0.,0.
    for (old_error,old_iou),valid in base_leg:
        new_error,new_iou=_quality(candidate,observed,valid)
        if new_error>old_error+.15 or new_iou<old_iou-.015:
            return camera,mask,0.,0.
    return current,candidate,MAX_ANGLE_DEG*np.linalg.norm(params[:3]),1000*travel*np.linalg.norm(params[3:])


def register_view(rgb, person, cad, camera, mask, rim, *, detection=None):
    """Return effective camera, its CAD mask/rim, strict view verdict and fit receipt."""
    effective = camera
    final_mask, final_rim = mask, rim
    scale, delta = 1., np.zeros(2)
    rot_deg = travel_mm = 0.
    original_fit = best_fit = None
    observed, background_ok = _observed(rgb)
    if person is not None and background_ok and mask.any():
        visible = ~cv2.dilate(person.astype('uint8'), None, iterations=3).astype(bool)
        scale, delta, original_fit, best_fit = _fit_similarity(mask, observed, visible)
        if scale != 1. or delta.any():
            sim = np.array([[scale, 0, delta[0]], [0, scale, delta[1]], [0, 0, 1.]])
            effective = {**camera, 'K': (sim @ camera['K']).tolist()}
            final_mask, _ = _raster_camera(cad, effective)
        effective, final_mask, rot_deg, travel_mm = _bounded_pose(
            cad, effective, final_mask, observed, visible)
        if effective is not camera:
            final_rim, _ = _rim(cad, effective)
    tabletop = limb = None
    if person is not None and final_mask.any():
        face_ids, _, _ = _cad_frame(cad, effective)
        tabletop = np.isin(face_ids, list(cad.regions[REGION]))
        limb = arm_occlusion(detection, final_mask.shape)
    gate = measure_rim(rgb, final_mask, final_rim, person, tabletop=tabletop, limb=limb)
    receipt = dict(scale=scale, translation_px=delta.tolist(), rotation_deg=rot_deg,
                   centre_travel_mm=travel_mm, leg_fit_initial_iou=original_fit,
                   leg_fit_best_iou=best_fit, effective_camera=effective, original_camera=camera)
    return effective, final_mask, final_rim, gate, receipt
