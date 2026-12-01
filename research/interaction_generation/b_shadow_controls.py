"""Deterministic analytic controls for the P7B measurement-only CLI."""

import numpy as np

from .b_contact_patch import contact_patch, planar_patch
from .b_fold_audit import audit_pairs
from .geometry import OriginalMesh, check_meshes, self_crossings


# All dimensions are in metres. A thin or thick box shares the same top.
PLATE = np.array([[-.03,-.03,0.],[.03,-.03,0.],[.03,.03,0.],[-.03,.03,0.]])
TOP = np.array([[0,1,2],[0,2,3]])
SURFACE = np.vstack((TOP, TOP[:, ::-1]+4, [[0,4,5],[0,5,1],[1,5,6],[1,6,2],
                                           [2,6,7],[2,7,3],[3,7,4],[3,4,0]]))
SKIN = np.array([[-.015,-.010,.001],[.015,-.010,.001],[.015,.010,.001],[-.015,.010,.001]])
DEPTHS_MM = (.25, .5, 1., 2., 5., 10.)


def area_controls():
    def patch(v, f, mm=2.):
        return planar_patch(v, f, PLATE[TOP], mm/1000.)

    cross = np.array([[0.,0.,.001],[0.,.02,.019],[.02,0.,.019]])
    split = np.vstack((cross, (cross + np.roll(cross,-1,axis=0))/2))
    ca = OriginalMesh(PLATE, TOP, {'top':[0,1]})
    plate = OriginalMesh(np.vstack((PLATE, PLATE+[0.,0.,-.002])), SURFACE, {'top':[0,1]})
    through = np.array([[-.025,-.01,.001],[-.025,.01,.001],[-.005,-.01,-.003]])
    f = np.array([[0,1,2]])
    edge = dict(body_part='left_palm', role='support', surface='top', samples=[0,1,2])
    trans = contact_patch(through,f,[20]*3,plate,edge,check_meshes(through,f,plate))
    edge = dict(edge,samples=[0,1,2,3])
    nondeclared = contact_patch(np.vstack((SKIN, SKIN+[.01,0.,0.])),
                                np.vstack((TOP[:,::-1],TOP[:,::-1]+4)),[20]*4+[21]*4,ca,edge,{})
    fixtures = [
        ('analytic_6cm2',patch(SKIN,TOP[:,::-1]),6.),
        ('height_crossing_triangle',patch(cross,[[0,1,2]],10),.5),
        ('tessellation_invariant',patch(split,[[0,3,5],[3,1,4],[5,4,2],[3,4,5]],10),.5),
        ('outside_finite',patch(SKIN+[.09,0.,0.],TOP[:,::-1]),0.),
        ('reversed_normal',patch(SKIN,TOP),0.),
        ('above_window_gap',patch(SKIN+[0.,0.,.002],TOP[:,::-1]),0.),
        ('opposing_side_pierce',trans['curve']['2'],0.),
        ('only_declared_skin',nondeclared['curve']['2'],6.),
    ]
    return [dict(id=name, expected_cm2=expected, measured=reading,
                 pass_measurement=abs(reading['cm2']-expected)<1.e-9)
            for name, reading, expected in fixtures]


def _joint_frame(joints, anchor, link):
    normal = joints[link]-joints[anchor]
    normal /= np.linalg.norm(normal)
    tangent = np.cross(np.eye(3)[np.argmin(abs(normal))],normal)
    tangent /= np.linalg.norm(tangent)
    return np.stack((tangent,np.cross(normal,tangent),normal),axis=1)


def _control(joints, name, anchor, link, receiver_label, source_label, depth, *, surface_only=False):
    frame = _joint_frame(joints, anchor, link)
    box = np.vstack((PLATE, PLATE+[0.,0.,-.025])) @ frame.T + joints[anchor]
    raw = np.array([[.012,-.006,-depth/1000.],[.013,-.006,.012],[.011,.004,.012]])
    if surface_only:
        raw = np.array([[.012,-.04,-depth/1000.],[.012,.04,-depth/1000.],[.012,0.,.026]])
    source = raw @ frame.T + joints[anchor]
    vertices = np.vstack((box,source))
    faces = np.vstack((SURFACE, [8,9,10]))
    labels = [receiver_label]*8 + [source_label]*3
    frozen = (0,len(SURFACE))
    exact_pairs = self_crossings(vertices, faces)['pairs']
    evidence = audit_pairs(vertices,faces,labels,[frozen],[(receiver_label,source_label)])['pairs'][0]
    g = evidence['geometry']
    measured = g['second_into_first']['max_depth_mm']
    winding = evidence['inside'][1]['states']
    expected_winding = ['outside']*3 if surface_only else ['inside','outside','outside']
    return dict(region=name, expected_advance_mm=depth, anchor_joint=anchor,
                oriented_axis=frame[:,2].tolist(), exact_pair_present=list(frozen) in exact_pairs,
                measured_source_prism_mm=measured, expected_vertex_states=expected_winding, details=evidence,
                detected=(list(frozen) in exact_pairs and g['intersection_length_mm'] > 0.
                          and abs(measured-depth)<1.e-7 and winding==expected_winding))


def fold_controls(joints):
    # Analytical patches are tied to anatomical coordinates. These are deliberately
    # constructed negatives, not sampled live bodies or shape calibration labels.
    joint = np.asarray(joints,dtype=float)
    fixtures = [('pelvis×hip',0,1,0,1), ('shoulder×axilla',16,18,16,9), ('head×jaw',15,22,15,22)]
    sweep = [_control(joint,*args,depth) for args in fixtures for depth in DEPTHS_MM]
    examples = [('pure_surface_no_inner_vertex',0,1,0,1), ('hand×thigh',4,1,4,20),
                ('distal_foot',7,10,7,10), ('finger×finger',25,26,25,26)]
    extra = [_control(joint,*args,2.,surface_only=i==0) for i,args in enumerate(examples)]
    points = np.vstack((PLATE,PLATE+[0.,0.,-.002]))
    plate = OriginalMesh(points,SURFACE,{'top':[0,1]})
    hand = np.array([[.012,-.006,-.003],[.013,-.006,.008],[.011,.004,.008]])
    exact = check_meshes(hand,np.array([[0,1,2]]),plate)
    evidence = [dict(pair=pair, geometry=audit_pairs(
        np.vstack((points,hand)),np.vstack((SURFACE,[8,9,10])),[0]*8+[20]*3,
        [(len(SURFACE),pair[1])],[(20,0)])['pairs'][0]['geometry'])
        for pair in exact['transverse_pairs']]
    return dict(sweep=sweep, extra=extra,
                cad=dict(id='human_furniture_through_pierce', expected_top_depth_mm=3.,
                         original_cad_status=exact['status'], original_transverse_pairs=exact['transverse_pairs'],
                         audit=evidence,
                         detected=(exact['status']=='fail' and any(pair[1]<2 for pair in exact['transverse_pairs'])
                                   and any(2<=pair[1]<4 for pair in exact['transverse_pairs'])
                                   and all(e['geometry']['intersection_length_mm']>0. for e in evidence)
                                   and any(e['pair'][1]<2 and abs(
                                       e['geometry']['first_into_second']['max_depth_mm']-3.)<1.e-7 for e in evidence))))
