"""Course-11.2 integrity regressions, without requiring model weights or private data."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from azimuth.pipeline import _geometry_checks
from azimuth.report import geometry_status, GUARDS
from azimuth.solver.refiner.geometry_refiner import TOL_MM
from workbench.data import inspect_case, paths
from workbench.integrity import LEGACY_MANIFEST, SHAPES, validate_arrays, seal, verify


def measurements():
    g=dict(triangle_inset_tolerance_mm=TOL_MM,intersecting_triangles_by_component={'seat':0},
           sampled_penetration_mm_by_component={'seat':0.},components_enclosed_by_human_mesh=[],
           ground_penetration_mm=0.,maximum_sampled_penetration_mm=0.,floor_minimum_gap_mm=1.,
           seat_gap_mm=dict(left=1.,right=2.),
           feet_gap_mm={side:dict(heel=3.,forefoot=0.) for side in ('left','right')})
    return dict(v1=copy.deepcopy(g),refined=g,geometry_checks=_geometry_checks(g))


class GeometryTests(unittest.TestCase):
    def test_invalid_checks(self):
        self.assertEqual(geometry_status({'status':'NOT_EVALUATED'}),'NOT_EVALUATED')
        for value in ({},[],None,'False',0,{'extra':True}):
            self.assertEqual(geometry_status(dict(measurements(),geometry_checks=value)),'INVALID')
        for field in GUARDS:
            m=measurements()
            m['geometry_checks'].pop(field)
            self.assertEqual(geometry_status(m),'INVALID')
            for value in (0,1,None,'False',False,[],{}):
                m['geometry_checks'][field]=value
                self.assertEqual(geometry_status(m),'INVALID')

    def test_measures(self):
        self.assertEqual(geometry_status(measurements()),'PASS')
        for name,value in [('ground_penetration_mm',None),('floor_minimum_gap_mm',float('inf')),
                           ('maximum_sampled_penetration_mm',float('nan')),('seat_gap_mm',{'left':0}),
                           ('intersecting_triangles_by_component',{}),('feet_gap_mm',[]),
                           ('components_enclosed_by_human_mesh',['other']),('triangle_inset_tolerance_mm',1),
                           ('sampled_penetration_mm_by_component',{'seat':1})]:
            m=measurements()
            m['refined'][name]=value
            self.assertEqual(geometry_status(m),'INVALID')
        m=measurements()
        g=m['refined']
        g['intersecting_triangles_by_component']['seat']=10
        g['maximum_sampled_penetration_mm']=g['sampled_penetration_mm_by_component']['seat']=0.9971857070922852
        self.assertEqual(geometry_status(m),'INVALID')
        m['geometry_checks']=_geometry_checks(g)
        self.assertEqual(geometry_status(m),'FAIL')

    def test_altered_seat(self):
        v,c=paths('fresh_rest',ROOT,ROOT)
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/c.name
            p.write_bytes(c.read_bytes())
            obj=c.with_suffix('.obj').read_text().splitlines()
            for i,line in enumerate(obj):
                if line.startswith('v '):
                    a=line.split()
                    a[3]=str(float(a[3])-.05)
                    obj[i]=' '.join(a)
                    break
            p.with_suffix('.obj').write_text('\n'.join(obj))
            with self.assertRaises(ValueError):
                inspect_case(v,p)


class ResultTests(unittest.TestCase):
    def test_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            arrays={prefix+k:np.zeros(shape,np.float32) for k,shape in SHAPES.items()
                    for prefix in ('v1_','refined_')}
            arrays['faces']=np.zeros((20908,3),np.int64)
            specs={k:dict(shape=list(a.shape),dtype=str(a.dtype),finite=True) for k,a in arrays.items()}
            run=dict(outputs=dict(arrays=specs),candidate={})
            np.savez(p/'result.npz',**arrays)
            validate_arrays(p,run)
            for k,v in [('faces',arrays['faces']-1),('faces',arrays['faces']+10475),
                        ('faces',arrays['faces'].astype(float)),('refined_packed',np.ones(69,np.float32)),
                        ('v1_translation',np.full(3,np.nan,np.float32)),('v1_joints',np.zeros((22,3))),
                        ('refined_pose',np.zeros(55))]:
                np.savez(p/'result.npz',**dict(arrays,**{k:v}))
                with self.assertRaises(ValueError):
                    validate_arrays(p,run)

    def test_completion_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            e=dict(profile='P3',identity='input',key='improve',at=1,seconds=2,changed=True)
            (p/'run.json').write_text(json.dumps({'manifest':{'sha256':LEGACY_MANIFEST}}))
            record=dict(index=e,geometry_status='PASS',run_id='real',contract='fixed',files={'result.npz':'ok'})
            with patch('workbench.integrity._check',return_value=record):
                self.assertEqual(verify(p,e,None,None)['evidence'],'legacy')
                self.assertFalse((p/'completion.json').exists())
                from workbench.data import digest
                (p/'run.json').write_text(json.dumps({'manifest':{'sha256':digest(ROOT/'configs/unified_manifest.json')}}))
                entry=seal(p,e,None,None)
                self.assertEqual(verify(p,entry,None,None),entry)
                for profile in ('A','D300'):
                    with self.assertRaises(ValueError):
                        verify(p,dict(entry,profile=profile),None,None)
                record['files']['result.npz']='changed'
                with self.assertRaises(ValueError):
                    verify(p,entry,None,None)
                (p/'completion.json').unlink()
                with self.assertRaises(ValueError):
                    verify(p,entry,None,None)
