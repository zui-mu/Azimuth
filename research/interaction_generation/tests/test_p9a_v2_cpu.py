"""Exercise the v2 seal reader against a complete small CPU-made receipt matrix."""

from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from interaction_generation import p9a_v2_cpu as cpu


class V2SealMatrix(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root/"v2"
        self.prior = self.root/"v1"
        self.assets = {"model":{"model_sha256":"model"},"cad":{"cad_geometry_sha256":"cad"}}
        self.v1_lock, self.inputs, self.planes = {},{},{}
        self.keys = [(s,h) for s in cpu.v1.SOURCES for h in cpu.v1.SHAPES]
        for source,shape in self.keys:
            self.prepare_fixture(source,shape)
        cpu.v1._atomic(self.prior/"protocol.json",dict(assets=dict(shape_inputs_sha256=self.v1_lock)))
        protocol = self.out/"protocol.json"
        cpu.v1._atomic(protocol,dict(
            assets=dict(model_sha256="model",sdf_sha256="sdf",v1_protocol_sha256=cpu.v1._sha(self.prior/"protocol.json"),
                        shape_inputs_sha256=self.inputs,v1_shape_inputs_sha256=self.v1_lock,
                        shape_planes_sha256=self.planes),
            cases=dict(sources=list(cpu.v1.SOURCES),shapes=list(cpu.v1.SHAPES),default=cpu.v1.DEFAULT,
                       ablations=[],pure_seed_count=4,independent_warm=True),
            budget=dict(polish=dict(iterations=8,p5f="all OFF",soft_seconds=30.)),
            gpu=dict(optimization=dict(steps=2),trace=dict(stride=1),
                     v2=dict(planes=dict(numeric_frame_tolerance=5.e-5)))))
        self.protocol_sha = cpu.v1._sha(protocol)
        (self.out/"protocol.sha256").write_text(self.protocol_sha,encoding="utf-8")
        cases = {f"{s}/{h}":self.write_seals(s,h) for s,h in self.keys}
        cpu.v1._atomic(self.out/"negative-controls.json",dict(protocol_sha256=self.protocol_sha,
                                                           passed=True,cases=cases))

    def prepare_fixture(self, source, shape):
        case = self.out/"cases"/source/shape
        prior = self.prior/"cases"/source/shape
        for folder in (case,prior):
            folder.mkdir(parents=True)
        native = {key:np.zeros(dims,np.float32) for key,dims in cpu.INPUT_SHAPES.items()}
        native.update({key:np.zeros(dims,np.float32) for key,dims in cpu.WARM_SHAPES.items()})
        native["loo_reliability"] = np.zeros(55,np.float32)
        for key in cpu.LEGACY_FIELDS:
            native[key] = np.zeros(1,np.float32)
        np.savez(prior/"input.npz",**native)
        shutil.copyfile(prior/"input.npz",case/cpu.V1_INPUT_FILE)
        legacy_sha = cpu.v1._sha(prior/"input.npz")
        receipt = dict(input_sha256=legacy_sha, assets=self.assets,
                       context_sha256="runtime",p8a_protocol_sha256="p8a")
        cpu.v1._atomic(prior/"input-receipt.json",receipt)
        planes = dict(plane_origin=np.zeros((1,3),np.float32),plane_normal=np.array([[0,0,1]],np.float32),
                      plane_tangents=np.eye(3,dtype=np.float32)[None,:2],plane_uv_limits=np.zeros((1,1,3),np.float32),
                      plane_contact_mask=np.zeros((1,10475),bool),plane_is_ground=np.array([True]),
                      plane_is_support=np.array([False]))
        np.savez(case/cpu.PLANE_FILE,**planes)
        np.savez(case/"input.npz",**cpu._packet_sources(prior/"input.npz",case/cpu.PLANE_FILE))
        packet,plane_sha = cpu.v1._sha(case/"input.npz"),cpu.v1._sha(case/cpu.PLANE_FILE)
        key = f"{source}/{shape}"
        self.v1_lock[key],self.inputs[key],self.planes[key] = legacy_sha,packet,plane_sha
        cpu.v1._atomic(case/"input-receipt.json",dict(receipt,input_sha256=packet,v1_input_sha256=legacy_sha,
                       v1_input_file=cpu.V1_INPUT_FILE,v1_input_receipt_sha256=cpu.v1._sha(prior/"input-receipt.json"),
                       planes_file=cpu.PLANE_FILE,planes_sha256=plane_sha))

    def write_seals(self, source, shape):
        case = self.out/"cases"/source/shape
        primary = case/"gpu"/cpu.v1.DEFAULT
        primary.mkdir(parents=True)
        rows,payload = {},{}
        tracks = dict(columns=cpu.READOUT,site_columns=cpu.SITE_METRICS,proxy_columns=cpu.PROXY_FIELDS,
                      proxy_regions=["test"])
        q,t,b = [np.zeros(s,np.float32) for s in ((55,3),(3,),(10,))]
        for seed in (*cpu.v1.SEEDS,cpu.v1.WARM):
            if seed=="seed_3":
                rows[seed] = dict(status="error",error="registered synthetic backprop error")
                continue
            pose = primary/f"{seed}.npz"
            cpu.v1.save_shape_pose(pose,q,t,b)
            payload[pose.name] = cpu.v1._sha(pose)
            rows[seed] = dict(status="completed",file=pose.name,sha256=payload[pose.name],
                              pose_sha256=cpu.v1._pose_sha(q,t),steps=2,energy=0.,self_proxy=0.,
                              metrics=dict(terminal_eligible=True),
                              site_metrics=[dict.fromkeys(cpu.SITE_METRICS,0.)])
            main = np.zeros((3,len(cpu.READOUT)),np.float32)
            main[:,0] = np.arange(3)
            tracks[seed] = main
            tracks[f"{seed}_sites"] = np.zeros((3,1,len(cpu.SITE_METRICS)),np.float32)
            tracks[f"{seed}_self"] = np.zeros((3,1,len(cpu.PROXY_FIELDS)),np.float32)
        trace = primary/"trace.npz"
        np.savez(trace,**tracks)
        payload[trace.name] = cpu.v1._sha(trace)
        cpu.v1._atomic(primary/"sealed.json",dict(
            protocol_sha256=self.protocol_sha,variant=cpu.v1.DEFAULT,input_sha256=self.inputs[f"{source}/{shape}"],
            planes_sha256=None,model_sha256="model",sdf_sha256="sdf",cad_sha256="cad",
            seeds=rows,selected_id="seed_0",selected_sha256=rows["seed_0"]["sha256"],
            selected_pose_sha256=rows["seed_0"]["pose_sha256"],ranked_ids=["seed_0","seed_1","seed_2"],
            trace=dict(file=trace.name,sha256=payload[trace.name],columns=cpu.READOUT)))
        modes = {}
        for mode in ("removed","replaced"):
            folder = case/"negative-controls"/mode
            shutil.copytree(primary,folder/"gpu")
            shutil.copyfile(case/"input.npz",folder/"input.npz")
            modes[mode] = dict(passed=True,same_input=True,same_selection=True)
        return dict(passed=True, selected="seed_0",reference_hashes=payload,by_control=modes)

    def test_primary_and_controls_load_without_v1_ablations(self):
        with patch.object(cpu,"V1",self.prior):
            digest,panel = cpu._sealed_panel(self.out,"model")
        self.assertEqual(digest,self.protocol_sha)
        self.assertEqual(set(panel),set(self.keys))
        self.assertTrue(all(list(runs)==[cpu.v1.DEFAULT] for runs in panel.values()))
        self.assertEqual(panel["set_01","neutral"][cpu.v1.DEFAULT]["rows"]["seed_3"]["status"],"error")

    def test_tampered_control_trace_is_rejected(self):
        folder = self.out/"cases"/"set_01"/"neutral"/"negative-controls"/"removed"/"gpu"
        with (folder/"trace.npz").open("ab") as trace:
            trace.write(b"changed")
        with patch.object(cpu,"V1",self.prior), self.assertRaisesRegex(ValueError,"trace hash mismatch"):
            cpu._sealed_panel(self.out,"model")


if __name__=="__main__":
    unittest.main()
