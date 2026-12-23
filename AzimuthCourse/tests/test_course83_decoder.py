import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from training.decoder_reproduction import verify_short, write_failure, digest
from training.evaluation.decoder_dev import choose, protect
from azimuth.prediction.unified.runtime import _forward_identity, SDF_SHA
from unittest.mock import patch


class DecoderReproduction(unittest.TestCase):
    def test_selection(self):
        cases = [dict(step=k,passed=k!=90,rank=[int(k==90)]) for k in (60,30,90)]
        self.assertEqual(choose(cases)["step"],30)
        self.assertIsNone(choose(cases[-1:]))

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            path = d/"probe.pt"
            identity = {"protocol":"test"}
            torch.save(dict(identity=identity,phase="short",step=12,real_updates=12),path)
            keys = "complete weights_changed protected gradients reload bounded tests ledger".split()
            doc = dict(phase="short",identity=identity,steps=12,checks=dict.fromkeys(keys,True),
                       technical_pass=True,checkpoint=digest(path))
            verify_short(doc,identity,12,path)
            for bad in [dict(steps=11),dict(checkpoint="wrong"),dict(identity={}),dict(checks={})]:
                with self.assertRaises(ValueError):
                    verify_short({**doc,**bad},identity,12,path)
            write_failure(d,"short",ValueError("test failure"))
            self.assertIn("test failure",(d/"short_failure.json").read_text())

    def test_inactive_and_frozen(self):
        q,t = torch.zeros(2,55,3),torch.zeros(2,3)
        tr = dict.fromkeys(("provisional_pose","goal","elbow","wrist_frame","swivel",
                            "rail_avoidance","raw_targets"),q)
        tr.update(active=torch.tensor([[1,0],[0,1]],dtype=torch.bool),translation=t)
        out = q.clone()
        out[0,16] = 1
        protect((q,t),(out,tr))
        for j in (0,1,17,19,21,30):
            bad = out.clone()
            bad[0,j] = 1
            with self.assertRaises(ValueError):
                protect((q,t),(bad,tr))

    def test_diagnostic_requires_external_digest_and_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"acceptance.json"
            doc = dict(schema="course83_review_v1",protocol_sha256="P",dataset_manifest_sha256="D",
                       selected=60,reload_exact_48=True,artifacts={"240":dict(sha256="x",mapping="m",eligible=False)})
            p.write_text(json.dumps(doc))
            data = dict(step=240,real_updates=240,model="ForwardRailTargets",recipe="forward_rail",
                        mapping_parameter_sha256="m",initializer=SDF_SHA,protocol_sha256="P",dataset_manifest_sha256="D")
            with patch.dict("os.environ",AZIMUTH_DECODER_RECEIPT_SHA256=digest(p)):
                self.assertTrue(_forward_identity(p,data,"x",True)["is_diagnostic"])
                for file_sha,opt in (("x",False),("fake",True)):
                    with self.assertRaises(ValueError):
                        _forward_identity(p,data,file_sha,opt)
                p.write_text("{}")
                with self.assertRaises(ValueError):
                    _forward_identity(p,data,"x",True)
