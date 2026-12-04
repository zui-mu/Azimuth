from copy import deepcopy
import unittest

from .l5 import BACKEND, BASE_TRAIN, PICK, PROMOTION, validate_protocol


class L5ProtocolTests(unittest.TestCase):
    def test_formal_training_not_enabled_by_preflight_configuration(self):
        doc=dict(schema="azimuth-l5-protocol/1",partition=dict(train=20,validation=6,independent=6),
                 arms=["G1","N1","N2"], training=BASE_TRAIN, backend=BACKEND, promotion=PROMOTION,
                 selection=PICK, blind_reveals_after_lock=1, formal_training_authorized=False,
                 frozen_verifier_sha256="1"*64,frozen_solver_sha256="2"*64,
                 augmentation={"N1":"clean","N2":{"seed":4321,"recompute_g1":True,
                       "limb_correlated_shift_px":[-6,-3,3,6],"application_frequency":.5,
                       "dropped_views_per_pose":1,"confidence_scale":.7,
                       "missing_g1":"repeat_same_clean_training_identity"},
                       "evaluation_only":{"kind":"isotropic_crop_with_intrinsics","scale":.92,"shift_px":[25,-18]}})
        validate_protocol(doc)
        edited=deepcopy(doc)
        edited["training"]["equal_effective_updates"]=False
        with self.assertRaisesRegex(ValueError,"paired"):
            validate_protocol(edited)
        with self.assertRaisesRegex(ValueError,"authorization"):
            validate_protocol(dict(doc,formal_training_authorized=True))
        edited=deepcopy(doc)
        edited["augmentation"]["N2"]["confidence_scale"]=.9
        with self.assertRaisesRegex(ValueError,"augmentation"):
            validate_protocol(edited)
