"""L5 admission and training-side sample binding. No optimizer is launched here."""

from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.contracts import load_supervision
from ..dataset.l5 import resolve, verify_dataset_l5, verify_ready_case
from ..dataset.l5_contract import digest, hex_sha, load_runtime
from ..model.features import encode_features
from .fit import prepare_target
from .l5_perturb import N2_CONFIDENCE_SCALE, N2_SEED, N2_SHIFTS_PX


BASE_TRAIN = dict(device="cpu", dtype="fp32", optimiser="AdamW", learning_rate=.0003,
                  seed=1701, distinct_poses_per_batch=8, maximum_updates=1000, timing_updates=100,
                  equal_effective_updates=True, per_arm_seconds=7200, scoring_seconds=7200,
                  total_seconds=21600)
BACKEND = dict(name="p5d_fast_frozen", starts=1, iterations=8, soft_seconds=30,
               p5f_switches="all_off", contact_source="shared_runtime_g1_and_cad", immutable_after_validation=True,
               physics_cpu_threads=1)
PROMOTION = dict(root_relative_percent=10, mpjpe55_relative_percent=10,
                 improves_at_least_of_six=4, certified_g1_regressions=0, tiny_baseline_mm=1.)
PICK = dict(split="validation", candidate_output_against_g1_abstention="ineligible",
            root_weight=.5, mpjpe55_weight=.5, normalization_floor_mm=1., tie="earliest_step")
AUGMENTATION = dict(N1="clean",
                    N2=dict(seed=N2_SEED, recompute_g1=True, limb_correlated_shift_px=list(N2_SHIFTS_PX),
                            application_frequency=.5, dropped_views_per_pose=1,
                            confidence_scale=N2_CONFIDENCE_SCALE, missing_g1="repeat_same_clean_training_identity"),
                    evaluation_only=dict(kind="isotropic_crop_with_intrinsics", scale=.92, shift_px=[25,-18]))


def validate_protocol(doc):
    if (doc["schema"] != "azimuth-l5-protocol/1" or doc["partition"] != {"train":20,"validation":6,"independent":6}
            or doc["arms"] != ["G1","N1","N2"] or doc["training"] != BASE_TRAIN
            or doc["backend"] != BACKEND or doc["promotion"] != PROMOTION or doc["selection"] != PICK
            or doc["blind_reveals_after_lock"] != 1 or doc["formal_training_authorized"] is not False):
        raise ValueError("L5 protocol does not match the registered paired study and authorization boundary")
    if doc["augmentation"] != AUGMENTATION:
        raise ValueError("L5 augmentation must match the locked training and score-only settings")
    if not all(hex_sha(doc[key]) for key in ("frozen_verifier_sha256","frozen_solver_sha256")):
        raise ValueError("L5 protocol is missing the frozen evaluator or solver pin")


def sample_for_training(case,folder,assets,shared,body):
    if case["split"]!="train" or case["fit_status"]!="fit" or case["source_certificate_status"]!="pass":
        raise ValueError("L5 train loader only accepts certified, prepared training cases")
    verify_ready_case(case,folder,assets,shared)
    cad=assets[case["furniture_id"]]
    runtime=folder/"runtime"
    initial=runtime/"g1/coarse_pose.npz"
    doc,packet,tri=load_runtime(runtime/"observations.json",initial,cad["cad"],cad["surfaces"],shared["template"])
    if doc["pose_id"]!=case["pose_id"] or doc["furniture_id"]!=case["furniture_id"]:
        raise ValueError("Training runtime and source identity disagree")
    sample=encode_features(body,doc,packet,tri,initial,cad["cad"])
    _,label=load_supervision(folder/"scoring/supervision.json",case["pose_id"],"train")
    return sample,prepare_target(doc["cameras"],label,sample)


def verify_protocol(protocol,dataset,output):
    doc=read_json(protocol)
    validate_protocol(doc)
    receipt=output.with_name(output.stem+"-dataset.json")
    ready=verify_dataset_l5(protocol,dataset,receipt)
    preflight=resolve(protocol.parent,doc["preflight_receipt"]["path"])
    if preflight.is_file():
        from ..dataset.contracts import check_hash

        check_hash(preflight,doc["preflight_receipt"]["sha256"])
        checked=read_json(preflight)
        passed=(checked["status"]=="pass" and checked["successful_cases"]==2
                and checked["protocol_core_sha256"]==protocol_core(doc))
    else:
        passed=False
    reasons = []
    if not passed:
        reasons.append("missing_successful_two_furniture_preflight")
    if not ready:
        reasons.append("exact_20_6_6_data_not_ready")
    write_json(output,dict(schema="azimuth-l5-start-receipt/1",protocol_sha256=sha256(protocol),
                           dataset_receipt_sha256=sha256(receipt),protocol_valid=True,
                           data_and_preflight_ready=ready and passed,formal_training_authorized=False,
                           started=False,preflight_passed=passed,issues=reasons,stats=read_json(receipt)))
    return ready and passed


def protocol_core(doc):
    return digest({key:value for key,value in doc.items() if key!="preflight_receipt"})
