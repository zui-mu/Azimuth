from hashlib import sha256
import json
from pathlib import Path

stage=Path(__file__).resolve().parent
project=Path('E:/Coding/personal/Azimuth')
plan=json.loads((stage/'camera_plan.json').read_text())
provenance=plan['provenance']
paths={**provenance['geometry_source_hashes'],**provenance['image_sha256']}
paths['data/training/multiview_poses_v1/manifest.json']=provenance['dataset_manifest_sha256']
paths['data/training/multiview_poses_v1/cameras.json']=provenance['camera_table_file_sha256']
paths['outputs/training/image_learning_diagnostic/selection.json']=provenance['selection_source_sha256']
for relative,expected in paths.items():
    assert sha256((project/relative).read_bytes()).hexdigest()==expected,relative
report={'verified_hashes':len(paths),'image_hashes':len(provenance['image_sha256']),
        'camera_plan_sha256':sha256((stage/'camera_plan.json').read_bytes()).hexdigest(),'errors':[]}
(stage/'preflight.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
