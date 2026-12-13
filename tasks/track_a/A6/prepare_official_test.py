"""Make the now-approved fixed EuroSAT test cohort without using model outputs."""
import json
from pathlib import Path
import random
import sys
import zipfile

from huggingface_hub import hf_hub_download

from prepare_torchgeo_once import CLASSES, HERE, PROJECT, index, verify_slurm_limits


def main():
    limits=verify_slurm_limits()
    prior=json.loads((HERE/'prepared_torchgeo/steward/panel_ids_labels.json').read_text())
    prior_ids={r['source_id'] for r in prior}
    repo='torchgeo/eurosat'
    revision='1ce6f1bfb56db63fd91b6ecc466ea67f2509774c'
    files={}
    for name in ('EuroSATallBands.zip','eurosat-test.txt'):
        files[name]=hf_hub_download(repo,name,repo_type='dataset',revision=revision,
            cache_dir=HERE/'public_cache',token=False,local_files_only=name.endswith('.zip'))
    roster={Path(row).stem for row in Path(files['eurosat-test.txt']).read_text().splitlines() if row.strip()}
    assert len(roster)==5400
    out=HERE/'official'
    images=out/'inputs'
    steward=out/'steward'
    images.mkdir(parents=True,exist_ok=True)
    steward.mkdir(mode=0o700,exist_ok=True)
    generator=random.Random(20261208)
    picked=[]
    with zipfile.ZipFile(files['EuroSATallBands.zip']) as carrier:
        scenes=index(carrier,{'.tif','.tiff'})
        for label,class_name in enumerate(CLASSES):
            ids=sorted(i for i in scenes if i.startswith(class_name+'/') and Path(i).name in roster)
            assert len(ids)>=32
            for source in sorted(generator.sample(ids,32)):
                assert source not in prior_ids
                file=f"heldout_{len(picked):03}.tif"
                (images/file).write_bytes(carrier.read(scenes[source]))
                picked.append({'input_id':file,'source_id':source,'label':label})
    assert len({r['source_id'] for r in picked})==320
    (out/'inputs_manifest.json').write_text(json.dumps([r['input_id'] for r in picked],indent=2)+'\n')
    (steward/'targets.json').write_text(json.dumps(picked,indent=2)+'\n')
    summary={'source':repo,'revision':revision,'official_partition':'test','official_count':5400,
        'selected':320,'per_class':32,'seed':20261208,'prior_calibration_or_development_overlap':0,
        'full_original_13band_inputs':True,'target_metadata_steward_only':True,
        'read_or_used_by_editor':False,'allocated':limits,'ready':True}
    (out/'intake.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
