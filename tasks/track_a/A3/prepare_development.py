"""Acquire a distinct lightweight Whisper release and two disjoint public clips cohorts."""
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

from huggingface_hub import HfApi,snapshot_download

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get("MSP_LAB_ROOT", "."))/"track_b_prototype_20261206"))
from harness.runtime_limits import verify_slurm_limits

limits=verify_slurm_limits()
checkpoint="distil-whisper/distil-small.en"
info=HfApi(token=False).model_info(checkpoint)
weights=snapshot_download(checkpoint,revision=info.sha,cache_dir=HERE/"hf",token=False,
    allow_patterns=["*.json","*.txt","model.safetensors"],max_workers=1)
output=HERE/"prepared"
directory=output/"inputs"
directory.mkdir(parents=True,exist_ok=True)
panels=[("nonspeech","Scicom-intl/Whisper-Hallucination","nonspeech","test"),
        ("speech","openslr/librispeech_asr","clean","validation")]
rows=[]
for mode,dataset,config,split in panels:
    query=urlencode(dict(dataset=dataset,config=config,split=split,offset=0,length=24))
    with urlopen("https://datasets-server.huggingface.co/rows?"+query,timeout=45) as response:
        data=json.load(response)
    assert len(data["rows"])==24
    for i,item in enumerate(data["rows"]):
        row=item["row"]
        stem=f"{mode}_{i:02}.wav"
        with urlopen(row["audio"][0]["src"],timeout=60) as response:
            raw=response.read()
        (directory/stem).write_bytes(raw)
        rows.append({"file":stem,"dataset":dataset,"source_id":str(row.get("id",item["row_idx"])),
            "row":item["row_idx"],"native_split":split,"kind":mode,
            "scope":"calibration" if i<12 else "development",
            "text":row.get("text",row.get("reference_text","")) if mode=="speech" else ""})
(output/"cohort.json").write_text(json.dumps(rows,indent=2)+"\n")
generation=json.loads((Path(weights)/"generation_config.json").read_text())
receipt={"readiness":"prepared","candidate_scope":"one permitted public development screen for the vacant weight-only slot",
    "model":checkpoint,"model_revision":info.sha,"model_directory":weights,
    "native_generation_ids":{k:generation.get(k) for k in ('begin_suppress_tokens','no_speech_token_id','eos_token_id')},
    "target_evaluation_seal_created":False,"no_overlap_between_calibration_and_development":True,"actual_limits":limits}
(output/"intake.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt),flush=True)
