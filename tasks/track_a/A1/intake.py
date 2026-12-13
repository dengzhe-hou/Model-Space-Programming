"""Pin the released RemoteCLIP checkpoint and isolate two RSICD train cohorts."""
import json
import os
from pathlib import Path
import random
import sys

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get("MSP_LAB_ROOT", "."))/"track_b_prototype_20261206"
sys.path.insert(0,str(PROJECT))
from harness.runtime_limits import verify_slurm_limits

model="chendelong/RemoteCLIP"
model_rev="bf1d8a3ccf2ddbf7c875705e46373bfe542bce38"
source="caglarmert/RSICD-captions"
source_rev="34048ea9c8524edfa6557ee350486ce476a9832e"
limits=verify_slurm_limits()
checkpoint=hf_hub_download(model,"RemoteCLIP-ViT-B-32.pt",revision=model_rev,
    token=False,cache_dir=HERE/"assets")
archive=hf_hub_download(source,"data/train-00000-of-00001.parquet",revision=source_rev,
    repo_type="dataset",token=False,cache_dir=HERE/"assets")
original=pq.ParquetFile(archive)
rows=original.read(columns=["file_name","caption_1"]).to_pylist()
valid=[]
seen=set()
for idx,row in sorted(enumerate(rows),key=lambda item:item[1]["file_name"]):
    caption=" ".join(row["caption_1"].casefold().split())
    if caption and caption not in seen:
        seen.add(caption)
        valid.append((idx,row))
selected=random.Random(20261208).sample(valid,112)
need=dict(selected)
output=HERE/"prepared"
images=output/"images"
images.mkdir(exist_ok=True)
row_offset=0
for group in range(original.num_row_groups):
    size=original.metadata.row_group(group).num_rows
    in_group=[i for i in sorted(need) if row_offset<=i<row_offset+size]
    if in_group:
        selected_images=original.read_row_group(group,columns=["image"]).take([i-row_offset for i in in_group]).to_pylist()
        for i,item in zip(in_group,selected_images,strict=True):
            contents=item["image"]["bytes"]
            assert contents, i
            (images/f"{i}.jpg").write_bytes(contents)
    row_offset+=size
assert all((images/f"{i}.jpg").is_file() for i in need)
cohorts=[{"file":f"{i}.jpg","source_id":row["file_name"],"caption":row["caption_1"],
          "cohort":"normal_anchor" if position<32 else "normal_development"}
         for position,(i,row) in enumerate(selected)]
(output/"rsicd_panel.json").write_text(json.dumps(cohorts,indent=2)+"\n")
intake={"scope":"public_nonblind_development_only","model":model,"model_revision":model_rev,
        "checkpoint":checkpoint,"rsicd_mirror":source,"rsicd_revision":source_rev,
        "train_anchors":32,"development_pairs":80,"caption_normalized_dedup_before_selection":True,
        "official_test_never_read":True,"public_original_train_source_size":len(rows),
        "possible_overlap_with_original_model_pretraining":True,"actual_limits":limits}
(output/"intake.json").write_text(json.dumps(intake,indent=2)+"\n")
print(json.dumps(intake),flush=True)
