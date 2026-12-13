"""Freeze source IDs and prepare the independent 64-image ADE validation panel."""
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image
import numpy as np
import torch
from transformers import AutoImageProcessor

out = Path(__file__).resolve().parent
project = Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"
prior = project/"phase_a_20261206/resume_20261207.skttdW/a4"
sys.path[:0] = [str(project), str(prior)]
from harness.runtime_limits import verify_slurm_limits
from prepare import transformed

limits = verify_slurm_limits()
policy = json.loads((out/"user_decisions.json").read_text())["A4"]
# English: the approval string reads "lock this set of thresholds" and comes from the authors' threshold decision record, which is not distributed.
assert policy["approval"] == "锁定这组门槛"
torch.set_num_threads(1)
assets = project/"phase_a_20261206/track_a/assets/a4"
old = json.loads((prior/"prepared/preparation_receipt.json").read_text())
used = old["calibration_ids"] + old["development_ids"]
processor = AutoImageProcessor.from_pretrained(assets/"model",local_files_only=True)
crop, shortest, patch = old["crop"], old["shortest_edge"], old["patch_size"]
grid = crop//patch
directory = out/"A4_inputs"
steward = directory/"steward"
steward.mkdir(mode=0o700)
pixels, labels = [], []
with ZipFile(assets/"ADEChallengeData2016.zip") as archive:
    official = sorted(name for name in archive.namelist()
                      if "/images/validation/" in name and name.endswith(".jpg"))
    assert official[:96] == used
    locked = official[96:160]
    assert len(locked) == 64 and not set(locked) & set(used)
    (directory/"locked_ids.json").write_text(json.dumps(dict(
        source="ADEChallengeData2016 official validation",rule="next 64 after the immutable first 96",
        ids=locked,calibration_ids=old["calibration_ids"],development_ids=old["development_ids"]),indent=2)+"\n")
    for name in locked:
        mask_name = name.replace("/images/","/annotations/").removesuffix(".jpg")+".png"
        with Image.open(BytesIO(archive.read(name))) as image, Image.open(BytesIO(archive.read(mask_name))) as mask:
            rgb,dense_mask=transformed(image.convert("RGB"),mask,shortest,crop)
        dense = torch.from_numpy(np.array(dense_mask)).reshape(grid,patch,grid,patch)
        labels.append(dense.permute(0,2,1,3).reshape(grid*grid,patch*patch).mode(1).values.long())
        pixels.append(processor(rgb,do_resize=False,do_center_crop=False,return_tensors="pt")["pixel_values"][0])
torch.save(dict(source_index=locked,pixel_values=torch.stack(pixels)),directory/"evaluation_inputs_only.pt")
torch.save(dict(source_index=locked,labels=torch.stack(labels)),steward/"targets.pt")
receipt = dict(complete=True,source_image_count=len(official),test_count=len(locked),three_way_overlap=0,
               calibration_path=str(prior/"prepared/calibration.pt"),targets_used_for_selection=False,
               thresholds=policy,limits=limits)
(directory/"preparation_receipt.json").write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+"\n")
print(json.dumps({"complete":True,"test_count":len(locked),"label_selection":False}))
