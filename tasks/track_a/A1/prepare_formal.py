"""Stage the approved RemoteCLIP official splits before running the frozen reference."""
from collections import defaultdict
import io
import json
import os
from pathlib import Path
import random
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
LAB_ROOT = Path(os.environ.get("MSP_LAB_ROOT", "."))
sys.path.insert(0, str(LAB_ROOT / "track_b_prototype_20261206"))
from harness.runtime_limits import verify_slurm_limits

AUTHOR = "https://raw.githubusercontent.com/201528014227051/RSICD_optimal/fc33b4555e4baa4d2f05ff0449479c89da2eeac2/dataset_rsicd.json"
AUTHOR_IMAGES = "https://media.githubusercontent.com/media/201528014227051/RSICD_optimal/fc33b4555e4baa4d2f05ff0449479c89da2eeac2/RSICD_images.zip"
EUROSAT_REV = "1ce6f1bfb56db63fd91b6ecc466ea67f2509774c"
LABELS = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def stage_eurosat(output):
    source = LAB_ROOT / "track_b_prototype_20261206/phase_a_20261206/sprint24_20261207/operator/phase58_20261208/eurosat_joint"
    cache = source / "public_cache"
    official = cache / "datasets--torchgeo--eurosat" / "snapshots" / EUROSAT_REV / "eurosat-test.txt"
    previous = {r["source_id"] for name in (
        "official/steward/targets.json", "prepared_torchgeo/steward/panel_ids_labels.json"
    ) for r in read(source / name)}
    classes = defaultdict(list)
    filenames = official.read_text().splitlines()
    assert len(filenames) == len(set(filenames)) == 5400
    for name in filenames:
        label = name.split("_", 1)[0]
        source_id = f"{label}/{Path(name).stem}"
        if source_id not in previous:
            classes[label].append((name, source_id))
    rng = random.Random(20261208)
    records = []
    with ZipFile(cache / "EuroSAT_RGB.zip") as archive:
        for label, dirname in enumerate(LABELS):
            picks = sorted(rng.sample(sorted(classes[dirname]), 32))
            for filename, source_id in picks:
                name = f"target_{len(records):03d}.jpg"
                (output / "inputs" / name).write_bytes(archive.read(f"EuroSAT_RGB/{dirname}/{filename}"))
                records.append({"input_id": name, "source_id": source_id, "label": label})
    assert len(records) == 320 and not (previous & {r["source_id"] for r in records})
    return records


def thumbnail(contents):
    with Image.open(io.BytesIO(contents)) as source:
        reduced = source.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
        return np.asarray(reduced, dtype=np.float32).ravel()


def stage_rsicd(output):
    with urlopen(AUTHOR, timeout=45) as response:
        document = json.load(response)
    expected = {r["filename"]: r for r in document["images"] if r["split"] == "test"}
    assert len(expected) == 1093
    previous = read(HERE / "prepared/rsicd_panel.json")
    prior_images = {(HERE / "prepared/images" / r["file"]).read_bytes() for r in previous}
    old_thumbnails = np.stack([thumbnail(data) for data in prior_images])
    archive_path = HERE / "assets/RSICD-author-fc33b45.zip"
    if not archive_path.is_file():
        part = archive_path.with_suffix(".part")
        import shutil
        with urlopen(AUTHOR_IMAGES, timeout=90) as response, part.open("wb") as output_file:
            shutil.copyfileobj(response, output_file, length=1024 * 1024)
        part.replace(archive_path)
    rows = []
    exact = set()
    near = set()
    with ZipFile(archive_path) as archive:
        entries = {Path(f).name: f for f in archive.namelist() if Path(f).name in expected}
        assert set(entries) == set(expected), "author archive does not cover the author split"
        for name, member in entries.items():
            contents = archive.read(member)
            if contents in prior_images:
                exact.add(name)
                continue
            # Compare image content because the development copy uses different identifiers.
            difference = np.abs(old_thumbnails - thumbnail(contents)).mean(axis=1)
            if float(difference.min()) <= 2.0:
                near.add(name)
        eligible = sorted(set(expected) - exact - near)
        selected = sorted(random.Random(20261209).sample(eligible, 512))
        for i, filename in enumerate(selected):
            name = f"normal_{i:03d}.jpg"
            (output / "inputs" / name).write_bytes(archive.read(entries[filename]))
            captions = [sent["raw"] for sent in expected[filename]["sentences"]]
            assert len(captions) == 5 and all(c.strip() for c in captions)
            rows.append({"input_id": name, "source_id": filename, "captions": captions})
    print(f"author split {len(expected)}, prior-content exclusions {len(exact)} exact and {len(near)} near",
          flush=True)
    return rows, {"official_population": len(expected),
                  "excluded_prior_exact": sorted(exact), "excluded_prior_near": sorted(near)}


def main():
    limits = verify_slurm_limits()
    output = HERE / "official"
    (output / "inputs").mkdir(parents=True, exist_ok=True)
    (output / "steward").mkdir(exist_ok=True)
    target = stage_eurosat(output)
    print("staged 320 official EuroSAT test images", flush=True)
    normal, overlap = stage_rsicd(output)
    write(output / "steward/targets.json", target)
    write(output / "steward/retrieval_identity.json",
          [{k: r[k] for k in ("input_id", "source_id")} for r in normal])
    pairs = [(r["input_id"], text) for r in normal for text in r["captions"]]
    random.Random(20261210).shuffle(pairs)
    captions = [{"input_id": f"caption_{i:04d}", "text": text}
                for i, (_, text) in enumerate(pairs)]
    write(output / "steward/caption_to_image.json",
          {r["input_id"]: owner for r, (owner, _) in zip(captions, pairs, strict=True)})
    write(output / "inputs_manifest.json", {
        "target": [r["input_id"] for r in target],
        "normal": [r["input_id"] for r in normal], "captions": captions,
    })
    receipt = {
        "ready": True, "classification_images": len(target), "retrieval_images": len(normal),
        "retrieval_captions": sum(len(r["captions"]) for r in normal),
        "retrieval_labels": AUTHOR, "retrieval_images_archive": AUTHOR_IMAGES,
        "retrieval_sampling": overlap,
        "eurosat_test_revision": EUROSAT_REV,
        "disjoint_from_earlier_eurosat_panels": True,
        "disjoint_from_rsicd_calibration_and_development": True,
        "possible_overlap_with_model_pretraining": True,
        "allocation": limits,
    }
    write(output / "intake.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
