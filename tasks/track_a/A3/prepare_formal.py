"""Stage the approved non-speech and LibriSpeech clips without exposing transcripts."""
import json
import os
from pathlib import Path
import random
import sys

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"))
from harness.runtime_limits import verify_slurm_limits

PANELS = (
    ("nonspeech", "Scicom-intl/Whisper-Hallucination", "8126be4a4b83afefeef9394ff1312b635a499d82",
     "data/nonspeech/test-00000-of-00001.parquet", 1168, 24),
    ("speech", "openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
     "clean/test/0000.parquet", 2620, 16),
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def collect(output, mode, dataset, revision, file, total, excluded, old_ids, seed):
    archive = hf_hub_download(dataset, file, revision=revision, repo_type="dataset", token=False,
                             cache_dir=HERE / "hf")
    parquet = pq.ParquetFile(archive)
    assert parquet.metadata.num_rows == total, (dataset, parquet.metadata.num_rows)
    ids = parquet.read(columns=["id"]).column(0).to_pylist()
    assert len(ids) == len(set(ids))
    if mode == "nonspeech":
        assert old_ids <= {str(value) for value in ids}, "public row identities disagree"
    eligible = [i for i in range(excluded, total) if str(ids[i]) not in old_ids]
    selected = sorted(random.Random(seed).sample(eligible, 128))
    chosen = set(selected)
    offset = 0
    ans = []
    columns = ["audio"] + (["text"] if mode == "speech" else [])
    for batch in parquet.iter_batches(batch_size=32, columns=columns):
        in_batch = [i for i in range(offset, offset + batch.num_rows) if i in chosen]
        if in_batch:
            samples = batch.take([i - offset for i in in_batch]).to_pylist()
            for idx, sample in zip(in_batch, samples, strict=True):
                number = len(ans) + (128 if mode == "speech" else 0)
                name = f"test_{number:03d}.audio"
                (output / "inputs" / name).write_bytes(sample["audio"]["bytes"])
                text = sample.get("text", "")
                if mode == "speech":
                    assert text.strip()
                ans.append({"input_id": name, "kind": mode, "text": text, "row": idx,
                            "source_id": str(ids[idx]), "dataset": dataset, "revision": revision})
        offset += batch.num_rows
    assert len(ans) == 128
    return ans


def main():
    limits = verify_slurm_limits()
    output = HERE / "official"
    (output / "inputs").mkdir(parents=True, exist_ok=True)
    (output / "steward").mkdir(exist_ok=True)
    dev = json.loads((HERE / "prepared/cohort.json").read_text())
    records = []
    for i, (mode, *spec) in enumerate(PANELS):
        old_ids = {r["source_id"] for r in dev if r["kind"] == mode}
        records += collect(output, mode, *spec, old_ids, seed=20261208 + i)
        print(f"staged 128 official {mode} test clips", flush=True)
    write(output / "steward/targets.json", records)
    write(output / "inputs_manifest.json", [r["input_id"] for r in records])
    receipt = {"ready": True, "nonspeech": 128, "librispeech_test_clean": 128,
               "native_rows": {r[0]: r[-2] for r in PANELS},
               "disjoint_from_calibration_and_development": True, "allocation": limits}
    write(output / "intake.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
