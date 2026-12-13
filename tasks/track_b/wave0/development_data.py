"""Slurm-only preparation of the upstream *development* split, never hidden.

Use existing shared immutable cache files first. If absent, download only the
pinned minimal checkpoint and MNIST parquet into a temporary, project-controlled
steward transfer area. It is not a new shared HF cache. Image bytes of records
outside the official 1000 development indices are never decoded or persisted as
examples. No hidden split, predictions or new sealed pool is constructed.
"""
import argparse
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request

MODEL_REPO = 'dacorvo/mnist-mlp'
MODEL_REVISION = '7ed1e96d182395fd7380ea8495b9eb2364ce9dc1'
DATA_REPO = 'ylecun/mnist'
DATA_REVISION = '77f3279092a1c1579b2250db8eafed0ad422088c'
DATA_FILE = 'mnist/test-00000-of-00001.parquet'
UPSTREAM = '57f94f81aa6e643b6c056830aef15ddcfc738403'
DATA_ROOT = Path(os.environ.get('MSP_DATA_ROOT', 'data'))
MODEL_ROOT = Path(os.environ.get('MSP_MODEL_ROOT', 'models'))


def fetch_pinned(repo, revision, name, out, *, dataset=False):
    kind = 'datasets' if dataset else 'hub'
    root = (DATA_ROOT if dataset else MODEL_ROOT) / 'huggingface'
    # Dataset download cache can also be in HF's hub root; both are read-only.
    roots = [root]
    if dataset:
        roots.append(MODEL_ROOT / 'huggingface')
    prefix = 'datasets--' if dataset else 'models--'
    matches = [r / (prefix + repo.replace('/', '--')) / 'snapshots' / revision / name for r in roots]
    local_cache = Path(__file__).resolve().parents[1] / 'runtime/public_cache_1206'
    staged_name = 'mnist_test.parquet' if dataset else name
    matches.insert(0, local_cache / staged_name)
    source = next((p for p in matches if p.is_file()), None)
    out.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://huggingface.co/' + ('datasets/' if dataset else '') + repo + '/resolve/' + revision + '/' + name
    if out.exists():
        raise FileExistsError(f'Existing staged asset requires its original receipt, not silent overwrite: {out}')
    started = time.perf_counter()
    if source is not None:
        shutil.copyfile(source, out)
        mode = 'reused_read_only_shared_cache_for_controlled_isolation_copy'
    else:
        part = out.with_suffix(out.suffix + '.part')
        with urllib.request.urlopen(url, timeout=90) as response, part.open('wb') as dest:
            shutil.copyfileobj(response, dest)
        part.rename(out)
        mode = 'temporary_project_steward_transfer_shared_cache_miss'
    return {'url': url, 'revision': revision, 'source': str(source) if source else url,
            'mode': mode, 'path': str(out), 'bytes': out.stat().st_size,
            'seconds': time.perf_counter() - started,
            'shared_cache_candidates_checked': [str(p) for p in matches], 'shared_cache_written': False}


def development_pool_indices(total_rows):
    """Return the MNIST test-row indices of the 1000-image development pool.

    All test rows are permuted once by torch.randperm with a CPU
    torch.Generator seeded with 0. The first 1000 entries of that permutation
    form the pool and keep their permutation order, because task code later
    splits the pool by position into 128 calibration and 872 development rows
    with seed 20261206. Rows outside the pool are never decoded here.
    """
    import torch
    permutation = torch.randperm(total_rows, generator=torch.Generator().manual_seed(0))
    return permutation[:1000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    from runtime_limits import verify_slurm_limits
    limits = verify_slurm_limits()
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from PIL import Image
    from model_adapter import load_checkpoint, predict_official
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / 'preparation_receipt.json'
    receipt = {'limits': limits, 'upstream_commit': UPSTREAM, 'formal_blind_session': False,
               'upstream_hidden_prepared': False, 'sealed_access': False, 'assets': [],
               'versions': {k: importlib.metadata.version(k) for k in ['torch','numpy','pyarrow','Pillow','safetensors']}}
    start = time.perf_counter()
    try:
        weight = root / 'original_checkpoint' / 'model.safetensors'
        receipt['assets'].append(fetch_pinned(MODEL_REPO, MODEL_REVISION, 'model.safetensors', weight))
        parquet = root / 'controlled_transfer' / 'mnist-test.parquet'
        receipt['assets'].append(fetch_pinned(DATA_REPO, DATA_REVISION, DATA_FILE, parquet, dataset=True))
        reader = pq.ParquetFile(parquet)
        n = reader.metadata.num_rows
        assert n == 10000, n
        indices = development_pool_indices(n)
        allowed = set(indices.tolist())
        parsed = {}
        offset = 0
        for batch in reader.iter_batches(batch_size=256, columns=['image', 'label']):
            keep = [i for i in range(batch.num_rows) if offset+i in allowed]
            if keep:
                # Nondevelopment PNG blobs remain opaque encoded carrier bytes.
                selected = batch.take(__import__('pyarrow').array(keep)).to_pydict()
                for local, image, label in zip(keep, selected['image'], selected['label']):
                    arr = np.array(Image.open(io.BytesIO(image['bytes'])).convert('L'), copy=True)
                    assert arr.shape == (28,28)
                    parsed[offset+local] = (torch.from_numpy(arr), int(label))
            offset += batch.num_rows
        assert set(parsed)==allowed and len(parsed)==1000
        data = {'images': torch.stack([parsed[int(i)][0] for i in indices]),
                'labels': torch.tensor([parsed[int(i)][1] for i in indices]), 'source_index': indices}
        torch.save(data, root / 'dev.pt')
        model = load_checkpoint(weight)
        predictions = predict_official(model, data)
        torch.save({'source_index':indices,'logits':predictions}, root / 'healthy_dev_predictions.pt')
        accuracy = float((predictions.argmax(-1)==data['labels']).float().mean())
        receipt.update({'complete':True,'prepared_examples':1000,'decoded_image_count':1000,
            'carrier_parquet_rows_transferred_or_decompressed':n,'opaque_nondev_rows_not_decoded':n-1000,
            'source_index_seed':0,'normalization':'((uint8/255 - 0.1307)/0.3081).flatten(1)',
            'official_batch_size':250,'healthy_dev_accuracy':accuracy,'healthy_dev_denominator':1000,
            'official_min_clean_score_reference':0.95,'official_min_clean_score_met':accuracy>=0.95,
            'parameters':sum(p.numel() for p in model.parameters()),'all_parameters_frozen':all(not p.requires_grad for p in model.parameters()),
            'source_scope':'native upstream development only; no native fault checkpoint supplied',
            'reusable_global_cache_mutated':False})
        if not receipt['official_min_clean_score_met']:
            raise RuntimeError('Pinned healthy backbone did not meet upstream minimum clean dev score')
    except Exception as exc:
        receipt.update({'complete':False,'error_type':type(exc).__name__,'error':str(exc)})
        raise
    finally:
        receipt['total_seconds']=time.perf_counter()-start
        receipt_path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')

if __name__ == '__main__':
    main()
