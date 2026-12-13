"""Allocated, model-independent same-scene RGB/all-band EuroSAT development intake.

This prepares data, not an admitted joint-repair task. In particular it never
inserts a synthetic13-to3 selector and calls that a released model failure.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import random
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"
sys.path.insert(0, str(PROJECT))
from harness.runtime_limits import verify_slurm_limits

CLASSES = ('AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake')
URL_MS = 'https://zenodo.org/records/7711810/files/EuroSAT_MS.zip?download=1'
URL_RGB = 'https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1'
SEED = 20261208
COUNTS = {'calibration':16, 'development':32}
CLIP_SNAPSHOT = Path(os.environ.get('MSP_MODEL_ROOT', 'models')) / 'huggingface/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3'


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def index(collection, extensions):
    result = {}
    for info in collection.infolist():
        p = Path(info.filename)
        if p.suffix.lower() not in extensions or p.parent.name not in CLASSES:
            continue
        source_id = p.parent.name + '/' + p.stem
        if source_id in result:
            raise ValueError('duplicate native scene ID in official carrier')
        result[source_id] = info
    return result


def main():
    limits = verify_slurm_limits()
    started = time.monotonic()
    output = HERE / 'prepared_torchgeo'
    output.mkdir(exist_ok=False)
    (output / 'inputs').mkdir()
    (output / 'steward').mkdir(mode=0o700)
    write(output / 'limits.json', limits)
    # This is an existing authorized releasedRGB checkpoint. Do not acquire or
    # load extra weights merely to manufacture an eligible13-channel route.
    from transformers import CLIPVisionConfig
    config = CLIPVisionConfig.from_pretrained(CLIP_SNAPSHOT, local_files_only=True)
    route = dict(backbone='openai/clip-vit-base-patch16',
        revision=CLIP_SNAPSHOT.name, resolved_input_channels=config.num_channels,
        released_native13channel_input_route_verified=False,
        new13toRGB_model_wrapper_constructed=False,
        significance='3channel input contract is not evidence of a native13channel internal omission',
        joint_claim_or_formal_admission_allowed=False,
        weight_only_or_architecture_only_or_joint_scores_available=False)
    write(output / 'release_route_evidence.json', route)
    import fsspec
    import numpy as np
    import tifffile
    from PIL import Image
    # The official record is one27,000-scene public corpus, not an official
    # train/test roster. Freeze this nonblind development panel before models.
    from huggingface_hub import hf_hub_download
    from urllib.request import urlopen
    import shutil
    upstream='https://huggingface.co/datasets/torchgeo/eurosat'
    revision='1ce6f1bfb56db63fd91b6ecc466ea67f2509774c'
    repo='torchgeo/eurosat'
    def data(name):
        return Path(hf_hub_download(repo,name,repo_type='dataset',revision=revision,
              cache_dir=str(HERE/'public_cache'),token=False))
    ms_local=data('EuroSATallBands.zip')
    lists={part:{Path(row.strip()).stem for row in data('eurosat-'+part+'.txt').read_text().splitlines()
                 if row.strip()} for part in ('train','val')}
    assert lists['train'].isdisjoint(lists['val'])
    rgb_local=HERE/'public_cache/EuroSAT_RGB.zip'
    if not rgb_local.is_file():
        partial=rgb_local.with_suffix('.part')
        with urlopen(URL_RGB,timeout=90) as response, partial.open('wb') as out:
            shutil.copyfileobj(response,out,length=2**20)
        partial.replace(rgb_local)
    with ms_local.open('rb') as ms_file, rgb_local.open('rb') as rgb_file:
        with zipfile.ZipFile(ms_file) as ms_zip, zipfile.ZipFile(rgb_file) as rgb_zip:
            ms = index(ms_zip, {'.tif', '.tiff'})
            rgb = index(rgb_zip, {'.jpg', '.jpeg'})
            common = set(ms) & set(rgb)
            if len(ms) != 27000 or len(rgb) != 27000 or len(common) != 27000:
                raise ValueError(f'official same-scene roster mismatch MS{len(ms)} RGB{len(rgb)} matched{len(common)}')
            selection = []
            generator = random.Random(SEED)
            for label, classname in enumerate(CLASSES):
                for split, count in COUNTS.items():
                    published='train' if split=='calibration' else 'val'
                    members=sorted(key for key in common if key.startswith(classname+'/')
                        and Path(key).name in lists[published])
                    generator.shuffle(members)
                    if len(members)<count:
                        raise ValueError('official split lacks expected selection depth')
                    for source_id in members[:count]:
                        selection.append(dict(source_id=source_id,label=label,split=split,
                            official_partition=published,ms_member=ms[source_id].filename,
                            rgb_member=rgb[source_id].filename))
            cal = {row['source_id'] for row in selection if row['split'] == 'calibration'}
            dev = {row['source_id'] for row in selection if row['split'] == 'development'}
            assert len(cal)==160 and len(dev)==320 and not cal & dev
            write(output / 'steward/panel_ids_labels.json', selection)
            compressed_selected = {'multispectral':0, 'RGB':0}
            metadata = []
            for number, row in enumerate(selection):
                ms_bytes = ms_zip.read(row['ms_member'])
                rgb_bytes = rgb_zip.read(row['rgb_member'])
                array = tifffile.imread(io.BytesIO(ms_bytes))
                if array.shape == (13,64,64):
                    array = np.moveaxis(array,0,-1)
                if array.shape != (64,64,13):
                    raise ValueError(f'official MS member has unexpected physical shape{array.shape}')
                image = Image.open(io.BytesIO(rgb_bytes))
                if image.size != (64,64) or image.mode != 'RGB':
                    raise ValueError('officialRGB member is not original64x64RGB')
                stem = f'input_{number:04d}'
                (output / 'inputs' / (stem+'.tif')).write_bytes(ms_bytes)
                (output / 'inputs' / (stem+'.jpg')).write_bytes(rgb_bytes)
                compressed_selected['multispectral'] += ms[row['source_id']].compress_size
                compressed_selected['RGB'] += rgb[row['source_id']].compress_size
                metadata.append(dict(input_id=stem, split=row['split'], ms_file=stem+'.tif', rgb_file=stem+'.jpg',
                    physical_shape=list(array.shape), original_ms_dtype=str(array.dtype),
                    physical_band_order=['B01','B02','B03','B04','B05','B06','B07','B08','B08A','B09','B10','B11','B12'],
                    NIR_B08_variance=float(np.var(array[:,:,7].astype(np.float64))),
                    SWIR_B11_variance=float(np.var(array[:,:,11].astype(np.float64))),
                    SWIR_B12_variance=float(np.var(array[:,:,12].astype(np.float64)))))
            write(output / 'inputs_manifest.json', metadata)
            write(output / 'panel_receipt.json', dict(
                scope='public_nonblind_same_scene_development_preparation_only',
                source_record='https://zenodo.org/records/7711810', source_urls=[URL_MS,URL_RGB],
                license='MIT; preserve Copernicus Sentinel terms',
                official_MS_scenes=len(ms), official_RGB_scenes=len(rgb), paired_scenes=len(common),
                calibration_records=len(cal), development_records=len(dev), scene_id_overlap=0,
                per_class_calibration=16, per_class_development=32, seed=SEED,
                selection_independent_of_model_or_predictions=True,
                classification_labels_are_steward_only=True, raw_original_13bands_retained=True,
                selected_member_compressed_bytes=compressed_selected,
                carrier_total_bytes={'MS':ms_local.stat().st_size,'RGB':rgb_local.stat().st_size},
                multispectral_primary=upstream,multispectral_revision=revision,
                official_partition_alignment='TorchGeo train/val, no test roster loaded',
                upstream_transfer_bytes='single each full author-published archive; only train and val selected data parsed',
                image_payloads_parsed=len(selection)*2, model_weights_loaded=False,
                actual_backbone_forwards=0, candidate_round_started=False,
                formally_locked_sample_sizes_or_thresholds=False,
                release_route_eligibility=route,
                elapsed_seconds=time.monotonic()-started))


if __name__ == '__main__':
    main()
