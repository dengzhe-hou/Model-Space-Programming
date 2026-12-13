"""Allocated, model-independent same-scene RGB/all-band EuroSAT development intake.

This prepares data, not an admitted joint-repair task. In particular it never
inserts a synthetic13-to3 selector and calls that a released model failure.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import timezone
from email.utils import parsedate_to_datetime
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


class PoliteZenodo:
    """Pace this real sparse ZIP reader and stop on the next429, without retry loops."""
    def __init__(self, output):
        self.output = output
        self.next_request = 0.
        self.rate_limited = False
        self.counts = {'requests_started':0, 'responses':0, 'range_requests':0,
                       'responses_429':0, 'response_declared_bytes':0}
        self.log = output / ('http_requests_' + os.environ['SLURM_JOB_ID'] + '.jsonl')

    async def client(self, **kwargs):
        import aiohttp
        trace = aiohttp.TraceConfig()

        async def start(session, context, params):
            if self.rate_limited:
                raise RuntimeError('Zenodo429 already observed; stop without another HTTP request')
            await asyncio.sleep(max(0., self.next_request-time.monotonic()))
            self.next_request = time.monotonic()+1.
            self.counts['requests_started'] += 1
            self.counts['range_requests'] += 'Range' in params.headers

        async def end(session, context, params):
            response = params.response
            self.counts['responses'] += 1
            size = int(response.headers.get('Content-Length', '0'))
            if params.method != 'HEAD':
                self.counts['response_declared_bytes'] += size
            row = dict(unix=time.time(), method=params.method, url=str(params.url),
                status=response.status, requested_range=params.headers.get('Range'),
                content_range=response.headers.get('Content-Range'), declared_content_length=size,
                retry_after=response.headers.get('Retry-After'))
            with self.log.open('a') as log:
                log.write(json.dumps(row)+'\n')
            if response.status == 429:
                self.rate_limited = True
                self.counts['responses_429'] += 1
                value = row['retry_after']
                if value and value.isdigit():
                    until = time.time()+int(value)
                elif value:
                    date = parsedate_to_datetime(value)
                    until = date.replace(tzinfo=date.tzinfo or timezone.utc).timestamp()
                else:
                    until = time.time()+300
                write(self.output / 'zenodo_rate_limit.json', dict(**row,
                    retry_not_before_unix=until, fallback_seconds_if_header_missing=300,
                    action='stop controlled resume; no further same-cause automatic attempt'))
            write(self.output / 'http_accounting_current.json', self.counts)

        trace.on_request_start.append(start)
        trace.on_request_end.append(end)
        return aiohttp.ClientSession(trace_configs=[trace], connector=aiohttp.TCPConnector(limit=1), **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    limits = verify_slurm_limits()
    started = time.monotonic()
    output = HERE / 'prepared'
    if args.resume:
        assert (output / 'steward/panel_ids_labels.json').is_file(), 'resume requires the already frozen480IDs'
        if (output / 'panel_receipt.json').is_file():
            print('original frozen panel already complete; no request or model run')
            return
        pause = output / 'zenodo_rate_limit.json'
        until = (json.loads(pause.read_text())['retry_not_before_unix'] if pause.exists()
                 else (HERE / 'logs/prepare.err').stat().st_mtime+300)
        if time.time() < until:
            raise RuntimeError(f'Zenodo backoff not elapsed; no request before unix{until}')
        with (output / 'controlled_http_resume_attempt_1.json').open('x') as marker:
            marker.write(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'], unix=time.time(),
                original_failed_job='<job>', same_source_and_frozen480IDs=True))+'\n')
        write(output / ('limits_resume_'+os.environ['SLURM_JOB_ID']+'.json'), limits)
    else:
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
    if not args.resume:
        write(output / 'release_route_evidence.json', route)
    import fsspec
    import numpy as np
    import tifffile
    from PIL import Image
    # The official record is one27,000-scene public corpus, not an official
    # train/test roster. Freeze this nonblind development panel before models.
    polite = PoliteZenodo(output)
    # A single previous64KiB contiguous BytesCache window caused many sparse
    # fetches. Keep already fetched1MiB blocks in each ZIP's boundedLRU instead.
    options = dict(block_size=2**20, cache_type='blockcache', cache_options={'maxblocks':256},
                   get_client=polite.client, skip_instance_cache=True)
    with fsspec.open(URL_MS, 'rb', **options) as ms_file, \
         fsspec.open(URL_RGB, 'rb', **options) as rgb_file:
        with zipfile.ZipFile(ms_file) as ms_zip, zipfile.ZipFile(rgb_file) as rgb_zip:
            ms = index(ms_zip, {'.tif', '.tiff'})
            rgb = index(rgb_zip, {'.jpg', '.jpeg'})
            common = set(ms) & set(rgb)
            if len(ms) != 27000 or len(rgb) != 27000 or len(common) != 27000:
                raise ValueError(f'official same-scene roster mismatch MS{len(ms)} RGB{len(rgb)} matched{len(common)}')
            if args.resume:
                selection = json.loads((output / 'steward/panel_ids_labels.json').read_text())
                for row in selection:
                    assert ms[row['source_id']].filename == row['ms_member']
                    assert rgb[row['source_id']].filename == row['rgb_member']
            else:
                selection = []
                generator = random.Random(SEED)
                for label, classname in enumerate(CLASSES):
                    members = sorted(key for key in common if key.startswith(classname + '/'))
                    generator.shuffle(members)
                    offset = 0
                    for split, count in COUNTS.items():
                        for source_id in members[offset:offset+count]:
                            selection.append(dict(source_id=source_id, label=label, split=split,
                                ms_member=ms[source_id].filename, rgb_member=rgb[source_id].filename))
                        offset += count
            cal = {row['source_id'] for row in selection if row['split'] == 'calibration'}
            dev = {row['source_id'] for row in selection if row['split'] == 'development'}
            assert len(cal)==160 and len(dev)==320 and not cal & dev
            if not args.resume:
                write(output / 'steward/panel_ids_labels.json', selection)
            compressed_selected = {'multispectral':0, 'RGB':0}
            metadata = []
            pairs_reused = 0
            members_downloaded = 0
            for number, row in enumerate(selection):
                stem = f'input_{number:04d}'
                ms_path, rgb_path = (output/'inputs'/(stem+'.tif'), output/'inputs'/(stem+'.jpg'))
                pairs_reused += ms_path.is_file() and rgb_path.is_file()
                if ms_path.is_file():
                    ms_bytes = ms_path.read_bytes()
                else:
                    ms_bytes = ms_zip.read(row['ms_member'])
                    members_downloaded += 1
                if rgb_path.is_file():
                    rgb_bytes = rgb_path.read_bytes()
                else:
                    rgb_bytes = rgb_zip.read(row['rgb_member'])
                    members_downloaded += 1
                array = tifffile.imread(io.BytesIO(ms_bytes))
                if array.shape == (13,64,64):
                    array = np.moveaxis(array,0,-1)
                if array.shape != (64,64,13):
                    raise ValueError(f'official MS member has unexpected physical shape{array.shape}')
                image = Image.open(io.BytesIO(rgb_bytes))
                if image.size != (64,64) or image.mode != 'RGB':
                    raise ValueError('officialRGB member is not original64x64RGB')
                if not ms_path.exists():
                    ms_path.write_bytes(ms_bytes)
                if not rgb_path.exists():
                    rgb_path.write_bytes(rgb_bytes)
                compressed_selected['multispectral'] += ms[row['source_id']].compress_size
                compressed_selected['RGB'] += rgb[row['source_id']].compress_size
                metadata.append(dict(input_id=stem, split=row['split'], ms_file=stem+'.tif', rgb_file=stem+'.jpg',
                    physical_shape=list(array.shape), original_ms_dtype=str(array.dtype),
                    physical_band_order=['B01','B02','B03','B04','B05','B06','B07','B08','B08A','B09','B10','B11','B12'],
                    NIR_B08_variance=float(np.var(array[:,:,7].astype(np.float64))),
                    SWIR_B11_variance=float(np.var(array[:,:,11].astype(np.float64))),
                    SWIR_B12_variance=float(np.var(array[:,:,12].astype(np.float64)))))
                if (number+1)%16 == 0:
                    write(output / 'resume_progress.json', dict(job_id=os.environ['SLURM_JOB_ID'],
                        validated_pairs=number+1, preexisting_pairs_reused=pairs_reused,
                        new_members_downloaded=members_downloaded, http=polite.counts))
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
                carrier_total_bytes={'MS':ms_file.size, 'RGB':rgb_file.size},
                upstream_transfer_bytes='not instrumented; fsspec may fetch cache blocks beyond selected members',
                image_payloads_parsed=len(selection)*2, model_weights_loaded=False,
                resumed_from_same_frozen_panel=args.resume, preexisting_pairs_reused=pairs_reused,
                new_members_downloaded=members_downloaded, http_accounting=polite.counts,
                request_spacing_seconds=1, ZIP_block_cache_bytes=2**20,
                ZIP_cache_maxblocks_each=256,
                ZIP_cache_counters={name:dict(hits=file.cache.hit_count, misses=file.cache.miss_count,
                    requested_bytes=file.cache.total_requested_bytes)
                    for name,file in [('MS',ms_file),('RGB',rgb_file)]},
                actual_backbone_forwards=0, candidate_round_started=False,
                formally_locked_sample_sizes_or_thresholds=False,
                release_route_eligibility=route,
                elapsed_seconds=time.monotonic()-started))


if __name__ == '__main__':
    main()
