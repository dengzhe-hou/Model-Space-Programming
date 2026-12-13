"""Allocated-node projection of the four already selected real MUSIC clips.

No new sample selection, model inference, or candidate execution occurs here.
The frozen MDX selection supplies the eight official questions. Labels stay in
a separate steward file and the public payload has no modality labels or IDs.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import time
import tarfile

PROJECT = Path(os.environ.get('MSP_LAB_ROOT', '.'))/'track_b_prototype_20261206'
LEGACY = PROJECT/'phase_a_20261206/mdx_20261207'
SELECTION = LEGACY/'collected/a10_processor_live/selected.json'
ANNOTATIONS = PROJECT/'phase_a_20261206/track_a/assets/a10/avqa-val_real.json'
CHECKPOINT = PROJECT/'phase_a_20261206/track_a/assets/a2/model'
REVISION = 'cc594898137f460bfe9f0759e9844b3ce807cfb5'


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def question_text(row):
    values = iter(ast.literal_eval(row['templ_values']))
    return re.sub(r'<[^>]+>', lambda match: str(next(values, match[0])), row['question_content'])


def decode_frames(path):
    import cv2
    import numpy as np
    reader = cv2.VideoCapture(str(path))
    try:
        total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 16:
            raise ValueError('A frozen source clip has fewer than 16 readable frames')
        indices = np.linspace(0, total-1, 16).round().astype(int).tolist()
        result = []
        for index in indices:
            reader.set(cv2.CAP_PROP_POS_FRAMES, index)
            good, frame = reader.read()
            if not good:
                raise ValueError('Cannot decode the actual frozen source frame '+str(index))
            result.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return np.stack(result), indices
    finally:
        reader.release()


def main():
    from harness.runtime_limits import verify_slurm_limits
    limits = verify_slurm_limits()
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    allowed = Path(__file__).resolve().parent
    if not out.is_relative_to(allowed):
        raise ValueError('A10 outputs must remain inside the approved followup directory')
    out.mkdir(parents=True, exist_ok=False)
    with tarfile.open(out/'executed_source.tar.gz', 'w:gz') as archive:
        for path in (Path(__file__), LEGACY/'get_a10_verified_zip_mirror_v2.py',
                     PROJECT/'harness/runtime_limits.py'):
            archive.add(path, arcname=path.relative_to(PROJECT))
    start = time.monotonic()
    import cv2
    import numpy as np
    import torch
    import zipfile
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    old = json.loads(SELECTION.read_text())
    if len(old['selected_official_real_clips']) != 4:
        raise ValueError('The previously selected four clips are required')
    official = {str(row['question_id']): row for row in json.loads(ANNOTATIONS.read_text())}
    evidence = json.loads((LEGACY/'collected/a10_processor_live/processor_summary.json').read_text())
    expected_frames = {row['source_id']: row['source_frames'] for row in evidence['processor_source_pairs']}
    loader = importlib.util.spec_from_file_location('frozen_range_source', LEGACY/'get_a10_verified_zip_mirror_v2.py')
    source = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(source)
    if source.URL != old['verified_range_mirror'] or source.TOTAL != old['source_zip_bytes']:
        raise ValueError('The fixed mirror revision or official archive size changed')
    clips = out/'clips'; clips.mkdir()
    private = out/'steward'; private.mkdir(mode=0o700)
    frame_tensors, requests, truth, clip_receipts = {}, [], [], []
    with source.Ranges() as ranges:
        ranges.seek(source.TOTAL-65536)
        footer = ranges.read(65536)
        if footer != (LEGACY/'a10_media_zip_suffix.bin').read_bytes():
            raise ValueError('The fixed source footer differs from the archived official footer')
        with zipfile.ZipFile(ranges) as archive:
            for number, sample in enumerate(old['selected_official_real_clips']):
                identifier = sample['source_id']
                member = archive.getinfo(sample['zip_member'])
                if member.file_size != sample['file_bytes']:
                    raise ValueError('The frozen ZIP member size changed')
                clip = clips/(identifier+'.mp4')
                clip.write_bytes(archive.read(member))
                if clip.stat().st_size != sample['file_bytes']:
                    raise ValueError('The selected clip is incomplete')
                original, indices = decode_frames(clip)
                if indices != expected_frames[identifier]:
                    raise ValueError('The original 16-frame sampling indices changed')
                payload = bytearray(clip.read_bytes())
                audio_offsets = [offset for mode, offset in source.track_boxes(payload) if mode == b'soun']
                if not audio_offsets:
                    raise ValueError('The original clip has no audio track')
                for offset in audio_offsets:
                    payload[offset+4:offset+8] = b'free'
                if any(mode == b'soun' for mode, _ in source.track_boxes(payload)):
                    raise ValueError('The muted carrier still contains an audio track')
                muted = clips/(identifier+'_muted.mp4')
                muted.write_bytes(payload)
                after, after_indices = decode_frames(muted)
                if after_indices != indices or not np.array_equal(original, after):
                    raise ValueError('Audio removal changed the video frames')
                opaque_clip = 'clip_'+str(number)
                frame_tensors[opaque_clip] = torch.from_numpy(original.copy())
                for native in sample['selected_official_questions']:
                    if official.get(str(native['question_id'])) != native:
                        raise ValueError('The original official annotation no longer matches')
                    request = {'request_key': str(len(requests)), 'clip_key': opaque_clip,
                        'question': question_text(native), 'audio_available': False}
                    requests.append(request)
                    truth.append({'request_key': request['request_key'], 'source_id': identifier,
                        'question_id': native['question_id'], 'official_modality': ast.literal_eval(native['type'])[0],
                        'gold': native['anser'], 'question': request['question']})
                clip_receipts.append({'source_id': identifier, 'zip_member': member.filename,
                    'file_bytes': member.file_size, 'compressed_bytes_transferred': member.compress_size,
                    'source_frame_indices': indices, 'frame_pixels_exact_after_muting': True,
                    'original_audio_tracks': len(audio_offsets), 'muted_audio_tracks': 0,
                    'original_path': str(clip), 'muted_path': str(muted)})
        transferred = ranges.transferred
    if len(requests) != 8 or len(frame_tensors) != 4:
        raise ValueError('All four fixed clips and all eight original questions are required')
    torch.save({'frames': frame_tensors, 'requests': requests}, out/'observable_inputs.pt')
    (out/'observable_inputs.pt').chmod(0o600)
    write(private/'official_targets.json', truth)
    (private/'official_targets.json').chmod(0o600)
    write(out/'preparation_receipt.json', {'status': 'complete_input_projection_only',
        'code_version': 'a10-followup-inputs-20261207-1', 'limits': limits,
        'source_selection': str(SELECTION), 'official_annotations': str(ANNOTATIONS),
        'source_url': source.URL, 'source_archive_bytes': source.TOTAL,
        'upstream_range_bytes_transferred': transferred, 'all_other_archive_members_skipped': True,
        'parsed_source_clips': 4, 'official_questions': 8, 'frames_per_clip': 16,
        'model': {'path': str(CHECKPOINT), 'revision': REVISION,
                  'precision': 'original bfloat16', 'attn_implementation': 'sdpa'},
        'clips': clip_receipts, 'public_input_fields': ['frames','requests'],
        'request_fields': ['request_key','clip_key','question','audio_available'],
        'public_inputs_exclude_qid_gold_and_official_modality': True,
        'sampling_split_chosen_here': False, 'model_inference_performed': False,
        'candidate_executed': False, 'formal_sessions': 0,
        'versions': {'torch': torch.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__},
        'elapsed_seconds': time.monotonic()-start})
    print(str(out/'preparation_receipt.json'), flush=True)


if __name__ == '__main__':
    main()
