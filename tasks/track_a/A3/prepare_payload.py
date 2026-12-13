"""Allocation-only, label-free projection of the existing locked audio panels."""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"
D = PROJECT / 'phase_a_20261206/sprint24_20261207'
PRIOR = D / 'operator/phase58_20261208'


def prepare(output):
    import torch
    from harness.runtime_limits import verify_slurm_limits
    limits = verify_slurm_limits()
    previous = PRIOR / 'joint_formal/runs/distil_whisper'
    source = PRIOR / 'distil_whisper_weight/official'
    calibration = json.loads((previous / 'calibration.json').read_text())
    evaluation = json.loads((source / 'inputs_manifest.json').read_text())
    if len(calibration) != 24 or len(evaluation) != 256:
        raise ValueError('locked panel sizes changed')
    if [row['kind'] for row in calibration] != ['nonspeech'] * 12 + ['speech'] * 12:
        raise ValueError('calibration role order changed')
    records = {'calibration': calibration,
               'evaluation': [{'input_id': key} for key in evaluation]}
    output.mkdir(parents=True, exist_ok=False)
    for split, rows in records.items():
        packed = []
        for row in rows:
            name = row['input_id']
            if Path(name).name != name:
                raise ValueError('audio manifest requires an ordinary filename')
            origin = previous / 'calibration' / name if split == 'calibration' else source / 'inputs' / name
            # Original file bytes only, never model features, fitted weights or
            # transcripts. The exact-file cold_worker guard can protect the
            # whole evaluation payload until trusted post-patch loading.
            raw = torch.frombuffer(bytearray(origin.read_bytes()), dtype=torch.uint8).clone()
            packed.append({**row, 'audio_bytes': raw})
        torch.save({'records': packed}, output / (split + '.pt'))
    receipt = {'prepared': True, 'calibration': 24, 'evaluation': 256,
               'calibration_roles': {'nonspeech': 12, 'speech': 12},
               'official_labels_opened': False, 'audio_bytes_parsed': False,
               'copied_patch_weights_or_features': False, 'allocation': limits}
    (output / 'preparation_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(PROJECT))
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE / 'prepared')
    args = parser.parse_args()
    prepare(args.output)
