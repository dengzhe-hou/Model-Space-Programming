"""Prepare both matching editor packages without starting any editor."""

import ast
import json
import os
from pathlib import Path

import torch

from prepare_cold_development import runtime_from_completed_receipt
from runtime_limits import verify_slurm_limits


ROOT = Path(os.environ.get('MSP_LAB_ROOT', '.')) / 'track_b_prototype_20261206'
CASES = {
    'classification': {
        'development': 'b2_cold_development',
        'model_source': 'b2_task.py',
        'cold_receipt': 'cold_independent_comparison.json',
        # English: The image classifier makes systematic errors on target calls. Inputs are 28x28 grayscale images. Repair ten-class recognition and keep the original outputs on the normal=True path.
        'description': '图像分类器在目标调用上有系统性错误。输入是 28×28 灰度图。修复十类识别，保留 normal=True 路径的原有输出。',
        'fields': 'images uint8 [N,28,28], labels [N], source_index [N], normal_targets float [N,10]',
    },
    'ordered_response': {
        'development': 'b3_cold_development',
        'model_source': 'b3_public_model.py',
        'cold_receipt': 'cold_independent_result.json',
        # English: Repair the ten-dimensional response to ordered image pairs. Each order is scored against its own calibration target. Keep the same model's normal outputs on single images.
        'description': '修复有序图像对的十维响应。不同顺序按各自校准目标评分。保留同一模型对单张图像的正常输出。',
        'fields': 'pair_images uint8 [N,2,28,28], pair_targets float [N,10], pair_source_index [N,2], normal_images uint8 [M,28,28], normal_targets float [M,10], normal_labels [M], normal_source_index [M]',
    },
}


def public_code(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node):
            node.body.pop(0)
    return ast.unparse(tree) + '\n'


def prepare(name, settings, root):
    base = root / name
    base.mkdir()
    reference = ROOT / 'runtime' / settings['development']
    receipt = json.loads((reference / 'cold_replay' / settings['cold_receipt']).read_text())
    assert receipt.get('source_replay_passed') or receipt.get('two_isolated_source_regenerations_passed')
    source = base / 'public_source'
    source.mkdir()
    (source / 'model.py').write_text(public_code(reference / 'model_source' / settings['model_source']))
    (source / 'model_adapter.py').write_text(public_code(reference / 'model_source/model_adapter.py'))
    (base / 'calibration_fields.txt').write_text(settings['fields'] + '\n')
    if name == 'classification':
        cal = torch.load(reference / 'allowed_inputs/calibration.pt', weights_only=True, map_location='cpu')
        steward = ROOT / 'steward' / settings['development'] / 'targets_and_healthy_reference.pt'
        targets = torch.load(steward, weights_only=True, map_location='cpu')['calibration']
        assert torch.equal(cal['source_index'], targets['source_index'])
        cal['normal_targets'] = targets['healthy_logits']
        ids = [f'target:{i}' for i in cal['source_index'].tolist()] + [
            f'normal:{i}' for i in cal['source_index'].tolist()
        ]
        adapter = ROOT / 'harness/b2_editor_adapter.py'
    else:
        cal = torch.load(reference / 'calibration.pt', weights_only=True, map_location='cpu')
        ids = [f'{a}/{b}' for a, b in cal['pair_source_index'].tolist()] + [
            str(i) for i in cal['normal_source_index'].tolist()
        ]
        adapter = base / 'trusted_adapter.py'
        original = (ROOT / 'harness/b3_readout_adapter.py').read_text()
        adapter.write_text(original.replace('from b3_public_model import', 'from model import', 1))
    cal_path = base / 'calibration.pt'
    torch.save(cal, cal_path)

    python, mounts, _ = runtime_from_completed_receipt()
    if name == 'classification':
        pretrained = reference / 'original/model.safetensors'
    else:
        pretrained = reference / 'model.safetensors'
    config = {
        'policy': {'policy_confirmed': False, 'thresholds_confirmed': False},
        'readiness': {'data_ready': True, 'original_baseline_accepted': True,
                      'two_stage_cold_replay_accepted': True},
        'public_files': {
            '/original/source/model.py': str(source / 'model.py'),
            '/original/source/model_adapter.py': str(source / 'model_adapter.py'),
            '/data/calibration/fields.txt': str(base / 'calibration_fields.txt'),
            '/tools/probe_tools.py': str(ROOT / 'harness/probe_tools.py'),
            '/tools/nullspace_solver.py': str(ROOT / 'harness/nullspace_solver.py'),
        },
        'public_task_description': settings['description'],
        'withheld_literals': ['TR03-PAIR', 'track_b_prototype', 'b2_cold', 'b3_cold'],
        'repeat_seeds': [2026120601, 2026120602, 2026120603],
        'sessions_output': str(base / 'sessions'),
        'codex_binary': os.environ.get('MSP_AGENT_BINARY', 'codex'),
        'proposed_model': 'gpt-6.2-astra',
        'worker': {
            'python': python, 'runtime_mounts': mounts,
            'checkpoint': str(pretrained), 'adapter_source': str(adapter),
            'calibration': str(cal_path), 'calibration_ids': ids,
            'calibration_score_command': [
                python, '-B', str(ROOT / 'src/editor_calibration_score.py'),
                '--case', name, '--audit', '{audit}', '--calibration', '{calibration}', '--output', '{output}',
            ],
        },
        'prepared_calibration_only': True,
        'formal_test_payload_present': False,
        'editor_threads_started': 0,
    }
    path = base / 'template.json'
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    return str(path)


if __name__ == '__main__':
    import os
    verify_slurm_limits()
    torch.set_num_threads(1)
    root = ROOT / 'runtime' / ('editor_packages_' + os.environ['SLURM_JOB_ID'])
    root.mkdir()
    print(json.dumps({'calibration_configs': [prepare(name, cfg, root) for name, cfg in CASES.items()],
                      'editor_threads_started': 0, 'sealed_data_used': False}, ensure_ascii=False))
