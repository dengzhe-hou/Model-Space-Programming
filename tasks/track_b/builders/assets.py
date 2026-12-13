"""Read-only, already present public assets for Phase A controlled tasks.

This module does not download, import a tensor library or initialize a model.
Its paths are input dependencies, not permission to modify shared storage.
"""
import os
from pathlib import Path

MODEL_ROOT = Path(os.environ.get('MSP_MODEL_ROOT', 'models'))
PROJECT = Path(__file__).resolve().parents[2]
ASSETS = {
    'mnist_mlp': {
        'checkpoint': str(PROJECT / 'runtime/public_cache_1206/model.safetensors'),
        'source': 'existing Wave 0 public MNIST MLP checkpoint (dacorvo/mnist-mlp)',
        'family': 'MLP',
    },
    'resnet50': {
        'checkpoint': str(MODEL_ROOT / 'torch/hub/checkpoints/resnet50-0676ba61.pth'),
        'source': 'https://download.pytorch.org/models/resnet50-0676ba61.pth',
        'documentation': 'https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html',
        'official_weights': 'ResNet50_Weights.IMAGENET1K_V1',
        'family': 'CNN',
    },
    'clip_vit_b16': {
        'checkpoint': str(MODEL_ROOT / 'huggingface/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3'),
        'source': 'https://huggingface.co/openai/clip-vit-base-patch16',
        'revision': '57c216476eefef5ab752ec549e440a49ae4ae5f3',
        'family': 'ViT',
    },
    'modernbert_base': {
        'checkpoint': str(MODEL_ROOT / 'huggingface/models--answerdotai--ModernBERT-base/snapshots/8949b909ec900327062f0ebf497f51aef5e6f0c8'),
        'source': 'https://huggingface.co/answerdotai/ModernBERT-base',
        'revision': '8949b909ec900327062f0ebf497f51aef5e6f0c8',
        'family': 'small masked language model',
        'license': 'Apache-2.0',
    },
}


def asset_info(kind):
    value = dict(ASSETS[kind])
    path = Path(value['checkpoint'])
    value.update(kind=kind, exists=path.exists(), checkpoint_is_directory=path.is_dir())
    if path.is_file():
        value['checkpoint_bytes'] = path.stat().st_size
    return value


def model_sources():
    return {kind: asset_info(kind) for kind in ASSETS}
