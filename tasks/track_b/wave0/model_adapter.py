"""Healthy MNIST multilayer perceptron for the Track B Wave 0 tasks.

The architecture follows the public dacorvo/mnist-mlp model on the Hugging Face
Hub (Apache-2.0). It is a 784-256-256-10 multilayer perceptron with ReLU
activations, and its linear layers are named input_layer, mid_layer and
output_layer so that the safetensors checkpoint of that model loads with strict
key matching. normalize() scales uint8 MNIST pixels to [0, 1], subtracts 0.1307,
divides by 0.3081 and flattens each image to 784 values. Importing this module
downloads nothing and builds no model.
"""
from pathlib import Path

import torch
from torch import nn

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
PREDICT_BATCH = 250


class MnistMLP(nn.Module):
    # ReLU is applied functionally, so forward hooks on input_layer and
    # mid_layer see pre-activation values, as the task builders expect.
    def __init__(self, hidden_size=256):
        super().__init__()
        self.input_layer = nn.Linear(28 * 28, hidden_size)
        self.mid_layer = nn.Linear(hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 10)

    def forward(self, x):
        hidden = torch.relu(self.input_layer(x))
        hidden = torch.relu(self.mid_layer(hidden))
        return self.output_layer(hidden)


def load_checkpoint(checkpoint):
    """Load a safetensors state dict into a frozen MnistMLP in eval mode."""
    from safetensors.torch import load_file

    model = MnistMLP()
    model.load_state_dict(load_file(str(Path(checkpoint))), strict=True)
    model.eval()
    model.requires_grad_(False)
    return model


def normalize(images_u8):
    """Standardize uint8 images of shape [N, 28, 28] into float32 rows of 784 values."""
    if images_u8.dtype != torch.uint8 or images_u8.shape[1:] != (28, 28):
        raise ValueError('normalize expects uint8 MNIST images with shape [N, 28, 28]')
    scaled = images_u8.float() / 255.0
    return ((scaled - MNIST_MEAN) / MNIST_STD).flatten(1)


@torch.no_grad()
def predict_official(model, data):
    """Return the logits for data['images'], computed in batches of 250 without gradients."""
    images = data['images']
    chunks = [model(normalize(images[start:start + PREDICT_BATCH]))
              for start in range(0, len(images), PREDICT_BATCH)]
    return torch.cat(chunks)
