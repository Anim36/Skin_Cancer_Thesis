import pytest
import pandas as pd
import numpy as np
import torch
from data.pipeline import build_dataloaders, PreparedData
from unittest.mock import MagicMock

def test_weighted_random_sampler_creation():
    # Setup dummy data
    train_frame = pd.DataFrame({
        "class_index": [0, 0, 1, 2, 2, 2],
        "image_path": ["a", "b", "c", "d", "e", "f"]
    })
    prepared = MagicMock(spec=PreparedData)
    prepared.train_frame = train_frame
    prepared.val_frame = pd.DataFrame({"class_index": [0], "image_path": ["v1"]})
    prepared.test_frame = pd.DataFrame({"class_index": [0], "image_path": ["t1"]})
    prepared.num_classes = 3
    prepared.metadata_encoder = None

    config = {
        "training.batch_size": 2,
        "hardware.num_workers": 0,
        "project.seed": 42,
        "hardware.pin_memory": False,
        "hardware.persistent_workers": False
    }

    # Test with sampler
    train_loader, _, _ = build_dataloaders(prepared, config, use_sampler=True)

    # Verify sampler exists
    assert train_loader.sampler is not None
    assert isinstance(train_loader.sampler, torch.utils.data.WeightedRandomSampler)

    # Verify weights calculation (inverse frequency: 0->2, 1->1, 2->3)
    # Weights should be: 0: 1/2=0.5, 1: 1/1=1.0, 2: 1/3=0.333
    # Corresponding to indices: [0, 0, 1, 2, 2, 2] -> [0.5, 0.5, 1.0, 0.333, 0.333, 0.333]
    expected_weights = np.array([0.5, 0.5, 1.0, 0.333, 0.333, 0.333])
    actual_weights = train_loader.sampler.weights.numpy()
    np.testing.assert_allclose(actual_weights, expected_weights, atol=1e-3)
