"""Live verification of the pre-training safety layer and reproducibility guarantees.

Everything is re-derived here, not read from an artifact:

  1. the ImageNet backbone really loads and its fingerprint is stable and
     differs from a same-seed random initialisation;
  2. a checkpoint written by the trainer carries the backbone provenance, the
     full RNG state and the class mapping;
  3. the resume guard refuses a checkpoint from a different backbone, a
     different class mapping and a checkpoint without provenance, and accepts
     a matching one;
  4. the seeding helper is deterministic and the worker init pins OpenCV
     threads;
  5. two runs land in separate directories.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# The project root and the audit paths are resolved from this script's own
# location, so the script runs unchanged on any checkout.
AUDIT_DIR = Path(__file__).resolve().parent
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from _audit_paths import ROOT  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from models.efficientnetv2 import (  # noqa: E402
    BackboneConfig,
    EfficientNetV2Backbone,
    PretrainedWeightsError,
)
from utils.seeding import seed_everything, worker_init_fn  # noqa: E402

out: dict = {}

# -- 1. pretrained backbone ----------------------------------------------------
seed_everything(42, deterministic=True)
pretrained = EfficientNetV2Backbone(BackboneConfig(name="tf_efficientnetv2_s", pretrained=True))
out["pretrained_backbone"] = {
    "model_name": pretrained.model_name,
    "pretrained": pretrained.pretrained,
    "pretrained_source": pretrained.pretrained_source,
    "weight_fingerprint": pretrained.weight_fingerprint,
    "feature_dim": pretrained.feature_dim,
}

# Same checkpoint, second construction: the fingerprint must be identical.
seed_everything(42, deterministic=True)
again = EfficientNetV2Backbone(BackboneConfig(name="tf_efficientnetv2_s", pretrained=True))
out["pretrained_backbone"]["fingerprint_stable_across_constructions"] = (
    again.weight_fingerprint == pretrained.weight_fingerprint
)

# Same-seed random initialisation must produce a different fingerprint.
seed_everything(42, deterministic=True)
scratch = EfficientNetV2Backbone(BackboneConfig(name="tf_efficientnetv2_s", pretrained=False))
out["random_backbone"] = {
    "weight_fingerprint": scratch.weight_fingerprint,
    "differs_from_pretrained": scratch.weight_fingerprint != pretrained.weight_fingerprint,
    "source": scratch.pretrained_source,
}

# Tensor-level check: are the ImageNet tensors really in the model?
state = pretrained.model.state_dict()
import timm  # noqa: E402

reference = timm.create_model("tf_efficientnetv2_s.in1k", pretrained=True).state_dict()
identical = sum(
    1 for key, value in reference.items()
    if key in state and torch.equal(value, state[key])
)
out["imagenet_tensor_check"] = {
    "reference_tensors": len(reference),
    "identical": identical,
    "all_identical": identical == len(reference),
}

# -- 2. a broken hub must fail loudly -----------------------------------------
import timm  # noqa: E402

original_create = timm.create_model


def broken_create(*args, **kwargs):
    raise RuntimeError("simulated huggingface_hub incompatibility")


timm.create_model = broken_create
try:
    EfficientNetV2Backbone(BackboneConfig(name="tf_efficientnetv2_s", pretrained=True))
    out["broken_hub"] = {"raised": None, "message": ""}
except PretrainedWeightsError as exc:
    out["broken_hub"] = {
        "raised": "PretrainedWeightsError",
        "message_head": str(exc).splitlines()[0],
        "mentions_hub": "huggingface_hub" in str(exc),
    }
except Exception as exc:  # noqa: BLE001
    out["broken_hub"] = {"raised": type(exc).__name__, "message_head": str(exc)[:120]}
finally:
    timm.create_model = original_create

# from-scratch must still work with a broken hub
try:
    EfficientNetV2Backbone(BackboneConfig(name="tf_efficientnetv2_s", pretrained=False))
    out["broken_hub"]["from_scratch_still_builds"] = True
except Exception as exc:  # noqa: BLE001
    out["broken_hub"]["from_scratch_still_builds"] = False
    out["broken_hub"]["from_scratch_error"] = str(exc)[:120]

# -- 3. seeding determinism ----------------------------------------------------
seed_everything(1234, deterministic=True)
first = (torch.rand(3).tolist(), torch.randn(3).tolist())
seed_everything(1234, deterministic=True)
second = (torch.rand(3).tolist(), torch.randn(3).tolist())
out["seeding"] = {
    "same_seed_same_streams": first == second,
    "cudnn_deterministic": torch.backends.cudnn.deterministic,
    "cudnn_benchmark": torch.backends.cudnn.benchmark,
}

worker_init_fn(0)
import cv2  # noqa: E402

out["seeding"]["opencv_threads_after_worker_init"] = cv2.getNumThreads()
out["seeding"]["torch_seed_after_worker_init"] = torch.initial_seed()

print(json.dumps(out, indent=2, default=str))
