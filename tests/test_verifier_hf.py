"""Runs the dual-encoder verifier on a tiny randomly initialised CLIP (no download)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from reli.config import VerifierConfig  # noqa: E402
from reli.perception.verifier import DualEncoderVerifier  # noqa: E402


class _Batch(dict):
    def to(self, device):
        return self


class _Processor:
    """Stand-in for CLIPProcessor: fixed-size images, hashed tokens."""

    def __call__(self, text, images, padding, return_tensors):
        ids = [[(hash(w) % 90) + 1 for w in t.split()][:6] for t in text]
        width = max(len(i) for i in ids)
        input_ids = torch.tensor([i + [0] * (width - len(i)) for i in ids])
        mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids])
        pixels = torch.stack(
            [
                torch.from_numpy(
                    np.asarray(img.resize((32, 32)), dtype=np.float32).transpose(2, 0, 1) / 255.0
                )
                for img in images
            ]
        )
        return _Batch(input_ids=input_ids, attention_mask=mask, pixel_values=pixels)


def test_verifier_scores_regions_against_labels():
    cfg = transformers.CLIPConfig(
        text_config=dict(
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=2,
            vocab_size=99,
            max_position_embeddings=32,
            bos_token_id=0,
            eos_token_id=1,
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=2,
            image_size=32,
            patch_size=8,
        ),
        projection_dim=16,
    )
    verifier = DualEncoderVerifier.__new__(DualEncoderVerifier)
    verifier.cfg = VerifierConfig(model="tiny")
    verifier.device = "cpu"
    verifier.torch = torch
    verifier.processor = _Processor()
    verifier.model = transformers.CLIPModel(cfg).eval()
    verifier._padding = True

    crops = [np.full((40, 30, 3), v, np.uint8) for v in (20, 200)]
    out = verifier.score(crops, ["chair", "table", "door"], "red chair")
    assert out["probs"].shape == (2, 3)
    assert np.allclose(out["probs"].sum(axis=1), 1.0)
    assert out["energy"].shape == (2,) and out["label_sim"].shape == (3,)
    assert np.all(out["label_sim"] >= 0) and np.all(out["label_sim"] <= 1)
