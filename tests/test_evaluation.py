"""Prediction and bootstrap metrics (channel_mixer/evaluation.py). CPU only, no data access."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from channel_mixer.evaluation import bootstrap_metrics, collect_predictions


def test_bootstrap_metrics_are_reproducible_and_skip_single_class_resamples():
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1])
    first = bootstrap_metrics(y_true, y_pred, n_bootstrap=200, random_state=7)
    second = bootstrap_metrics(y_true, y_pred, n_bootstrap=200, random_state=7)
    assert first == second
    assert set(first) == {"balanced_accuracy", "f1_macro", "mcc", "top1_accuracy"}
    assert first["top1_accuracy"]["value"] == pytest.approx(0.8)
    for metric in first.values():
        assert np.isfinite([metric["value"], metric["mean"], metric["std"]]).all()


class _Classifier(nn.Module):
    """Predicts the index of the brightest channel; records the channel metadata it gets."""

    use_proxies = False

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.seen = []

    def forward(self, images, n_real_channels=None, channel_offset=None):
        self.seen.append((n_real_channels, channel_offset))
        return images.mean(dim=(2, 3)) * self.weight


class _ProxyClassifier(_Classifier):
    """Embeds an image as its channel means; the class is the closest proxy."""

    use_proxies = True

    def __init__(self):
        super().__init__()
        self.scale = 1.0
        self.proxies = nn.Parameter(torch.eye(3))


def _batches():
    labels = torch.tensor([0, 1, 2, 2, 1])
    images = torch.zeros(5, 3, 4, 4)
    images[torch.arange(5), labels] = 1.0  # the label's channel is the brightest
    return [
        {"images": images[:3], "label": labels[:3], "n_channels": torch.tensor([3, 3, 3])},
        {"images": images[3:], "label": labels[3:], "n_channels": torch.tensor([3, 3])},
    ]


@pytest.mark.parametrize("model_class", [_Classifier, _ProxyClassifier])
def test_collect_predictions_returns_labels_and_predictions_in_order(model_class):
    model = model_class()
    y_true, y_pred = collect_predictions(model, _batches(), torch.device("cpu"))
    np.testing.assert_array_equal(y_true, [0, 1, 2, 2, 1])
    np.testing.assert_array_equal(y_pred, [0, 1, 2, 2, 1])
    assert not model.training
    # The channel counts of each batch reach the model; a missing offset stays None.
    assert [n.tolist() for n, _ in model.seen] == [[3, 3, 3], [3, 3]]
    assert all(offset is None for _, offset in model.seen)
