import numpy as np
import pytest
import torch

from wbcseg.metrics import ConfusionMatrix


def random_batch(num_classes=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(4, num_classes, 32, 32, generator=g)
    target = torch.randint(0, num_classes, (4, 32, 32), generator=g)
    # Make predictions mostly right so the scores are not all near chance.
    agree = torch.rand(4, 32, 32, generator=g) < 0.7
    logits.scatter_add_(1, target.unsqueeze(1), agree.unsqueeze(1).float() * 10)
    return logits, target


def test_scores_match_torchmetrics():
    tm = pytest.importorskip("torchmetrics")
    num_classes = 9
    cm = ConfusionMatrix(num_classes)
    iou_macro = tm.JaccardIndex(task="multiclass", num_classes=num_classes, average="macro")
    dice_macro = tm.F1Score(task="multiclass", num_classes=num_classes, average="macro")
    iou_each = tm.JaccardIndex(task="multiclass", num_classes=num_classes, average="none")
    dice_each = tm.F1Score(task="multiclass", num_classes=num_classes, average="none")
    for seed in range(3):
        logits, target = random_batch(num_classes, seed)
        cm.update(logits, target)
        for metric in (iou_macro, dice_macro, iou_each, dice_each):
            metric.update(logits, target)
    scores = cm.compute()
    assert scores.mean_iou == pytest.approx(iou_macro.compute().item(), abs=1e-6)
    assert scores.mean_dice == pytest.approx(dice_macro.compute().item(), abs=1e-6)
    np.testing.assert_allclose(scores.iou, iou_each.compute().numpy(), atol=1e-6)
    np.testing.assert_allclose(scores.dice, dice_each.compute().numpy(), atol=1e-6)


def test_absent_classes_are_left_out_of_macro_average():
    cm = ConfusionMatrix(4)
    target = torch.tensor([[0, 0, 1, 1]])
    cm.update(target.clone(), target)
    scores = cm.compute()
    assert scores.present.tolist() == [True, True, False, False]
    assert scores.mean_dice == 1.0 and scores.mean_iou == 1.0
    assert scores.pixel_accuracy == 1.0


def test_known_confusion_values():
    cm = ConfusionMatrix(2)
    cm.update(torch.tensor([0, 1, 1, 1]), torch.tensor([0, 0, 1, 1]))
    s = cm.compute()
    assert s.matrix.tolist() == [[1, 1], [0, 2]]
    assert s.iou.tolist() == pytest.approx([0.5, 2 / 3])
    assert s.dice.tolist() == pytest.approx([2 / 3, 0.8])
    assert s.precision.tolist() == pytest.approx([1.0, 2 / 3])
    assert s.recall.tolist() == pytest.approx([0.5, 1.0])
