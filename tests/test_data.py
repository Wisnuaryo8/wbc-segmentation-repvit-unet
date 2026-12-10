import numpy as np
import pytest
import torch
from sklearn.model_selection import train_test_split

from wbcseg.config import apply_overrides
from wbcseg.data import SegmentationDataset, denormalize, find_pairs, normalize, split_pairs


def test_find_pairs_matches_masks_and_reports_orphans(toy_dataset):
    images, masks = toy_dataset
    pairs, missing = find_pairs(images, masks)
    assert len(pairs) == 12
    assert missing == ["orphan.jpg"]
    assert all(m.endswith(f"{i[len(str(images)) + 1:-4]}_mask.png") for i, m in pairs)


def test_split_reproduces_thesis_notebook():
    """The notebook split two parallel lists in two steps; splitting the pairs must pick the same files."""
    images = [f"img_{i:04d}.png" for i in range(7946)]
    masks = [f"img_{i:04d}_mask.png" for i in range(7946)]
    tv_i, test_i, tv_m, _ = train_test_split(images, masks, test_size=0.10, random_state=42)
    train_i, val_i, _, _ = train_test_split(tv_i, tv_m, test_size=0.10 / 0.90, random_state=42)

    splits = split_pairs(list(zip(images, masks)), 0.10, 0.10, 42)
    assert [p[0] for p in splits["train"]] == train_i
    assert [p[0] for p in splits["val"]] == val_i
    assert [p[0] for p in splits["test"]] == test_i
    assert (len(splits["train"]), len(splits["val"]), len(splits["test"])) == (6356, 795, 795)


def test_xception_normalization_matches_smp():
    smp = pytest.importorskip("segmentation_models_pytorch")
    image = np.random.default_rng(1).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    expected = smp.encoders.get_preprocessing_fn("xception", pretrained="imagenet")(image)
    np.testing.assert_allclose(normalize(image, "xception"), expected, atol=1e-6)


def test_dataset_shapes_and_round_trip(toy_dataset):
    pairs, _ = find_pairs(*toy_dataset)
    dataset = SegmentationDataset(pairs, (64, 64), "xception")
    image, mask = dataset[0]
    assert image.shape == (3, 64, 64) and image.dtype == torch.float32
    assert mask.shape == (64, 64) and mask.dtype == torch.int64
    assert set(mask.unique().tolist()) <= set(range(9))
    shown = denormalize(image, "xception")
    assert shown.shape == (64, 64, 3) and 0 <= shown.min() and shown.max() <= 1


def test_unknown_normalization_is_rejected(toy_dataset):
    pairs, _ = find_pairs(*toy_dataset)
    with pytest.raises(ValueError):
        SegmentationDataset(pairs, (64, 64), "nope")


def test_overrides_parse_yaml_values():
    config = apply_overrides({"train": {"epochs": 100}}, ["train.epochs=3", "data.image_size=[64, 64]"])
    assert config["train"]["epochs"] == 3
    assert config["data"]["image_size"] == [64, 64]
