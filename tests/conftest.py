import cv2
import numpy as np
import pytest


@pytest.fixture
def toy_dataset(tmp_path):
    """12 small RGB images with masks holding a few labelled squares, plus one image without a mask."""
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    rng = np.random.default_rng(0)
    for i in range(12):
        image = rng.integers(0, 255, size=(80, 96, 3), dtype=np.uint8)
        mask = np.zeros((80, 96), dtype=np.uint8)
        for label in (1 + i % 8, 1 + (i + 3) % 8):
            y, x = rng.integers(0, 50), rng.integers(0, 66)
            mask[y:y + 24, x:x + 24] = label
            image[y:y + 24, x:x + 24] = (40 * (label % 6), 255 - 30 * label, 30 * label)
        cv2.imwrite(str(images / f"img_{i:02d}.png"), image)
        cv2.imwrite(str(masks / f"img_{i:02d}_mask.png"), mask)
    cv2.imwrite(str(images / "orphan.jpg"), np.zeros((80, 96, 3), dtype=np.uint8))
    (images / "notes.txt").write_text("not an image")
    return images, masks
