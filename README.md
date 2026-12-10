# White blood cell segmentation with U-Net and RepViT

Code and results of my undergraduate thesis: **[THESIS TITLE]**, [UNIVERSITY], [YEAR].

A U-Net with a RepViT-M1.5 encoder labels every pixel of a blood smear image as background or
one of eight white blood cell types. On the held-out test split it reaches a macro Dice of
**0.9717** and a macro IoU of **0.9454**.

![Test split: input, ground truth, prediction](results/test_split_predictions.jpg)

*Figure from the thesis training notebook. Lymphoblasts show up white because that notebook had no
color for class 8.*

## Results

Best checkpoint (epoch 95 of 100) on the test split: 795 images that were not used for training
or for picking the checkpoint.

| Class | Dice | IoU |
| --- | ---: | ---: |
| Background | 0.9988 | 0.9976 |
| Eosinophil | 0.9809 | 0.9625 |
| Erythroblast | 0.9670 | 0.9361 |
| Lymphocyte | 0.9475 | 0.9002 |
| Monocyte | 0.9678 | 0.9377 |
| Myeloblast | 0.9785 | 0.9579 |
| Neutrophil | 0.9649 | 0.9321 |
| Basophil | 0.9856 | 0.9716 |
| Lymphoblast | 0.9545 | 0.9129 |
| **Macro average** | **0.9717** | **0.9454** |

Lymphocytes and lymphoblasts score lowest.

- [`results/test_split_metrics.md`](results/test_split_metrics.md): where these numbers come from.
- [`results/training_log.csv`](results/training_log.csv): loss, learning rate and validation Dice
  per class for all 100 epochs; [`training_log.txt`](results/training_log.txt) is the raw log.
- [`results/training_curves.png`](results/training_curves.png): the training curves figure.

![Training curves](results/training_curves.png)

## Classes

Mask pixel values are class ids.

| Id | Class | Thesis label | Color |
| ---: | --- | --- | --- |
| 0 | Background | Background | black |
| 1 | Eosinophil | Eosinofil | green |
| 2 | Erythroblast | Erytrhoblast | blue |
| 3 | Lymphocyte | Limfosit | yellow |
| 4 | Monocyte | Monosit | magenta |
| 5 | Myeloblast | Myeloblast | purple |
| 6 | Neutrophil | Neutrofil | teal |
| 7 | Basophil | Basofil | red |
| 8 | Lymphoblast | Limfoblast | light blue |

## Dataset

[DATASET SOURCE]. Training used 7,946 image/mask pairs, split 80/10/10 into 6,356 training,
795 validation and 795 test images. A separate set of 942 labelled images was used for extra
testing.

## Pipeline

```
images + masks
      |
wbcseg train      pair files, split 80/10/10, train, keep the best epoch,
      |           score it on the test split
best_model.pth
      |
      +-- wbcseg evaluate   metrics per class, confusion matrix, example predictions
      +-- wbcseg predict    a mask and a colored overlay for each new image
```

Training, as in the thesis run:

1. **Pairing.** `abc.jpg` in the image folder goes with `abc_mask.png` in the mask folder.
2. **Split.** 10% test first, then 10% of the whole set for validation, seed 42. This selects the
   same files as the thesis notebook; a unit test checks it.
3. **Preprocessing.** Resize to 320 x 320 (bilinear for images, nearest for masks), scale to
   [0, 1], then normalize with mean 0.5 and std 0.5.
4. **Model.** U-Net decoder on `repvit_m1_5.dist_450e_in1k` from timm, encoder pretrained on
   ImageNet, built with [pretrained-backbones-unet](https://github.com/Wisnuaryo8/pretrained-backbones-unet).
5. **Optimization.** Loss = 0.5 x Dice + 0.5 x cross-entropy. AdamW, learning rate 1e-4 with a
   cosine schedule down to 1e-6, batch size 32, 100 epochs.
6. **Selection.** The weights with the best validation macro Dice are saved, then scored on the
   test split.

## Quick start

### On Kaggle

This is how the thesis was run (2x Tesla T4, about 4.3 hours for 100 epochs). Import the
notebooks into Kaggle and set the input paths in their second section:

- [`notebooks/1_train.ipynb`](notebooks/1_train.ipynb): train and score on the test split.
- [`notebooks/2_evaluate.ipynb`](notebooks/2_evaluate.ipynb): score a checkpoint on a labelled
  folder, then segment new images.

### Locally

Python 3.10 or newer.

```bash
git clone https://github.com/Wisnuaryo8/wbc-segmentation-repvit-unet.git
cd wbc-segmentation-repvit-unet
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA version
pip install -e ".[dev]"
```

Data layout:

```
dataset/
  images/   abc.jpg, def.png, ...
  masks/    abc_mask.png, def_mask.png, ...   (grayscale, pixel value = class id)
```

Train:

```bash
wbcseg train --set data.image_dir=dataset/images --set data.mask_dir=dataset/masks
```

On a GPU with 8 GB or less, add `--set train.batch_size=8 --set train.amp=true`.

Evaluate a checkpoint on a labelled folder, or on the test split of a training run:

```bash
wbcseg evaluate --checkpoint outputs/repvit_m1_5_320/best_model.pth \
    --image-dir test/images --mask-dir test/masks --output-dir outputs/evaluation

wbcseg evaluate --checkpoint outputs/repvit_m1_5_320/best_model.pth \
    --split-file outputs/repvit_m1_5_320/splits/test.txt
```

Segment new images:

```bash
wbcseg predict --checkpoint outputs/repvit_m1_5_320/best_model.pth \
    --input-dir new_images --output-dir outputs/predictions
```

`python -m wbcseg ...` works the same as `wbcseg ...`.

### What a training run writes

```
outputs/repvit_m1_5_320/
  config.yaml            settings actually used
  splits/                train.txt, val.txt, test.txt (image and mask paths)
  best_model.pth         weights of the best epoch
  history.json           per-epoch loss, Dice and IoU, updated every epoch
  training_curves.png
  test/
    metrics.json         Dice, IoU, precision, recall per class, confusion matrix
    metrics.md           the same as a table
    confusion_matrix.png
    predictions.png
```

## Configuration

Everything lives in [`configs/repvit_m1_5_320.yaml`](configs/repvit_m1_5_320.yaml). Override any
value with `--set section.key=value`, for example `--set train.epochs=50` or
`--set "data.image_size=[256, 256]"`.

## Model weights

Weights are not stored in git. The thesis checkpoint
(`repvit_m1_5.dist_450e_in1k_unet_best_dice_val.pth`) is a Kaggle model: [ADD LINK]. Checkpoints
saved by this repo and by the thesis notebooks load the same way.

## Changes from the thesis notebooks

The original notebooks are kept in [`notebooks/original/`](notebooks/original/) with outputs
removed. The model, split, preprocessing, loss, optimizer, schedule and training metrics are
unchanged. Fixed or added:

- **Test preprocessing.** The original test notebook normalized images with ImageNet statistics,
  but the model was trained with mean and std 0.5. Evaluation now uses the training setting;
  `--normalization imagenet` reproduces the old behaviour.
- **Mean scores.** The original test notebook turned scores of exactly 0 into NaN and dropped
  them from the mean, which inflates the average when a class is missed completely. Macro averages
  now skip a class only when it appears in neither the ground truth nor the prediction, the same
  rule torchmetrics used during training (checked by a unit test).
- **Figures.** The training notebook had no color for Lymphoblast (drawn white) and undid the
  normalization with ImageNet statistics, so displayed images were slightly off.
- **`activation="softmax"`** was passed to the model but had no effect: pretrained-backbones-unet
  only uses it in the center block, which is disabled. The network outputs logits, which is what
  the loss expects, so the argument is dropped.
- **Added:** precision, recall, pixel accuracy and a confusion matrix; split files; a
  per-epoch `history.json`; a `predict` command; seeding. The thesis run did not seed PyTorch, so
  a new run will not match the numbers above to the last digit.

## Tests

```bash
pytest -m "not slow"   # data pairing, split, normalization, metrics (seconds)
pytest -m slow         # builds the RepViT U-Net and runs train, evaluate and predict on toy data
```

## Repository layout

```
configs/      training settings
notebooks/    Kaggle notebooks; original/ holds the thesis notebooks
results/      thesis results: metrics, training log, figures
src/wbcseg/   data, model, loss, metrics, training, evaluation, prediction, CLI
tests/
```

## Acknowledgements

- RepViT: A. Wang et al., "RepViT: Revisiting Mobile CNN From ViT Perspective", CVPR 2024.
  Weights from [timm](https://github.com/huggingface/pytorch-image-models).
- U-Net builder: [pretrained-backbones-unet](https://github.com/mberkay0/pretrained-backbones-unet)
  by mberkay0, used through [my fork](https://github.com/Wisnuaryo8/pretrained-backbones-unet).
- Dice loss: [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
