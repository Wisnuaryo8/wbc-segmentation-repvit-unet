# Test split metrics (thesis run)

Copied from the output of the original training notebook
([`notebooks/original/thesis_training.ipynb`](../notebooks/original/thesis_training.ipynb), cell 8).
The best checkpoint (epoch 95, validation Dice 0.9716) was scored on the held-out 10% test
split: 795 images, never seen in training or model selection.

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

Mean test loss: 0.0234. Metrics are pixel-level and computed with torchmetrics 1.7.2
(`F1Score` for Dice, `JaccardIndex` for IoU, `average="macro"`), background included.

The separate test set evaluated in
[`notebooks/original/thesis_testing.ipynb`](../notebooks/original/thesis_testing.ipynb) (942 images)
has no saved metrics: that notebook's evaluation cell was interrupted before it finished. Its
example predictions are in `test_set_sample_767.jpg`, `test_set_sample_692.jpg` and
`test_set_predictions.jpg`.
