# Butterfly species classification

Classification of 10 butterfly species with a CNN designed and trained from scratch,
compared with fine-tuning a pretrained ResNet-50. With about 65 training images per
class, the custom network tops out around 87 % test accuracy, while transfer learning
reaches **98.6 %** (137 of 139 test images) in 5 epochs.

## Data

10 of the 75 species of the Kaggle
[Butterfly Image Classification](https://www.kaggle.com/datasets/phucthaiv02/butterfly-image-classification)
dataset, chosen to mix frequent and rare classes: 932 RGB images of 224×224, split
70/15/15 per class (654 / 139 / 139) with a fixed seed so every model sees the same images.
Labels come from `Training_set.csv` (the Kaggle test set has no labels and is not used).

The largest class has 1.84 times as many images as the smallest. To keep the network from
favouring frequent species, the cross-entropy loss is weighted with median-frequency
class weights, `w_c = median(f) / f_c` (from 0.68 to 1.26).

<p align="center"><img src="figuras/balanceo_mariposas.png" width="70%"></p>

## Results

### Custom CNN (`main1_cnn_propia.m`)

Five convolutional blocks (3×3 conv, batch normalization, ReLU, 2×2 max pooling) with 8 to
128 filters on 224×224×3 inputs, trained with SGDM, mini-batches of 32 and early stopping.
Three versions, each trained **5 times with different seeds** to separate real
improvements from run-to-run noise:

| Version | Train acc. | Validation acc. | Test acc. | Mean F1 |
|---|---|---|---|---|
| No augmentation | 97.3 ± 2.1 % | 83.7 ± 3.1 % | 85.76 ± 2.18 % | 0.853 ± 0.020 |
| Data augmentation | 90.1 ± 3.3 % | 83.6 ± 2.0 % | 85.47 ± 3.35 % | 0.853 ± 0.037 |
| Augmentation + global average pooling | 86.4 ± 5.5 % | 81.7 ± 3.9 % | **86.91 ± 4.76 %** | 0.865 ± 0.046 |

Augmentation (reflections, ±20° rotations, ±10 px translations, 0.9–1.1 scaling) and
replacing the last max pooling with global average pooling (50 times fewer parameters
in the fully connected layer) shrink the gap between training and validation accuracy
from 13.6 to 4.7 points. On test, however, the differences between versions are smaller
than the spread between runs.

<p align="center">
  <img src="figuras/entrenamiento_sin_aug.png" width="32%">
  <img src="figuras/entrenamiento_con_aug.png" width="32%">
  <img src="figuras/entrenamiento_con_aug_gap.png" width="32%">
</p>
<p align="center"><em>Training curves without augmentation, with augmentation, and with augmentation + global average pooling</em></p>

<p align="center"><img src="figuras/repeticiones_cnn_propia.png" width="60%"></p>

A **5-fold stratified cross-validation** (`main3_cv_cnn.m`) of the augmented version gives
87.44 ± 2.78 % accuracy (mean F1 0.871 ± 0.026), consistent with the fixed split.
The hardest class is Blue Morpho, one of the two smallest (F1 around 0.70).

### Transfer learning with ResNet-50 (`main2_transfer.m`)

ResNet-50 pretrained on ImageNet, with `fc1000` replaced by a 10-neuron layer (learning
rate ×10) and a weighted classification layer, fine-tuned with learning rate 1e-4 for
5 epochs on an NVIDIA RTX 2060.

<p align="center">
  <img src="figuras/entrenamiento_transfer_mariposas.PNG" width="55%">
  <img src="figuras/confusion_main2_trainsfer.png" width="43%">
</p>

| | Custom CNN (aug. + GAP) | ResNet-50 |
|---|---|---|
| Test accuracy | 86.91 ± 4.76 % | **98.56 %** |
| Mean F1 | 0.865 ± 0.046 | **0.987** |
| Blue Morpho F1 | 0.696 | 1.000 |
| Parameters | ~100 thousand | ~25 million |

The 12-point gain is far larger than the custom CNN's run-to-run spread: with so few
images per class, features learned from a million ImageNet images matter more than the
architecture.

## Scripts

| File | What it does |
|---|---|
| `datosMariposas.m` | Reads the CSV, keeps the 10 species, builds the datastore and the 70/15/15 split. |
| `main1_cnn_propia.m` | Class weights, augmentation, custom CNN training and evaluation (confusion matrix, per-class precision, recall and F1), plus the 5-seed repetition. The global average pooling version is selected by swapping the commented layer. |
| `main2_transfer.m` | Fine-tunes ResNet-50 and evaluates it on the same test set. |
| `main3_cv_cnn.m` | 5-fold stratified cross-validation of the custom CNN with augmentation. |

## How to run

Requires MATLAB with the Deep Learning Toolbox (tested on R2025a) and, for
`main2_transfer.m`, the *Deep Learning Toolbox Model for ResNet-50 Network* support
package. Download the Kaggle dataset and unzip it as `archive/` at the root of this
repository (next to this folder), so the scripts find `../archive/Training_set.csv`
and `../archive/train/`. Run the scripts from this folder. They train on GPU
(`'ExecutionEnvironment','gpu'`); without a supported GPU, change it to `'auto'`.
