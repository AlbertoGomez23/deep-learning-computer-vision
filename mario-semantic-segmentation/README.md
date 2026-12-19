# Semantic segmentation of Super Mario Bros frames

Pixel-level segmentation of Super Mario Bros screenshots into 6 classes (background,
ground and pipes, bricks, "?" blocks, enemies and Mario), comparing a fully convolutional
network designed and trained from scratch with DeepLabv3+ on a pretrained ResNet-50.

<p align="center"><img src="figuras/ejemplos_transfer.png" width="90%"></p>
<p align="center"><em>DeepLabv3+ on test frames: image, ground truth and prediction</em></p>

## Data

10,000 RGB frames of 240×272 with a label mask per frame (values 0 to 5), split 70/15/15
(7,000 / 1,500 / 1,500) with a fixed seed. The dataset does not say which value is which
object, so `que_es_cada_clase.m` shows each value as a binary mask to identify them.

| Value | Class | % of training pixels | Class weight |
|---|---|---|---|
| 0 | Background (sky, clouds, bushes) | 83.28 | 0.014 |
| 1 | Ground (including pipes) | 13.97 | 0.084 |
| 2 | Brick | 1.49 | 0.706 |
| 3 | "?" block | 0.41 | 1.768 |
| 4 | Enemy (Goombas, Koopas, piranha plants) | 0.64 | 1.715 |
| 5 | Mario | 0.22 | 5.450 |

The imbalance is extreme (386:1 between background and Mario), so the pixel
classification loss uses median-frequency class weights. Augmentation (horizontal
reflection and ±10 px translations) is applied to each image and its mask together.

<p align="center"><img src="figuras/balanceo_mario_pct.png" width="65%"></p>

## Models

- **Custom FCN** (`main3_fcn_propia.m`, ~270 thousand parameters): an encoder of three
  conv + batch norm + ReLU + max pooling blocks (16 to 64 filters) and a 128-filter centre,
  followed by a decoder of three 4×4 transposed convolutions with stride 2 back to
  240×272, and a 1×1 convolution with one filter per class. Only three poolings, because
  Mario is about 16×16 pixels and would vanish with more downsampling. SGDM, learning
  rate 0.01, mini-batches of 8, 5 epochs.
- **DeepLabv3+ with a ResNet-50 encoder** (`main4_transfer.m`, ~28 million parameters),
  built with `deeplabv3plusLayers` and the same weighted output layer. Its ASPP block looks
  at several scales and a skip connection brings 60×68 features from the early layers to the
  decoder. Learning rate 1e-3, mini-batches of 4, 3 epochs.

Both were trained on an NVIDIA RTX 2060. Training and validation curves stay together
for both networks, with no overfitting:

<p align="center">
  <img src="figuras/entrenamiento_1.PNG" width="49%">
  <img src="figuras/entrenamiento_transfer_1.PNG" width="49%">
</p>
<p align="center"><em>Custom FCN (left) and DeepLabv3+ (right)</em></p>

## Results

Evaluated with `evaluateSemanticSegmentation` on the 1,500 test frames:

| | Custom FCN | DeepLabv3+ (ResNet-50) |
|---|---|---|
| Global accuracy | 99.06 % | **99.43 %** |
| Mean IoU | 0.821 | **0.869** |
| Weighted IoU | 0.984 | **0.990** |
| Mean BF score | 0.887 | **0.938** |
| IoU background | 0.989 | 0.993 |
| IoU ground | 0.986 | 0.993 |
| IoU brick | 0.918 | 0.952 |
| IoU "?" block | 0.873 | 0.947 |
| IoU enemy | 0.624 | 0.737 |
| IoU Mario | 0.536 | 0.595 |

<p align="center"><img src="figuras/ejemplos_fcn_propia.png" width="90%"></p>
<p align="center"><em>Custom FCN on the same test frames</em></p>

Global accuracy is misleading here: labelling everything as background would already
score 83 %. The per-class IoU tells the real story. Both networks find almost every Mario
and enemy pixel (per-class accuracy ≥ 0.998) but paint them as rounded blobs larger than
the sprite: the predicted Mario area is about 1.9 times the real one with the FCN and
1.7 times with DeepLabv3+, and neighbouring Goombas merge. Two causes: the class weights
make it cheaper to over-mark the border pixels of rare classes, and at the network's
centre Mario is only about 2×2 pixels. DeepLabv3+'s skip connection gives sharper edges
(BF score 0.94 vs 0.89, "?" block IoU 0.95 vs 0.87), but does not remove the effect.

## Scripts

| File | What it does |
|---|---|
| `datosMario.m` | Builds the image and pixel-label datastores and the 70/15/15 split (same indices for images and masks). |
| `que_es_cada_clase.m` | Shows which object each mask value corresponds to. |
| `main3_fcn_propia.m` | Class weights, augmentation, custom FCN training and evaluation (IoU, Dice, BF score, example figure). |
| `main4_transfer.m` | Same pipeline with DeepLabv3+ on ResNet-50. |

## How to run

Requires MATLAB with the Deep Learning Toolbox and the Computer Vision Toolbox (tested on
R2025a), plus the *Deep Learning Toolbox Model for ResNet-50 Network* support package for
`main4_transfer.m`. The dataset is not included: place it as `dataset_mario/` at the root of
this repository, with the frames in `PNG/` and the masks in `Labels/` (same file names), and
run the scripts from this folder. They train on GPU (`'ExecutionEnvironment','gpu'`);
without a supported GPU, change it to `'auto'`.
