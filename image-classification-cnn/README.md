# Image classification with CNNs

Two image classification problems solved with convolutional neural networks in MATLAB,
showing when a small network trained from scratch is enough and when it is not:

- **Sports frames** (10 classes, ~77,000 images): a small three-block CNN trained from
  scratch on 32×32 inputs reaches **99.3 %** test accuracy in about a minute of training.
  At that resolution many frames are hard to label even for a person.
- **Objects** (5 classes, 75 images): with so little data the same approach overfits.
  Data augmentation raises test accuracy from 73.3 % to 93.3 %, and transfer learning
  from a pretrained SqueezeNet reaches 100 %.

## Results

| Script | Dataset | Approach | Test accuracy | Test images | Training time |
|---|---|---|---|---|---|
| `main1.m` | Sports | Custom CNN, 3 conv blocks, 32×32 input | **99.3 %** | 15,426 | 1 min 18 s |
| `main2.m` | Objects | Custom CNN, 5 conv blocks, 256×256 input, no augmentation | 73.3 % | 15 | 11 s |
| `main2.m` | Objects | Same network with data augmentation | 93.3 % | 15 | 10 s |
| `main3.m` | Objects | Transfer learning from SqueezeNet, with augmentation | **100 %** | 15 | 6 s |

Training times on GPU. The object test set has only 15 images (3 per class), so each
error is worth 6.7 points: those results show the trend, not a precise accuracy.

### Sports frames: custom CNN (`main1.m`)

Test predictions (predicted class, true class in brackets) and confusion matrix on the
15,426 test images:

<p align="center">
  <img src="results/examples_main1.png" width="45%">
  <img src="results/confusion_main1.png" width="53%">
</p>

The network learns most of what it needs in the first epoch:

<p align="center"><img src="results/training_main1.png" width="80%"></p>

### Objects: from overfitting to transfer learning (`main2.m`, `main3.m`)

Without augmentation the network memorises the ~50 training images: training accuracy
reaches 100 % while validation accuracy stalls and validation loss grows.

<p align="center"><img src="results/training_main2_no_aug.png" width="80%"></p>

Random reflections, rotations (±20°), translations (±10 px) and scaling (0.9–1.1) on
every epoch close most of the gap:

<p align="center"><img src="results/training_main2.png" width="80%"></p>

Replacing SqueezeNet's last convolution and classification layer and fine-tuning with a
small learning rate classifies every test image correctly after 10 epochs:

<p align="center"><img src="results/training_main3.png" width="80%"></p>

| No augmentation | With augmentation | Transfer learning |
|---|---|---|
| ![](results/confusion_main2_no_aug.png) | ![](results/confusion_main2.png) | ![](results/confusion_main3.png) |

## Scripts

| File | What it does |
|---|---|
| `main1.m` | Splits the sports dataset 70/10/20, resizes to 32×32, trains the CNN (SGDM, 4 epochs), evaluates on test, shows the confusion matrix and then 50 random test predictions. |
| `main2.m` | Same pipeline for the object dataset at 256×256 with a deeper CNN and data augmentation (mini-batch of 8). |
| `main3.m` | Loads a pretrained SqueezeNet, replaces `conv10` and the output layer for 5 classes and fine-tunes it (learning rate 1e-4, 10 epochs). |

## How to run

Requires MATLAB with the Deep Learning Toolbox (tested on R2025a). `main3.m` also needs
the *Deep Learning Toolbox Model for SqueezeNet Network* support package (MATLAB offers
to install it the first time).

The datasets are not included. Place them next to the scripts, with one subfolder per
class:

```
image-classification-cnn/
├── sportimages/   americano/ basket/ beisball/ boxeo/ ciclismo/ f1/ futbol/ golf/ natacion/ tenis/
└── objetos/       Cap/ Cards/ Cube/ Screwdriver/ Torch/
```

Then run `main1`, `main2` or `main3` from this folder. The scripts are set to train on
GPU (`'ExecutionEnvironment','gpu'`); without a supported GPU, change it to `'auto'`.
