# Deep learning for computer vision

Computer vision projects built with convolutional neural networks in MATLAB:
image classification and semantic segmentation, comparing networks designed and
trained from scratch with transfer learning from pretrained networks.

| Project | Techniques | Data |
|---|---|---|
| [Image classification with CNNs](image-classification-cnn/) | Custom CNN from scratch, data augmentation, transfer learning (SqueezeNet) | ~77,000 low-resolution sports frames and a 75-image object dataset |
| [Butterfly species classification](butterfly-classification/) | Custom CNN vs. fine-tuned ResNet-50, class-weighted loss, global average pooling, repeated runs and 5-fold cross-validation | 932 images of 10 species (Kaggle) |
| [Semantic segmentation of Super Mario Bros frames](mario-semantic-segmentation/) | Custom fully convolutional network vs. DeepLabv3+ (ResNet-50), pixel class weights, IoU / BF score evaluation | 10,000 game frames with pixel labels |

<p align="center">
  <img src="image-classification-cnn/results/examples_main1.png" width="49%">
  <img src="mario-semantic-segmentation/figuras/ejemplos_transfer.png" width="49%">
</p>

## How to run

Requires MATLAB with the Deep Learning Toolbox (tested on R2025a); the segmentation
project also uses the Computer Vision Toolbox. Each project
folder has its own README explaining the data layout and the scripts.
