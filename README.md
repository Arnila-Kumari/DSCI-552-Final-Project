# DSCI 552 Final Project: Transfer Learning for Image Classification

- **Name:** Arnila Kumari
- **GitHub Username:** Arnila-Kumari
- **USC ID:** 5892633819
- **Assignment:** Final Project

## Description
Classifies images of seven scene types using transfer learning. ResNet50, ResNet101, EfficientNetB0 and VGG16 (ImageNet weights) are used as frozen feature extractors (penultimate-layer outputs), and a small head (Dense + ReLU + L2, batch normalization, 20% dropout, softmax) is trained with Adam and categorical cross-entropy. Training uses image augmentation (crop, zoom, rotation, flip, contrast, translation), a stratified 20% validation split and early stopping. Models are compared on training, validation and test macro Precision, Recall, F1 and one-vs-rest AUC.
ResNet101 is used in place of the "ResNet100" named in the assignment, since Keras has no ResNet100. ResNet50 achieved the best test macro F1 (0.9299), closely followed by ResNet101 and EfficientNetB0, while VGG16 was the weakest (0.8565).

## Structure
```
notebook/Final_Project.ipynb
data/seg_train/<class>/...
data/seg_test/<class>/...
requirements.txt
```

## Setup
```
pip install -r requirements.txt
```
Open `notebook/Final_Project.ipynb` from inside `notebook/` and run all cells.
