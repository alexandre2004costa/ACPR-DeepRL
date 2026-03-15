# MLP

## First try:

![cm](../results/mlp_confusion_matrix_1st.png)

![tc](../results/mlp_training_curves_1st.png)

# CNN

## First try:

![cm](../results/cnn_confusion_matrix_1st.png)

![tc](../results/cnn_training_curves_1st.png)

## Second try:

Added variations to images (flipping, lighting and rotations) 

![cm](../results/cnn_confusion_matrix_2nd.png)

![tc](../results/cnn_training_curves_2nd.png)

## Third try:

Changed to resnet, with IMAGENET1K_V1 weights. Increased the number of samples

![cm](../results/cnn_confusion_matrix_3rd.png)

![tc](../results/cnn_training_curves_3rd.png)

## Fourth try:

Added appropriate transform and changed image size.

![cm](../results/cnn_confusion_matrix_4th.png)

![tc](../results/cnn_training_curves_4th.png)

## Fifth try:

Went from CrossEntropyLoss to BCEWithLogitsLoss and switched from resnet18 to regnet.

![cm](../results/cnn_confusion_matrix_5th.png)

![tc](../results/cnn_training_curves_5th.png)