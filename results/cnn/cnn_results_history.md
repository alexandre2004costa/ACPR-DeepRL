# CNN

## First try:

![cm](cnn_confusion_matrix_1st.png)

![tc](cnn_training_curves_1st.png)

## Second try:

Added variations to images (flipping, lighting and rotations) 

![cm](cnn_confusion_matrix_2nd.png)

![tc](cnn_training_curves_2nd.png)

## Third try:

Changed to resnet, with IMAGENET1K_V1 weights. Increased the number of samples

![cm](cnn_confusion_matrix_3rd.png)

![tc](cnn_training_curves_3rd.png)

## Fourth try:

Added appropriate transform and changed image size.

![cm](cnn_confusion_matrix_4th.png)

![tc](cnn_training_curves_4th.png)

## Fifth try:

Went from CrossEntropyLoss to BCEWithLogitsLoss and switched from resnet18 to regnet.

![cm](cnn_confusion_matrix_5th.png)

![tc](cnn_training_curves_5th.png)