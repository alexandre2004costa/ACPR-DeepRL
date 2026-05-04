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

## 6 try:

30 000 samples 128 img size

![cm](cnn_confusion_matrix_6th.png)

![tc](cnn_training_curves_6th.png)

── Test Set Results ──────────────────────────
              
              precision    recall  f1-score   support

        Real       0.98      0.98      0.98      4505
        Fake       0.98      0.98      0.98      4495
        accuracy                       0.98      9000
        macro_avg  0.98      0.98      0.98      9000
    weighted_avg   0.98      0.98      0.98      9000
    AUC-ROC: 0.9980