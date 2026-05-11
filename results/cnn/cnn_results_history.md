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

RegNet_Y_800MF fine-tune, 128x128, mode=all_sources, aug=minimal_aug.

- Recorded at: 2026-05-04T19:41:18.259756+00:00
- Samples per class: 30000
- Image size: 128
- Batch size: 128
- Epochs: 10
- Learning rate: 0.001
- Test accuracy: 0.9764
- AUC-ROC: 0.9980
- Macro F1: 0.9764
- Weighted F1: 0.9764
- Metrics file: [cnn_metrics_8th.json](cnn_metrics_8th.json)

![Training curves](cnn_training_curves_8th.png)

![Confusion matrix](cnn_confusion_matrix_8th.png)

- Explanations: [cnn_explanations_8th.png](cnn_explanations_8th.png)

![explanations](cnn_explanations_8th.png)


## Run 7 (7th)
Added data augmentation:
RandomJPEGCompression(40–95, p=0.5)	Most impactful for deepfakes: real online images are re-compressed constantly; this stops the model relying on compression artifact differences between your clean real vs generated fake images
RandomRotation(10°)	Faces rarely appear perfectly upright in the wild
ColorJitter(p=0.5)	Fakes often have subtle color shifts; robustness here forces texture-based features
RandomGrayscale(p=0.05)	Rare but forces the model to occasionally rely on structure/texture, not color
GaussianBlur(p=0.2)	Robustness to slight blurring from sharing/re-encoding
RandomErasing(p=0.2)	Prevents over-reliance on any single region

RegNet_Y_800MF fine-tune, 128x128, mode=all_sources.
- Recorded at: 2026-05-04T18:33:03.788842+00:00
- Samples per class: 30000
- Image size: 128
- Batch size: 128
- Epochs: 10
- Learning rate: 0.001
- Test accuracy: 0.8048
- AUC-ROC: 0.9001
- Macro F1: 0.8012
- Weighted F1: 0.8012
- Metrics file: [cnn_metrics_7th.json](cnn_metrics_7th.json)

![Training curves](cnn_training_curves_7th.png)

![Confusion matrix](cnn_confusion_matrix_7th.png)

- Explanations: [cnn_explanations_7th.png](cnn_explanations_7th.png)

![explanations](cnn_explanations_7th.png)


## Run 9 (9th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_insight, aug=minimal_aug.

- Recorded at: 2026-05-04T20:52:45.788753+00:00
- Samples per class: 30000
- Image size: 128
- Batch size: 128
- Epochs: 10
- Learning rate: 0.001
- Test accuracy: 0.8647
- AUC-ROC: 0.9564
- Macro F1: 0.8623
- Weighted F1: 0.8623
- Metrics file: [cnn_metrics_9th.json](cnn_metrics_9th.json)

![Training curves](cnn_training_curves_9th.png)

    ── Test Set Results ──────────────────────────
              precision    recall  f1-score   support

        Real       0.79      1.00      0.88      4500
        Fake       1.00      0.73      0.84      4500

        accuracy                       0.86      9000
    macro avg      0.89      0.86      0.86      9000
    weighted avg   0.89      0.86      0.86      9000
![Confusion matrix](cnn_confusion_matrix_9th.png)

Train fakes: ['sd15']
Split → Train: 42000 | Val: 9000 | Test: 9000
sd15       → AUC-ROC: 0.9999  |  Acc: 0.9956
Train fakes: ['inpaint']
Split → Train: 42000 | Val: 9000 | Test: 9000
inpaint    → AUC-ROC: 0.9995  |  Acc: 0.9872
Train fakes: ['insight']
Split → Train: 42000 | Val: 9000 | Test: 9000
insight    → AUC-ROC: 0.9571  |  Acc: 0.8689

- Explanations: [cnn_explanations_9th.png](cnn_explanations_9th.png)

![explanations](cnn_explanations_9th.png)


## Run 10 (10th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_inpaint, aug=minimal_aug.

- Recorded at: 2026-05-06T10:46:15.962089+00:00
- Samples per class: 30000
- Image size: 128
- Batch size: 128
- Epochs: 10
- Learning rate: 0.001
- Test accuracy: 0.9820
- AUC-ROC: 0.9983
- Macro F1: 0.9820
- Weighted F1: 0.9820
- Metrics file: [cnn_metrics_10th.json](cnn_metrics_10th.json)

![Training curves](cnn_training_curves_10th.png)

    ── Test Set Results ──────────────────────────
              precision    recall  f1-score   support

        Real       0.98      0.98      0.98      4500
        Fake       0.98      0.98      0.98      4500

    accuracy                           0.98      9000
    macro avg      0.98      0.98      0.98      9000
    weighted avg   0.98      0.98      0.98      9000

AUC-ROC: 0.9983

![Confusion matrix](cnn_confusion_matrix_10th.png)

Train fakes: ['sd15']
Split → Train: 42000 | Val: 9000 | Test: 9000
sd15       → AUC-ROC: 0.9997  |  Acc: 0.9918
Train fakes: ['inpaint']
Split → Train: 42000 | Val: 9000 | Test: 9000
inpaint    → AUC-ROC: 0.9983  |  Acc: 0.9826
Train fakes: ['insight']
Split → Train: 42000 | Val: 9000 | Test: 9000
insight    → AUC-ROC: 0.9959  |  Acc: 0.9626

- Explanations: [cnn_explanations_10th.png](cnn_explanations_10th.png)

![explanations](cnn_explanations_10th.png)
## Run 13 (13th)

RegNet_Y_800MF fine-tune, 128x128, mode=all_sources, aug=minimal_aug.

- Recorded at: 2026-05-07T14:06:26.360938+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9903
- AUC-ROC: 0.9995
- Macro F1: 0.9872
- Weighted F1: 0.9904
- Metrics file: [cnn_metrics_13th.json](cnn_metrics_13th.json)

![Training curves](cnn_training_curves_13th.png)

![Confusion matrix](cnn_confusion_matrix_13th.png)

- Explanations: [cnn_explanations_13th.png](cnn_explanations_13th.png)

![explanations](cnn_explanations_13th.png)


## Run 14 (14th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_inpaint, aug=minimal_aug.

- Recorded at: 2026-05-07T14:26:47.568614+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9912
- AUC-ROC: 0.9996
- Macro F1: 0.9884
- Weighted F1: 0.9913
- Metrics file: [cnn_metrics_14th.json](cnn_metrics_14th.json)

![Training curves](cnn_training_curves_14th.png)

![Confusion matrix](cnn_confusion_matrix_14th.png)

- Explanations: [cnn_explanations_14th.png](cnn_explanations_14th.png)

![explanations](cnn_explanations_14th.png)


## Run 15 (15th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_insight, aug=minimal_aug.

- Recorded at: 2026-05-07T14:41:03.584852+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9558
- AUC-ROC: 0.9933
- Macro F1: 0.9441
- Weighted F1: 0.9569
- Metrics file: [cnn_metrics_15th.json](cnn_metrics_15th.json)

![Training curves](cnn_training_curves_15th.png)

![Confusion matrix](cnn_confusion_matrix_15th.png)

- Explanations: [cnn_explanations_15th.png](cnn_explanations_15th.png)

![explanations](cnn_explanations_15th.png)


## Run 16 (16th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_sd15, aug=minimal_aug.

- Recorded at: 2026-05-07T14:57:04.370042+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9902
- AUC-ROC: 0.9995
- Macro F1: 0.9871
- Weighted F1: 0.9903
- Metrics file: [cnn_metrics_16th.json](cnn_metrics_16th.json)

![Training curves](cnn_training_curves_16th.png)

![Confusion matrix](cnn_confusion_matrix_16th.png)

- Explanations: [cnn_explanations_16th.png](cnn_explanations_16th.png)

![explanations](cnn_explanations_16th.png)


## Run 17 (17th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_insight_sd15, aug=minimal_aug.

- Recorded at: 2026-05-07T15:13:12.272188+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9659
- AUC-ROC: 0.9859
- Macro F1: 0.9564
- Weighted F1: 0.9666
- Metrics file: [cnn_metrics_17th.json](cnn_metrics_17th.json)

![Training curves](cnn_training_curves_17th.png)

![Confusion matrix](cnn_confusion_matrix_17th.png)

- Explanations: [cnn_explanations_17th.png](cnn_explanations_17th.png)

![explanations](cnn_explanations_17th.png)


## Run 18 (18th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_insight_sd15, aug=minimal_aug.

- Recorded at: 2026-05-07T15:26:19.482242+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9659
- AUC-ROC: 0.9859
- Macro F1: 0.9564
- Weighted F1: 0.9666
- Metrics file: [cnn_metrics_18th.json](cnn_metrics_18th.json)

![Training curves](cnn_training_curves_18th.png)

![Confusion matrix](cnn_confusion_matrix_18th.png)

- Explanations: [cnn_explanations_18th.png](cnn_explanations_18th.png)

![explanations](cnn_explanations_18th.png)


## Run 19 (19th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_inpaint_insight, aug=minimal_aug.

- Recorded at: 2026-05-07T15:35:45.325949+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.5539
- AUC-ROC: 0.7868
- Macro F1: 0.5522
- Weighted F1: 0.5663
- Metrics file: [cnn_metrics_19th.json](cnn_metrics_19th.json)

![Training curves](cnn_training_curves_19th.png)

![Confusion matrix](cnn_confusion_matrix_19th.png)

- Explanations: [cnn_explanations_19th.png](cnn_explanations_19th.png)

![explanations](cnn_explanations_19th.png)


## Run 20 (20th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_inpaint_sd15, aug=minimal_aug.

- Recorded at: 2026-05-07T18:15:49.469450+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9884
- AUC-ROC: 0.9994
- Macro F1: 0.9848
- Weighted F1: 0.9885
- Metrics file: [cnn_metrics_20th.json](cnn_metrics_20th.json)

![Training curves](cnn_training_curves_20th.png)

![Confusion matrix](cnn_confusion_matrix_20th.png)

- Explanations: [cnn_explanations_20th.png](cnn_explanations_20th.png)

![explanations](cnn_explanations_20th.png)


## Run 21 (21st)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_insight, aug=strong_aug, no_drop, uniformLR.

- Recorded at: 2026-05-07T19:15:20.513982+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.7483
- AUC-ROC: 0.8776
- Macro F1: 0.7245
- Weighted F1: 0.7650
- Metrics file: [cnn_metrics_21st.json](cnn_metrics_21st.json)

![Training curves](cnn_training_curves_21st.png)

![Confusion matrix](cnn_confusion_matrix_21st.png)

- Explanations: [cnn_explanations_21st.png](cnn_explanations_21st.png)

![explanations](cnn_explanations_21st.png)


## Run 22 (22nd)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_insight, aug=minimal_aug, drop0.3, uniformLR.

- Recorded at: 2026-05-07T19:33:03.623380+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9839
- AUC-ROC: 0.9979
- Macro F1: 0.9789
- Weighted F1: 0.9840
- Metrics file: [cnn_metrics_22nd.json](cnn_metrics_22nd.json)

![Training curves](cnn_training_curves_22nd.png)

![Confusion matrix](cnn_confusion_matrix_22nd.png)

- Explanations: [cnn_explanations_22nd.png](cnn_explanations_22nd.png)

![explanations](cnn_explanations_22nd.png)


## Run 23 (23rd)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_insight, aug=minimal_aug, no_drop, bbLR0.1.

- Recorded at: 2026-05-07T20:04:01.263164+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.8014
- AUC-ROC: 0.9209
- Macro F1: 0.7766
- Weighted F1: 0.8138
- Metrics file: [cnn_metrics_23rd.json](cnn_metrics_23rd.json)

![Training curves](cnn_training_curves_23rd.png)

![Confusion matrix](cnn_confusion_matrix_23rd.png)

- Explanations: [cnn_explanations_23rd.png](cnn_explanations_23rd.png)

![explanations](cnn_explanations_23rd.png)


## Run 24 (24th)

RegNet_Y_800MF fine-tune, 128x128, mode=held_out_insight, aug=strong_aug, drop0.3, bbLR0.9.

- Recorded at: 2026-05-07T20:40:42.621255+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.7729
- AUC-ROC: 0.8807
- Macro F1: 0.7445
- Weighted F1: 0.7871
- Metrics file: [cnn_metrics_24th.json](cnn_metrics_24th.json)

![Training curves](cnn_training_curves_24th.png)

![Confusion matrix](cnn_confusion_matrix_24th.png)

- Explanations: [cnn_explanations_24th.png](cnn_explanations_24th.png)

![explanations](cnn_explanations_24th.png)

# Grad Cam loss approach

──────────────────────────────────────────────────────────────────────
TEST RESULTS
──────────────────────────────────────────────────────────────────────
  Source        Acc     AUC    Prec     Rec      F1
  ─────────  ──────  ──────  ──────  ──────  ──────
  Real        90.1%     nan  0.0000  0.0000  0.0000
  SD15        98.8%     nan  1.0000  0.9884  0.9942
  Inpaint     96.6%     nan  1.0000  0.9662  0.9828
  Insight     92.9%     nan  1.0000  0.9291  0.9633
  Overall     94.6%  0.9866  0.9669  0.9613  0.9641  ←

  Confusion matrix (Overall):
                 Pred Real   Pred Fake
    True Real :      4056         444
    True Fake :       523       12977


──────────────────────────────────────────────────────────────────────
  best_cnn_10th.pth  0.096
  best_cnn_13th.pth  0.091
  best_cnn_14th.pth  0.104
  best_cnn_15th.pth  0.070
  best_cnn_16th.pth  0.095
  best_cnn_17th.pth  0.075
  best_cnn_18th.pth  0.075
  best_cnn_19th.pth  0.214
  best_cnn_20th.pth  0.104
  best_cnn_21st.pth  0.200
  best_cnn_22nd.pth  0.079
  best_cnn_23rd.pth  0.144
  best_cnn_24th.pth  0.180
  best_cnn_7th.pth   0.211
  best_cnn_8th.pth   0.099
  best_cnn_9th.pth   0.110
  cam_reg_test.pth   0.246
  cam_reg_v1.pth     0.389
  best_cam_reg_1st.pth  0.353


Summary — mean confidence drop at 20% border mask:
  best_cnn_23rd.pth   -0.540  ████████████████
  best_cnn_10th.pth   -0.215  ██████
  best_cnn_20th.pth   -0.203  ██████
  best_cnn_9th.pth    -0.145  ████
  best_cnn_15th.pth   -0.089  ██
  best_cnn_7th.pth    -0.062  █
  best_cnn_21st.pth   -0.046  █
  best_cnn_24th.pth   -0.042  █
  cam_reg_test.pth    -0.035  █
  best_cnn_17th.pth   -0.034  █
  best_cnn_18th.pth   -0.034  █
  best_cnn_14th.pth   -0.031  
  best_cnn_16th.pth   -0.031  
  best_cnn_22nd.pth   -0.017  
  best_cnn_13th.pth   -0.011  
  best_cnn_8th.pth    -0.002  
  best_cnn_19th.pth   +0.021  
  cam_reg_v1.pth      +0.037  █

