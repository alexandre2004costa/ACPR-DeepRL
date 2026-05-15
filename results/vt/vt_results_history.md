# VT

## First try:

![cm](plots/vt_confusion_matrix_1st.png)

![rc](plots/vt_roc_curve_1st.png)

── Test Set Results ──────────────────────────
              precision    recall  f1-score   support

        Real       0.87      0.88      0.88      4565
        Fake       0.88      0.86      0.87      4435

    accuracy                           0.87      9000
   macro avg       0.87      0.87      0.87      9000
weighted avg       0.87      0.87      0.87      9000

AUC-ROC: 0.9500

## Second try:

BATCH_SIZE = 64
VAL_SPLIT  = 0.15
TEST_SPLIT = 0.15
SAMPLES_PER_CLASS = 30000 
NUM_EPOCHS = 10
EARLY_STOP_PATIENCE = 5
Note: Training curves in evaluation were added.

![cm](plots/vt_confusion_matrix_2nd.png)

![rc](plots/vt_roc_curve_2nd.png)

![tc](plots/vt_training_curves_2nd.png)

── Test Set Results ──────────────────────────
              precision    recall  f1-score   support

        Real       0.87      0.87      0.87      4467
        Fake       0.87      0.87      0.87      4533

    accuracy                           0.87      9000
   macro avg       0.87      0.87      0.87      9000
weighted avg       0.87      0.87      0.87      9000

AUC-ROC: 0.9492

## Third try:

To prevent the model from overfitting and to protect the pre-trained weights from catastrophic forgetting, we transitioned to a Two-Stage training strategy. We also implemented a Cosine Annealing scheduler, which is better suited for Vision Transformers than a plateau-based scheduler.
- Stage 1 (Warmup): Froze the base model and trained only the classification head for 2 epochs (lr=1e-3).
- Stage 2 (Fine-Tuning): Unfroze the entire model and trained for 8 epochs using CosineAnnealingLR (lr=1e-5) to make microscopic adjustments to the attention blocks.

WARMUP_EPOCHS = 2
FINE_TUNE_EPOCHS = 8
EARLY_STOP_PATIENCE = 5

![cm](plots/vt_confusion_matrix_3rd.png)

![rc](plots/vt_roc_curve_3rd.png)

![tc](plots/vt_training_curves_3rd.png)

── Test Set Results ──────────────────────────
              precision    recall  f1-score   support

        Real       0.87      0.87      0.87      4584
        Fake       0.86      0.87      0.87      4416

    accuracy                           0.87      9000
   macro avg       0.87      0.87      0.87      9000
weighted avg       0.87      0.87      0.87      9000

AUC-ROC: 0.9507

## Fourth Try

Although the two-stage training stabilized the learning process, the accuracy had plateaued. To break past the 87% plateau, we implemented the following critical adjustments:
- ViT-Specific Augmentations: We upscaled images to 256x256 and applied RandomCrop(224). This sliding augmentation forces deepfake artifacts to cross into different 16x16 patch boundaries every epoch, preventing the model from memorizing static artifact locations.
- Forced Global Attention: We introduced RandomErasing (blacking out random rectangles) to force the Self-Attention mechanism to evaluate the entire face structure rather than fixating on a single, easily identifiable local artifact.
- Compression Bias Removal: We implemented a custom RandomJPEGCompression transform to ensure the model learns genuine AI generation flaws instead of taking "shortcuts" by detecting dataset compression differences.
- Loss-Based Early Stopping: Switched our Early Stopping metric from Validation Accuracy to Validation Loss, catching the exact epoch of optimal generalization before overfitting began.

![cm](plots/vt_confusion_matrix_4th.png)

![rc](plots/vt_roc_curve_4th.png)

![tc](plots/vt_training_curves_4th.png)

![am](plots/vt_attention_maps_4th.png)


── Test Set Results ──────────────────────────
precision    recall  f1-score   support

        Real       0.89      0.92      0.91      4499
        Fake       0.91      0.89      0.90      4501


    accuracy                           0.90      9000
   macro avg       0.90      0.90      0.90      9000
weighted avg       0.90      0.90      0.90      9000

AUC-ROC: 0.9708

## Fifth Try
To guarantee the model was making decisions based on actual facial geometry rather than background shortcuts, we implemented **Spatial Token Energy Penalization** (the ViT equivalent of CAM Regularization). 
- **Custom Forward Hook:** We intercepted the 196 spatial tokens from the final encoder layer right before the classification head.
- **Dynamic Face Masking:** We utilized a YuNet face detector inside a wrapper dataset to dynamically generate 14x14 binary masks during the training loop.
- **Attention Penalty:** We calculated the L2 Norm (energy) of the spatial tokens and explicitly penalized the loss function if the model's self-attention drifted outside the human face.

This advanced Explainable AI (XAI) technique defied the traditional accuracy-interpretability trade-off. Not only did the **Grad-CAM Face Alignment Score (GCFAS) jump significantly from 22.8% to 29.8%**, but forcing the network to learn deeper, more robust facial features pushed our overall accuracy and AUC to their highest levels yet.

![cm](plots/vt_confusion_matrix_5th.png)

![rc](plots/vt_roc_curve_5th.png)

![tc](plots/vt_training_curves_5th.png)

![am](plots/vt_attention_maps_5th.png)


── Test Set Results ──────────────────────────
              precision    recall  f1-score   support

        Real       0.91      0.91      0.91      4503
        Fake       0.91      0.91      0.91      4497

    accuracy                           0.91      9000
   macro avg       0.91      0.91      0.91      9000
weighted avg       0.91      0.91      0.91      9000

AUC-ROC: 0.9741