# VT

## First try:

![cm](vt_confusion_matrix_1st.png)

![rc](vt_roc_curve_1st.png)

## Second try:

BATCH_SIZE = 64
VAL_SPLIT  = 0.15
TEST_SPLIT = 0.15
SAMPLES_PER_CLASS = 30000 
NUM_EPOCHS = 10
EARLY_STOP_PATIENCE = 5
Note: Training curves in evaluation were added.

![cm](vt_confusion_matrix_2nd.png)

![rc](vt_roc_curve_2nd.png)

![tc](vt_training_curves_2nd.png)

── Test Set Results ──────────────────────────
              precision    recall  f1-score   support

        Real       0.87      0.87      0.87      4467
        Fake       0.87      0.87      0.87      4533

    accuracy                           0.87      9000
   macro avg       0.87      0.87      0.87      9000
weighted avg       0.87      0.87      0.87      9000

AUC-ROC: 0.9492