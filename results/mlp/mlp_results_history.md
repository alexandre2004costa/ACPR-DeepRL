# MLP

Run-by-run artifact history for MLP experiments.


## Run 1 (1st)

Baseline MLP without augmentation; full 30k real and 30k fake sample budget.

- Recorded at: 2026-04-25T17:17:08.849591+00:00
- Samples per class: 30000
- Image size: 128
- Batch size: 64
- Epochs: 10
- Learning rate: 0.001
- Test accuracy: 0.6036
- AUC-ROC: 0.6326
- Macro F1: 0.5945
- Weighted F1: 0.5946
- Metrics file: [mlp_metrics_1st.json](mlp_metrics_1st.json)

![Training curves](mlp_training_curves_1st.png)

![Confusion matrix](mlp_confusion_matrix_1st.png)

## Run 2 (2nd)

MLP without horizontal flip on train and imageNet norm

- Recorded at: 2026-04-25T17:36:10.054665+00:00
- Samples per class: 30000
- Image size: 128
- Batch size: 64
- Epochs: 10
- Learning rate: 0.001
- Test accuracy: 0.5993
- AUC-ROC: 0.6324
- Macro F1: 0.5938
- Weighted F1: 0.5939
- Metrics file: [mlp_metrics_2nd.json](mlp_metrics_2nd.json)

![Training curves](mlp_training_curves_2nd.png)

![Confusion matrix](mlp_confusion_matrix_2nd.png)

## Run 3 (3rd)

MLP with stronger augmentation and explanation maps (saliency + occlusion).

- Recorded at: 2026-04-25T18:38:53.280444+00:00
- Samples per class: 30000
- Image size: 128
- Batch size: 64
- Epochs: 10
- Learning rate: 0.001
- Test accuracy: 0.5889
- AUC-ROC: 0.6264
- Macro F1: 0.5880
- Weighted F1: 0.5879
- Metrics file: [mlp_metrics_3rd.json](mlp_metrics_3rd.json)

![Training curves](mlp_training_curves_3rd.png)

![Confusion matrix](mlp_confusion_matrix_3rd.png)

- Explanations: [mlp_explanations_3rd.png](mlp_explanations_3rd.png)

![explanations](mlp_explanations_3rd.png)


