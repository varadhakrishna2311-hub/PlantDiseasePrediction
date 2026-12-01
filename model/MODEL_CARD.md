# Plant Disease Detection Model

## Model
- Architecture: EfficientNet-B0 image encoder pretrained on ImageNet-1K, fused with a learned crop-type embedding and a two-layer MLP classifier.
- Inputs: one leaf image (224x224 RGB) plus basic information as crop type. `unknown` is supported when crop type is not supplied.
- Output: 38 crop-disease classes, including healthy classes.
- Framework: PyTorch 2.15.0, torchvision, scikit-learn.
- Best epoch: 4.

## Data source
- Dataset: PlantVillage color configuration, hosted at https://huggingface.co/datasets/mohanty/PlantVillage
- Original paper: Mohanty, Hughes, Salathe (2016), DOI 10.3389/fpls.2016.01419, https://pmc.ncbi.nlm.nih.gov/articles/PMC5032846/
- License: CC BY-SA 3.0.
- 38 classes, 14 crop species, 26 diseases.

## Splits and validation design
- Official Hugging Face train/test split retained as the starting point.
- Validation split created from the official training split by grouping on leaf ID, 15% of leaves per class, seed 42.
- 243 test images whose leaf IDs overlapped train/val were removed to eliminate leaf-level leakage.
- Final counts: train 37,003, validation 6,593, test 10,466.
- Verified leaf overlap counts after filtering: {'train_val': 0, 'train_test': 0, 'val_test': 0}.

## Procedure
1. Downloaded the official `data.zip`, `color_train.txt`, `color_test.txt`, and `leaf-map.json`.
2. Extracted only color images and built CSV manifests with image path, class, crop, and leaf ID.
3. Created a leaf-grouped validation split and filtered leaked test records.
4. Applied random resized crop, horizontal/vertical flips, color jitter, and ImageNet normalization for training; resize, center crop, and normalization for evaluation.
5. Randomly replaced the supplied crop with `unknown` for 15% of training samples so the model works with or without basic information.
6. Trained with AdamW, learning rate 0.0001, weight decay 0.0001, label smoothing 0.05, cosine learning-rate decay, batch size 64, for 5 epochs; best checkpoint selected by validation accuracy.
7. Loaded the best checkpoint and evaluated once on the held-out test set, and again with crop information forced to `unknown`.

## Metrics
Averaging: macro = unweighted mean over 38 classes; weighted = support-weighted mean.

| Split | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.9941 | 0.9917 | 0.9880 | 0.9893 | 0.9945 | 0.9941 | 0.9941 |
| Test | 0.9942 | 0.9927 | 0.9919 | 0.9922 | 0.9943 | 0.9942 | 0.9942 |
| Test, crop unknown | 0.9926 | 0.9915 | 0.9857 | 0.9882 | 0.9928 | 0.9926 | 0.9926 |

Full per-class classification report: `classification_report_test.csv`.
Confusion matrix: `confusion_matrix_test.csv`.
Training history: `history.json`.

## Artifacts
- `plant_disease_model.pt`: model weights, label maps, configuration, and metrics.
- `label_maps.json`: class and crop index mappings.
- `metrics.json`: validation/test metrics and full reports.
- `inference.py`: shared inference engine; a recognized crop filters predictions to that crop's classes.
- `streamlit_app.py`: local Streamlit browser interface.
- `predict.py`: CLI for inference on a new image.

## Example prediction
```bash
.venv/bin/python predict.py --image /path/to/leaf.jpg --crop Tomato
```
Supported crop values are listed in `label_maps.json`; omit `--crop` or pass `unknown` if not supplied.

## Limitations
PlantVillage images are controlled lab-style images on mostly uniform backgrounds. Real field images with varied lighting, backgrounds, and mixed symptoms may reduce accuracy. The reported 99.42% accuracy is in-domain test accuracy, not real-world accuracy.

Only the 38 trained classes can be predicted. For example, apple mites is not a supported class. In a four-image real-world spot check, the two corn rust images were incorrectly ranked as Northern Leaf Blight/Gray Leaf Spot, while apple cedar rust was ranked correctly only when the crop was supplied and with low confidence. These failures indicate domain shift and missing classes; fixing them requires additional real-world training data and, for missing diseases, new output classes.

This model is a research aid, not a substitute for agronomist diagnosis.
