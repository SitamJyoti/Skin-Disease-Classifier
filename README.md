# Edge-Based Skin Disease Classification Using Lightweight Deep Learning

A minor project that classifies skin conditions from clinical photos using lightweight convolutional neural networks (CNNs), and prepares the best small model for edge devices by exporting it to ONNX. Three lightweight CNNs are compared against a classical machine-learning baseline (XGBoost), at two input resolutions.

> **Disclaimer:** This is an academic screening aid, not a medical device. It must not be used for diagnosis or treatment decisions. Always consult a qualified dermatologist.

---

## Highlights

- **Dataset:** DermaCon-IN, 5,450 clinical images of Indian skin disorders (7 classes used here).
- **Models compared:** MobileNetV3-Small, EfficientNet-B0, ResNet18 (transfer learning from ImageNet) at 224 px and 288 px, plus an XGBoost baseline on hand-made colour and texture features.
- **Edge export:** MobileNetV3-Small (288 px) exported to ONNX, about 6.1 MB, a few milliseconds per image on a single CPU thread, with outputs matching PyTorch.
- **Honest negative result:** simple 8-bit post-training quantization shrank the model but destroyed its accuracy, so the FP32 ONNX model is the one used.

---

## Dataset

**DermaCon-IN** is a dermatology image dataset collected in outpatient clinics in South India: 5,450 images from about 3,000 patients, annotated by dermatologists.

- Paper: Madarkar et al., *DermaCon-IN: A Multi-concept Annotated Dermatological Image Dataset of Indian Skin Disorders for Clinical AI Research*, NeurIPS 2025 (Datasets and Benchmarks Track). arXiv: 2506.06099.
- The dataset is **not included in this repository**. Please obtain it from its original source and follow its licence and terms of use.

### Classes used (7)

`Acne`, `Contact Dermatitis`, `Eczema`, `Psoriasis` (psoriasis variants merged), `Scabies`, `Tinea` (Tinea Cruris, Corporis, Faciei and Steroid-Modified Tinea merged), `Vitiligo`.

The Tinea types were merged because they look very similar and were the largest source of confusion.

### Data split

- **Test set:** the official DermaCon-IN test split. It was checked to confirm that no patient appears in both the official train and test files.
- **Validation set:** about 25% of the official training data, split **by patient** so one patient's photos never appear on both sides. Used only to choose the best epoch.
- **Final sizes:** 1,609 train / 534 validation / 488 test images (roughly 61% / 20% / 19%).

| Class | Train | Val | Test |
|---|---|---|---|
| Acne | 123 | 25 | 33 |
| Contact Dermatitis | 88 | 24 | 35 |
| Eczema | 87 | 41 | 26 |
| Psoriasis | 157 | 33 | 37 |
| Scabies | 109 | 33 | 41 |
| Tinea | 681 | 252 | 205 |
| Vitiligo | 364 | 126 | 111 |

---

## Method

1. **Preprocessing:** resize (shorter side 256 for 224 px, 320 for 288 px), centre-crop, scale to 0-1, ImageNet normalization (mean 0.485, 0.456, 0.406; std 0.229, 0.224, 0.225).
2. **Augmentation (training only):** random resized crop, horizontal flip, rotation up to 15 degrees, colour jitter.
3. **Transfer learning:** ImageNet-pretrained backbone with a new 7-class output layer, all layers fine-tuned.
4. **Training:** AdamW (learning rate 3e-4), cosine learning-rate schedule, class-weighted cross-entropy to handle imbalance, mixed-precision on GPU, best epoch chosen by validation macro-F1.
5. **Baseline:** XGBoost on 118 hand-made features per image (colour statistics and histograms in RGB and HSV, plus edge-strength statistics).
6. **Evaluation:** accuracy, macro-averaged precision / recall (sensitivity) / F1, specificity, confusion matrices, parameters, and CPU inference time.

---

## Results (test set, 488 images)

Precision, recall, F1 and specificity are macro-averaged over the 7 classes. Recall equals the average sensitivity.

| Model | Accuracy | Precision | Recall | Macro-F1 | Specificity | Params (M) |
|---|---|---|---|---|---|---|
| EfficientNet-B0 @224 | 0.730 | 0.622 | 0.639 | 0.627 | 0.951 | 4.02 |
| EfficientNet-B0 @288 | 0.725 | 0.611 | 0.639 | 0.623 | 0.950 | 4.02 |
| ResNet18 @224 | 0.707 | 0.602 | 0.606 | 0.598 | 0.947 | 11.18 |
| MobileNetV3-Small @288 | 0.686 | 0.583 | 0.604 | 0.590 | 0.945 | 1.53 |
| ResNet18 @288 | 0.705 | 0.570 | 0.575 | 0.568 | 0.946 | 11.18 |
| MobileNetV3-Small @224 | 0.672 | 0.548 | 0.559 | 0.552 | 0.942 | 1.53 |
| XGBoost (hand-made features) | 0.498 | 0.289 | 0.316 | 0.295 | 0.899 | n/a |

Notes:

- Training was not seeded, so results vary by a few points between runs. Differences of a few hundredths between models are within this noise.
- Higher resolution (288 px) helped the lightweight models in repeated runs, but not ResNet18.
- The CNNs clearly beat the classical baseline, showing the value of learned image features.
- All models find Eczema and Contact Dermatitis hardest (often confused with each other and with Tinea).

---

## Edge deployment

- MobileNetV3-Small (288 px) exported to ONNX (opset 17). File size about **6.1 MB**; maximum output difference from PyTorch about 3e-6.
- CPU inference with ONNX Runtime: about 3.5 ms per image on a single CPU thread.
- **8-bit static quantization (tried, not used):** the INT8 model was about 3.5x smaller (about 1.8 MB) but accuracy collapsed to roughly chance level and it ran slower. MobileNetV3 is known to be sensitive to naive post-training quantization. Quantization-aware training is planned as future work.

---

## Repository contents

```
.
|-- notebook/            # Full Kaggle notebook with outputs (.ipynb)
|-- model/               # Exported ONNX model
|-- results/             # Model comparison table (Excel)
|-- app.py               # Streamlit demo (upload a photo, see predictions)
|-- preprocess.py        # Preprocessing used by the app
|-- requirements.txt
`-- README.md
```

Adjust this list to match the files you actually add.

---

## Run the demo app

```bash
pip install streamlit onnxruntime pillow numpy
streamlit run app.py
```

The app loads the ONNX model on the CPU, shows the top-3 predictions with probabilities, and displays a "low confidence" warning when the top probability is below a threshold. It also shows a permanent "not a medical diagnosis" notice.

---

## Limitations

- Small test set (488 images from a limited number of patients), so exact scores are uncertain.
- Eczema, Contact Dermatitis and Psoriasis remain difficult.
- Single dataset from one region; no external validation or skin-tone fairness analysis yet.
- Training was not seeded; results vary slightly between runs.
- Not clinically validated.

## Future work (major project)

- More disease classes, including the dataset's hierarchical labels and clinical metadata.
- Quantization-aware training and deployment on a real edge device (Raspberry Pi or mobile).
- Knowledge distillation from a larger teacher model.
- Explainability (heatmaps), calibrated confidence, and fairness analysis across skin tones.
- External validation on other datasets.

---

## Author

SitamJyoti, Student of SUIIT, 2027

Notebook (Kaggle): https://www.kaggle.com/code/sitamjyotisahoo/skindiseaseclassifier
