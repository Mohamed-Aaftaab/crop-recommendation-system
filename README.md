# 🌾 Crop Recommendation System
### Enhancing Farming Efficiency Using KNN and SVM Algorithms

> **Final Year B.E. Project** — Computer Science Engineering (AI Specialization)  
> Sathyabama Institute of Science and Technology, Chennai | June – August 2024  
> **Author:** Mohamed Aaftaab A | **Guide:** Dr. S. Nivetha, M.E., Ph.D.

---

## 🎯 Problem Statement

India's agricultural sector faces critical challenges — suboptimal crop yields, outdated farming practices, and financial instability among farmers. This system addresses these issues by providing **data-driven crop recommendations** based on soil nutrients and environmental conditions, helping farmers choose the most suitable crop for their land.

---

## 📊 Results

| Model | Accuracy | Kernel/Params |
|---|---|---|
| **SVM** | **98.18%** ✅ | Linear kernel |
| **KNN** | **97.95%** | k = 5 |

- 📦 Dataset: **2,200 real agricultural records**
- 🌱 Crops: **22 crop varieties**
- ⚡ Features: **7 soil & environment parameters**
- ⏱️ Prediction time: **< 1 second**

---

## 🔬 Sample Output

```
=======================================================
  Crop Recommendation — KNN vs SVM
=======================================================

✅ Dataset : 2200 records | 22 crops

⏳ Training KNN (k=5) ...
⏳ Training SVM (linear kernel) ...

────────────────────────────────────────
  KNN Accuracy : 97.95%
  SVM Accuracy : 98.18%
  Winner       : SVM ✅
────────────────────────────────────────

📋 Sample Predictions (using SVM):
  ✅ Predicted: rice       Actual: rice
  ✅ Predicted: mango      Actual: mango
```

---

## 🌱 Supported Crops (22)

`apple` `banana` `blackgram` `chickpea` `coconut` `coffee` `cotton` `grapes` `jute` `kidneybeans` `lentil` `maize` `mango` `mothbeans` `mungbean` `muskmelon` `orange` `papaya` `pigeonpeas` `pomegranate` `rice` `watermelon`

---

## 📋 Features Used

| Feature | Description | Unit |
|---|---|---|
| N | Nitrogen content in soil | kg/ha |
| P | Phosphorus content in soil | kg/ha |
| K | Potassium content in soil | kg/ha |
| temperature | Ambient temperature | °C |
| humidity | Relative humidity | % |
| ph | Soil pH value | — |
| rainfall | Annual rainfall | mm |

---

## 📁 Project Structure

```
crop-recommendation-system/
│
├── crop_recommendation.py    # Main training, evaluation & visualisation script
├── Crop_recommendation.csv   # Dataset — 2200 records, 22 crops, 7 features
├── outputs/                  # Auto-generated charts and confusion matrices
│   ├── 01_per_label_accuracy.png
│   ├── 02_precision.png
│   ├── 03_f1-score.png
│   └── 04_confusion_matrices.png
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
git clone https://github.com/MadCoder007/crop-recommendation-system.git
cd crop-recommendation-system
pip install -r requirements.txt
```

### Run

```bash
python crop_recommendation.py
```

Charts are saved automatically to the `outputs/` folder.

---

## 🔮 Make a Prediction

Use the built-in `predict_crop()` function in your own script:

```python
from crop_recommendation import predict_crop

# Example: soil data for a farm
crop = predict_crop(
    N=90, P=42, K=43,
    temperature=20.8,
    humidity=82.0,
    ph=6.5,
    rainfall=202.9,
    model="svm"   # or "knn"
)
print(f"Recommended crop: {crop}")
# Output: Recommended crop: rice
```

---

## 📈 Visualisations Generated

The script auto-generates 4 publication-quality charts:

1. **Per-Label Accuracy** — Accuracy of each model per crop class
2. **Precision Chart** — Precision comparison across all 22 crops
3. **F1-Score Chart** — F1 comparison across all 22 crops
4. **Confusion Matrices** — Side-by-side KNN vs SVM heatmaps

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3 |
| ML Algorithms | KNN, SVM (`scikit-learn`) |
| Data Processing | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| Environment | Jupyter Notebook / VS Code |

---

## 🏗️ System Architecture

```
Raw Dataset (CSV)
      │
      ▼
Data Preprocessing
  • Feature selection (7 parameters)
  • Train/Test split (80/20, stratified)
  • StandardScaler normalisation
      │
      ▼
Model Training
  ├── KNN (k=5)
  └── SVM (linear kernel)
      │
      ▼
Evaluation & Visualisation
  • Accuracy, Precision, F1-Score
  • Confusion matrices
  • Per-label accuracy charts
      │
      ▼
Prediction API (predict_crop())
```

---

## 🔮 Future Enhancements

- [ ] Integrate satellite imagery and IoT sensor data
- [ ] Deep learning models (CNN, LSTM) for improved accuracy
- [ ] Real-time weather API integration
- [ ] Web/mobile interface for farmers
- [ ] Multi-language support (Tamil, Hindi)
- [ ] Fertilizer ratio recommendations alongside crop suggestions

---

## 📄 Academic Context

This project was submitted as a **Final Year B.E. Project Report (Phase I)** in partial fulfillment of the requirements for the award of Bachelor of Engineering in Computer Science & Engineering with Specialization in Artificial Intelligence at Sathyabama Institute of Science and Technology (Category 1 University, NAAC A++).

---

## 👤 Author

**Mohamed Aaftaab A**  
📧 Aaftaabappu@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/mohamed-aaftaab) | [GitHub](https://github.com/MadCoder007) | [Portfolio](https://mohamed-aaftaab.github.io)
