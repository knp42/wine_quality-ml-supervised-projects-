# 🍷 Wine Quality Classification — Supervised Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![Task](https://img.shields.io/badge/Task-Multiclass%20classification-6f42c1)
![Focus](https://img.shields.io/badge/Focus-Class%20imbalance-critical)

> Predicting the quality of red wine (score 3 → 8) from 11 physicochemical measurements — and investigating, step by step, **why a model can look good overall while completely failing on rare classes**.

---

## 📌 Table of contents

1. [Project overview](#-project-overview)
2. [Dataset](#-dataset)
3. [Methodology](#-methodology)
4. [Results](#-results)
5. [Class imbalance investigation](#-class-imbalance-investigation)
6. [Key insights](#-key-insights)
7. [How to reproduce](#-how-to-reproduce)
8. [Next steps](#-next-steps)
9. [Related projects](#-related-projects)

---

## 🎯 Project overview

| | |
|---|---|
| **Problem** | Multiclass classification — 6 quality classes (3, 4, 5, 6, 7, 8) |
| **Dataset** | UCI Wine Quality — red wine (1,599 samples, 11 numeric features) |
| **Models compared** | Logistic Regression · Random Forest · SVM |
| **Best model** | Random Forest (best on every metric) |
| **Main challenge** | Severe class imbalance — 82.5% of samples in just 2 classes |
| **Best weighted F1** | **0.671** (Random Forest + SMOTE) |

---

## 📊 Dataset

**Source:** [UCI Machine Learning Repository — Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) (Cortez et al., 2009)

**Features (11, all numeric, no missing values):**
fixed acidity · volatile acidity · citric acid · residual sugar · chlorides · free sulfur dioxide · total sulfur dioxide · density · pH · sulphates · alcohol

**Target:** `quality`, a sensory score given by wine experts.

### Class distribution — the core difficulty

| Quality | Samples | Share |
|:---:|---:|---:|
| 3 | 10 | 0.6% |
| 4 | 53 | 3.3% |
| **5** | **681** | **42.6%** |
| **6** | **638** | **39.9%** |
| 7 | 199 | 12.4% |
| 8 | 18 | 1.1% |
| **Total** | **1,599** | 100% |

➡️ Classes 5 and 6 alone represent **82.5%** of the data, while class 3 has only **10 samples in total** (8 in the training set).

---

## 🛠️ Methodology

```
EDA ──► Scaling ──► Stratified split ──► Training (3 models) ──► Multiclass evaluation
                                                                       │
                     Imbalance handling ◄── Hyperparameter tuning ◄────┘
```

1. **Exploratory Data Analysis** — distributions, correlations, target imbalance
2. **Preprocessing** — no missing values and only numeric features, so scaling only (`StandardScaler`)
3. **Stratified train/test split** (`stratify=y`) — keeps class proportions identical in train and test, which is critical when a class has only 10 samples
4. **Model training** — Logistic Regression, Random Forest, SVM
5. **Multiclass-adapted evaluation**
   - `f1_score(average='weighted')` instead of the binary default
   - `roc_auc_score(multi_class='ovr')` (one-vs-rest)
   - Per-class confusion matrix
   - 5-fold cross-validation
6. **Hyperparameter tuning** — `GridSearchCV`
7. **Class imbalance handling** — `class_weight='balanced'`, SMOTE, class regrouping

---

## 🏆 Results

### Model comparison

| Model | Result |
|---|---|
| Logistic Regression | Compared |
| SVM | Compared |
| **Random Forest** | ✅ **Best on all metrics** (accuracy, weighted F1, ROC-AUC) |

### Imbalance strategies (Random Forest)

| Strategy | Weighted F1 | Effect on minority classes |
|---|:---:|---|
| Baseline Random Forest | ~0.660 | Majority classes well predicted, rare classes missed |
| + `GridSearchCV` tuning | ~0.660 | ❌ No measurable gain |
| + `class_weight='balanced'` | ≈ baseline | ❌ No meaningful improvement on rare classes |
| **+ SMOTE oversampling** | **0.671** | ✅ Better detection of classes 4 and 7 — ❌ still fails on class 3 |
| Class regrouping (3 categories) | — | ❌ Rejected: "medium" still holds 82.5% of the data |

---

## 🔬 Class imbalance investigation

This is the heart of the project. Three mitigation strategies were tested **systematically**, then compared:

**1. Hyperparameter tuning (`GridSearchCV`)**
Minimal impact (F1 ~0.660 → ~0.660). Tuning optimizes the model, but it cannot create information that does not exist in the data.

**2. Class weighting (`class_weight='balanced'`)**
Penalizes errors on rare classes more heavily. No meaningful improvement here: with so few examples, the model has nothing solid to learn from, however much weight they get.

**3. SMOTE oversampling** — *best result*
Generates synthetic minority samples by interpolating between existing ones. F1 reached **0.671**, with better detection of the moderately rare classes (4 and 7). But it still failed on class 3: interpolating between only 8 real points does not produce a representative picture of that class.

**4. Class regrouping (low / medium / high) — tested and rejected**
Grouping 5 + 6 into "medium" still left **82.5%** of the data in one bucket. The regrouping only *relabels* the imbalance; it does not resolve it.

> **Conclusion:** No resampling or weighting technique can compensate for a genuine lack of real data in the rarest class.

---

## 💡 Key insights

- **Overall accuracy can hide total failure on minority classes.** Always inspect the per-class confusion matrix, not just the aggregate score.
- **Multiclass problems need adapted metrics:** weighted F1 and one-vs-rest ROC-AUC, not binary defaults.
- **Stratification is essential** when some classes have only a handful of samples; otherwise, a class may be missing from the test set altogether.
- **Tuning, weighting and oversampling each address imbalance differently**, and none of them replaces real data.
- **Business framing matters:** for a winery, failing to detect very poor (3) or excellent (8) wines is precisely the costly error. A model that is "82% right" on average may still be useless for that purpose.

---

## ▶️ How to reproduce

```bash
# 1. Clone the repository
git clone https://github.com/knp42/wine_quality-ml-supervised-projects-.git
cd wine_quality-ml-supervised-projects-

# 2. Install dependencies
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn ucimlrepo jupyter

# 3. Launch Jupyter and open the notebook
jupyter notebook
```

Load the data directly from UCI:

```python
from ucimlrepo import fetch_ucirepo
wine = fetch_ucirepo(id=186)
X, y = wine.data.features, wine.data.targets
```

---

## 🚀 Next steps

- [ ] Try gradient boosting models (XGBoost, LightGBM) with `class_weight` / `scale_pos_weight`
- [ ] Reframe as **ordinal regression**: quality is an ordered score, not independent categories
- [ ] Add the white wine dataset (4,898 samples) to get more examples of rare classes
- [ ] Interpret the model with **SHAP** to explain which chemical features drive quality
- [ ] Use macro-F1 and balanced accuracy to give more weight to rare classes in evaluation

---

## 🔗 Related projects

- [supervised-ml-projects](https://github.com/knp42/supervised-ml-projects) — Heart Disease, Titanic and Wine Quality classification
- [unsupervised-ml-projects](https://github.com/knp42/unsupervised-ml-projects) — unsupervised learning projects
- [Tableau-de-Bord-des-Ventes](https://github.com/knp42/Tableau-de-Bord-des-Ventes) — sales dashboard

---

## 🛠️ Tools

Python · pandas · NumPy · scikit-learn · imbalanced-learn (SMOTE) · matplotlib · seaborn

## 👤 Author

**Paulareine Kenfack** — Skills Improv (data career training)
Feedback and suggestions welcome. Feel free to open an issue!
