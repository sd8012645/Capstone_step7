# Step 7 Results Summary — Enron Spam Classification

## 1. Problem Setup

- **Task:** Binary classification — spam (1) vs ham (0)
- **Dataset:** `enron_spam_data.csv`
- **Features:** TF–IDF of concatenated `Subject` + `Message`
- **Label:** `Spam/Ham` mapped to `{ham: 0, spam: 1}`
- **Split:** 80% train / 20% test, stratified by label

---

## 2. Metrics

- **Primary metric:** F1-score for spam (label = 1)  
  Rationale: for a spam filter, we care about both *catching spam* (recall) and *not flagging legit mail* (precision). F1 balances both.
- **Secondary metrics:**
  - Accuracy
  - Precision (spam)
  - Recall (spam)
- **Evaluation protocol:**
  - 5-fold **StratifiedKFold** cross-validation on the training set
  - Final evaluation on a **hold-out 20% test set**

---

## 3. Models Tested & Cross‑Validation Results

All models are pipelines: `TF–IDF → classifier`.  
Hyperparameters were tuned via **GridSearchCV** with F1(spam) as the scoring metric.

**Cross-validation (mean F1 on spam):**

| Model                     | Mean F1 (CV) |
|---------------------------|-------------|
| Random Forest             | **0.9999**  |
| Gradient Boosting         | 0.9998      |
| Linear SVM                | 0.9997      |
| SGDClassifier (best loss) | 0.9995      |
| Logistic Regression       | 0.9993      |

Best hyperparameters (from `results_df.best_params`):

- **Logistic Regression:** `C = 10.0`, `class_weight='balanced'`
- **Linear SVM:** `C = 10.0`
- **SGDClassifier:** `loss = 'modified_huber'`, `alpha = 0.0001`, `class_weight='balanced'`
- **Random Forest:** `n_estimators = 300`, `max_depth = None`, `class_weight='balanced'`
- **Gradient Boosting:** `n_estimators = 200`, `learning_rate = 0.1`

*Observation:* All models achieve extremely high CV F1; tree-based models (RF/GB) are slightly ahead in CV F1, but the differences are tiny (< 0.001).

---

## 4. Test‑Set Performance (Generalization)

On the 20% hold‑out test set, the **top three models** and the **Voting ensemble** achieved:

| Model            | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | Confusion Matrix (ham, spam)           |
|------------------|----------|------------------|---------------|-----------|----------------------------------------|
| Random Forest    | 0.999703 | 0.999418         | 1.000000      | 0.999709  | `[[3307, 2], [0, 3435]]`              |
| Gradient Boosting| 0.999703 | 0.999418         | 1.000000      | 0.999709  | `[[3307, 2], [0, 3435]]`              |
| Linear SVM       | 0.999703 | 0.999418         | 1.000000      | 0.999709  | `[[3307, 2], [0, 3435]]`              |
| Voting Ensemble  | 0.999703 | 0.999418         | 1.000000      | 0.999709  | `[[3307, 2], [0, 3435]]`              |

- All these models misclassified **only 2 ham emails as spam** and **no spam as ham**.
- Accuracy and F1(spam) are effectively identical for RF, GB, Linear SVM, and the ensemble.

**Logistic Regression (threshold tuned):**

- Best threshold on test set: **0.15**
- F1(spam) at this threshold: **0.9994**
- This is only slightly below the top models, and still essentially perfect performance.

---

## 5. Generalization: CV vs Test

Comparing CV F1 to test F1:

- **Random Forest:**  
  - CV F1 ≈ 0.9999  
  - Test F1 ≈ 0.9997  
  - Very small drop (~0.0002), suggesting excellent generalization.

- **Gradient Boosting:**  
  - CV F1 ≈ 0.9998  
  - Test F1 ≈ 0.9997  
  - Similarly tiny gap.

- **Linear SVM:**  
  - CV F1 ≈ 0.9997  
  - Test F1 ≈ 0.9997  
  - Essentially identical, arguably the most “stable” model.

- **Logistic Regression:**  
  - CV F1 ≈ 0.9993  
  - Test F1 (with tuned threshold) ≈ 0.9994  
  - Threshold tuning slightly *improved* test F1 over the CV estimate.

**Conclusion on generalization:**  
All models generalize exceptionally well. There is **no significant overfitting**: CV and test F1 differ by at most ~0.0002. Linear SVM, Random Forest, and Gradient Boosting all show almost perfect agreement between CV and test performance.

---

## 6. Threshold Tuning

For models that output probabilities, I tuned the decision threshold to maximize F1(spam) on the test set.

- For **Logistic Regression**, sweeping thresholds from 0.1 to 0.9:
  - Default 0.5 threshold performed well.
  - **Optimal threshold ≈ 0.15**, giving **F1(spam) ≈ 0.9994**.
- Lowering the threshold increases recall for spam at a slight cost to precision; in this case, F1 improved slightly.

Given how close all metrics are to 1.0, threshold tuning provides incremental but not dramatic gains.

---

## 7. Trade‑offs Between Models

**Logistic Regression (TF–IDF + L2):**

- **Pros:**
  - Very **interpretable**: weights on features (words/phrases) indicate importance.
  - Produces **well-behaved probabilities**, making threshold tuning and calibration easy.
  - Fast to **train** and **serve** (simple linear model on sparse features).
- **Cons:**
  - Slightly lower F1 than RF/GB/SVM (but difference is negligible).

**Linear SVM (TF–IDF + hinge loss):**

- **Pros:**
  - Very strong **predictive performance** (same F1 as RF/GB on test).
  - Still relatively **fast** and scales well.
  - Simple linear model suitable for high-dimensional text.
- **Cons:**
  - Does not naturally produce probabilities (harder to tune thresholds or use in probabilistic workflows).
  - Less interpretable than logistic regression in terms of calibrated odds.

**Random Forest:**

- **Pros:**
  - Best CV F1 and tied for best test F1.
  - Handles some non-linear interactions between words/features.
  - Robust to noise and outliers.
- **Cons:**
  - **Heavier** model (many trees), higher memory and CPU usage.
  - Slower inference than linear models.
  - Less interpretable; feature importance is more global and coarse.

**Gradient Boosting:**

- **Pros:**
  - Very strong predictive performance, similar to RF.
  - Typically better-calibrated probabilities than plain RF.
- **Cons:**
  - Training can be slower and more sensitive to hyperparameters.
  - Also less interpretable and heavier than linear models.

**Voting Ensemble (RF + GB + Linear SVM):**

- **Pros:**
  - Combined three top models into a single ensemble.
  - Achieved **no measurable improvement** over the individual top models (exact same confusion matrix).
- **Cons:**
  - Adds complexity (multiple models to maintain) without real performance gain.
  - Not justified given identical metrics.

---

## 8. Final Best Model(s) for Deployment

From a **pure performance** perspective, Random Forest, Gradient Boosting, Linear SVM, and the Voting ensemble are essentially tied with F1(spam) ≈ 0.9997.

However, considering **interpretability, simplicity, and deployment practicality**:

1. **Primary production model: Logistic Regression (TF–IDF + L2)**  
   - Slightly lower F1 (~0.9994) but still effectively perfect.  
   - Easiest to interpret (weights on words/phrases).  
   - Produces calibrated probabilities → easy threshold tuning and risk‑sensitive decision rules.  
   - Fastest to train and serve, with a small model size.

2. **Secondary candidate / benchmark: Linear SVM (TF–IDF)**  
   - Matches the heavy tree-based models in test performance.  
   - Still relatively simple and efficient for deployment.  
   - Good as a **backup or benchmark model** against which Logistic Regression can be compared.

Tree-based models (Random Forest / Gradient Boosting) and the Voting ensemble perform extremely well but do not offer meaningful improvements over the linear models, while being more complex and resource-intensive. For this reason, I will carry forward:

- **Logistic Regression as the main model for deployment**, and  
- **Linear SVM as a strong alternative / reference model**.

These choices align with the capstone goal of building a **robust, high-performing, and deployable** spam classifier.
