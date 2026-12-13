# Classifying Relevant Prior Radiology Studies

## 1. Problem Framing

Radiologists frequently rely on prior imaging studies to provide clinical context, assess disease progression, and improve diagnostic accuracy. However, not all prior studies are equally useful. The goal of this project is to automatically classify whether a prior study is **relevant** to a current imaging study.

This is a **pairwise classification problem**, where each (current study, prior study) pair is labeled as relevant or not.

---

## 2. Baseline: Rule-Based Classifier

### Approach

The baseline system uses a deterministic scoring function based on three core signals:

- **Anatomy match** (strongest signal)
- **Modality compatibility**
- **Recency**

Each prior study is assigned a score:

score = 0.45 * anatomy + 0.35 * modality + 0.20 * recency


Additional logic:
- Strong penalties for mismatched anatomy
- Reduced scores for incompatible modalities
- Recency modeled with piecewise decay

### Strengths

- Very fast (microseconds per study)
- Fully interpretable
- Encodes clinical intuition directly

### Failure Modes

- **Brittle text matching** (regex limitations)
- **Coarse anatomy grouping**
- **Fixed weights across all cases**
- **No interaction modeling**

### Takeaway

A strong and interpretable baseline, but fundamentally limited by lack of learning.

---

## 3. Logistic Regression Model

### Approach

A logistic regression model was trained on features derived from the rule-based system:

- Final heuristic score
- Anatomy score
- Modality score
- Recency score
- Binary indicators (exact matches, incompatibility flags)

Other design choices:
- Group-aware splitting (by patient)
- Threshold tuned for F1 on out-of-fold predictions

### What Worked

- Learned better weighting of features
- Improved calibration vs fixed rules
- Threshold tuning enabled control over precision vs recall

### What Failed

- Performance limited by input features
- Cannot recover from feature extraction errors
- Linear model cannot capture feature interactions
- Redundant features reduce efficiency
- Recall varies noticeably across folds

### Takeaway

Improves over rules but is constrained by feature design and linearity.

---

## 4. XGBoost Model

### Approach

A gradient boosting model was trained using a richer feature set:

#### Feature Groups

1. **Embedding-based similarity**
   - Cosine similarity (ClinicalBERT)
   - Similarity gap and distribution features

2. **Heuristic features**
   - Anatomy, modality, recency

3. **Temporal features**
   - Days between studies
   - Recency indicators

#### Training Strategy

- GroupKFold cross-validation, grouped by patient
- Optuna hyperparameter tuning on training folds only
- Threshold chosen on out-of-fold predictions

---

### What Worked

- Captured semantic similarity beyond keyword matching
- Modeled nonlinear interactions
- Combined embeddings + heuristics effectively

---

### What Failed / Challenges

- Higher computational cost
- Risk of overfitting
- Reduced interpretability

---

### Takeaway

Best performance overall, but with increased complexity and lower transparency.

---

## 5. Radiologist Workflow Assumptions

A simplified model of how radiologists select prior studies:

1. **Anatomy filtering**
   - Same region = strong relevance signal

2. **Modality consideration**
   - Same modality preferred
   - Cross-modality sometimes useful

3. **Recency evaluation**
   - Recent studies prioritized
   - Older studies used for trends

4. **Contextual judgment**
   - Clinical indication
   - Disease-specific follow-up

---

## 6. Mapping Models to Workflow

| Clinical Step        | Rule-Based | Logistic Regression | XGBoost |
|---------------------|----------|---------------------|---------|
| Anatomy filtering   | Explicit | Weighted            | Nonlinear |
| Modality reasoning  | Hard-coded | Learned           | Context-dependent |
| Recency handling    | Fixed bins | Tuned weight      | Adaptive |
| Semantic similarity | None     | None               | Strong |
| Context awareness   | None     | Limited            | Moderate |

### Key Insight

- Rule-based ≈ explicit heuristics  
- Logistic regression ≈ calibrated heuristics  
- XGBoost ≈ learned clinical intuition  

---

## 7. Evaluation Metrics

### Metrics Definition

- **Accuracy**: Overall correctness
- **Precision**: Of predicted relevant priors, how many are truly relevant  
- **Recall**: Of all truly relevant priors, how many are retrieved  
- **F1 Score**: Balance between precision and recall  
- **Base Rate**: Fraction of relevant priors in dataset  

In this task:
- **Recall impacts clinical safety**
- **Precision impacts workflow efficiency**

---

## 8. Results

### Summary Table

Mean ± standard deviation over 5 folds. All three models are scored on the same `GroupKFold` folds, grouped by patient (27,614 labeled pairs, 249 patients, 23.8% relevant).

| Model               | Recall        | F1            | Precision     | Accuracy      |
|---------------------|---------------|---------------|---------------|---------------|
| Rule-Based          | 0.630 ± 0.093 | 0.630 ± 0.064 | 0.635 ± 0.053 | 0.828 ± 0.047 |
| Logistic Regression | 0.655 ± 0.075 | 0.720 ± 0.061 | 0.811 ± 0.090 | 0.884 ± 0.026 |
| XGBoost             | 0.759 ± 0.034 | 0.785 ± 0.038 | 0.816 ± 0.075 | 0.905 ± 0.016 |

**Why recall matters more than F1 here:** a missed relevant prior is invisible to the radiologist and can change the read, while an irrelevant one costs only a few seconds to dismiss; F1 weighs the two errors equally.

### Evaluation Protocol

- **Grouped by patient, not case.** Most prior studies appear in several cases of the same patient, so case-level folds would put near-duplicate pairs in both train and test.
- **Thresholds come from out-of-fold predictions.** Within each fold's training data, a 3-fold inner `GroupKFold` gives every row a probability from a model that never saw that patient. The threshold that maximizes F1 on those probabilities is then applied to the test fold. The rule-based model learns nothing and keeps its fixed 0.5 threshold.
- **XGBoost is tuned inside each fold**, so the test fold does not influence its hyperparameters.

Reproduce with `OMP_NUM_THREADS=1 python compare_models.py --data relevant_priors_public.json`. Per-fold results are in `results/cv_results.json`.

---

### Detailed Results

Counts are summed over the five test folds, so each labeled pair is counted once.

#### Rule-Based

TP=4102 TN=18759 FP=2288 FN=2465

- Lowest precision: over a third of the priors it flags are not relevant
- Also misses over a third of relevant priors, with the least consistent recall (0.48 to 0.70 across folds)

#### Logistic Regression

TP=4279 TN=20137 FP=910 FN=2288

- Far fewer false positives than the rules, with similar recall
- Precision close to XGBoost, but misses about a third of relevant priors

#### XGBoost

TP=4970 TN=20015 FP=1032 FN=1597

- Highest recall and F1 in all five folds
- Most consistent recall across folds
- Still misses about a quarter of relevant priors

---

## 9. Key Comparative Insights

1. **Tradeoff Patterns**
   - Rule-based → noisy, with no recall advantage to show for it
   - Logistic regression → much better precision, similar recall
   - XGBoost → similar precision to logistic regression, clearly better recall

2. **False Positives**
   - Logistic regression more than halves FP compared with the rules
   - XGBoost keeps FP at a similar level while finding more relevant priors

3. **Accuracy is misleading**
   - Inflated due to class imbalance
   - Recall and F1 are more meaningful, and recall matters most

4. **Best Overall Model**
   - XGBoost, because it leads on recall and F1 in every fold

---

## 10. Evaluation Framework, Insights, and Future Work

To ensure reproducibility, consistency, and rapid experimentation, a config-driven evaluation system was developed alongside the modeling approaches.

### Config-Driven Experiments

All experiments are defined using YAML configuration files. These configs specify:

- Model type (`rules`, `logreg`, `xgboost`)
- Hyperparameters
- Threshold tuning strategy
- Cross-validation settings

This design allows experiments to be modified and reproduced without changing code, enabling fast iteration and consistent comparisons across models.

### Unified Evaluation Script

A single evaluation script handles the full pipeline:

- Data loading  
- Model selection and execution  
- Training and inference  
- Metric computation  

`eval.py` scores one model on a single held-out split. `compare_models.py` scores all three on the same five folds and produces the results table. Both take their splits from `src/cv.py`, so all models are evaluated on the same patients.

### Key Design Components

**Model Registry**

    MODEL_RUNNERS = {}

Models are registered dynamically using decorators such as:

    @register_model("xgboost")
    @register_model("logreg")
    @register_model("rules")

This allows new models to be added without modifying core evaluation logic.

**Dynamic Dispatch**

    model_type = config["experiment"]["model_type"]

The model is selected at runtime via configuration, making the system flexible and extensible.

**Shared Evaluation Logic**

    def evaluate(data, predictions):

All models use the same evaluation function, ensuring:

- Consistent metric definitions  
- Fair comparisons  
- No duplicated evaluation logic  

**Standardized Outputs**

All models return results in a consistent structure:

    {
        "test_predictions": [...],
        "full_predictions": [...],
    }

This abstraction allows models to be interchangeable within the evaluation pipeline.

### Benefits of This Framework

- Reproducible experiments  
- Consistent and fair model comparisons  
- Easy extensibility for new models  
- Clear separation between modeling and evaluation logic  

### Key Insights

From both modeling and evaluation, several important patterns emerge:

- Anatomy is the dominant signal — errors here are rarely recoverable downstream  
- Recency is conditional — it matters primarily when anatomy is already relevant  
- Embeddings reduce brittleness by capturing semantic similarity beyond keywords  
- Rule-based scoring is a useful, interpretable baseline, but learned models beat it on precision without losing recall  
- Threshold tuning is critical — small changes significantly impact precision-recall tradeoffs  
- Evaluation design matters as much as modeling — poor splitting or inconsistent metrics can invalidate results  

### Future Improvements

**Modeling**
- Incorporate clinical indication into features  
- Explore ranking-based objectives instead of binary classification  
- Use transformer cross-encoders for pairwise reasoning  

**Features**
- Improve anatomy extraction using medical ontologies  
- Normalize procedure descriptions  
- Model longitudinal sequences of prior studies  

**Evaluation**
- Introduce human-in-the-loop validation  
- Perform stratified analysis by modality and anatomy  
- Use cost-sensitive metrics aligned with clinical impact  

### Final Takeaway

A key conclusion from this work is that evaluation infrastructure and experimental design are as important as the models themselves.

The combination of config-driven experimentation, unified evaluation logic, and group-aware validation is essential for producing reliable and clinically meaningful results.