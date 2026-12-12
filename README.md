# Mortgage Approval & Denial Prediction: A Fair Lending Audit for AI4ALL

**Break Through Tech AI Studio · Fall 2026 · Team Fair Lending 1B**

We built and compared five machine learning models that predict whether a 2015 New York mortgage application will be approved or denied, then audited every model for bias across race, sex, and ethnicity, in partnership with **AI4ALL**.

---

### 👥 Team Members

| Name | GitHub Handle | Role | Contribution |
|------|---------------|------|--------------|
| Michelle Kelly | @MICHELLE-KELLY | Break Through Tech Fellow (Penn State) | Project framing and business context, fairness findings synthesis, README and presentation lead |
| Ahkar Min Hein | @AHKARMIN | Break Through Tech Fellow (UC Berkeley) | Shared training setup, hyperparameter tuning, baseline and tree-based models |
| Rudra Patel | @RUDRA1729 | Break Through Tech Fellow (UMass Amherst) | Model evaluation, fairness/bias audit, feature importance analysis |
| Thang Nguyen | @Quixowo | Break Through Tech Fellow (UC Berkeley) | Data understanding, cleaning, leakage removal, and feature engineering |
| David Taiwo Balogun | @BALOGUN-DAVID | Challenge Advisor (AI4ALL) | Project scope, milestones, and domain guidance |
| Hrushikesh Shetty | @HRUSHIKESH070902 | AI Studio Coach | Weekly coaching and project feedback |

---

## 🎯 Project Highlights

- Trained and tuned **5 model families** (Logistic Regression, Decision Tree, Random Forest, XGBoost, Neural Network) on **~314,000 labeled applications** with 97 engineered features.
- **Random Forest (balanced)** was the best overall model: **AUC-ROC 0.822** (beating our 0.80 target and the 0.792 logistic regression baseline), the highest denied-class F1 (0.595), and 77.3% accuracy.
- Found a **17 percentage-point gap** in true denial rates between Black and White applicants in the HMDA data. **Every model reproduced or widened it** (18–22 pp), even though race, sex, and ethnicity were **excluded** from the model inputs.
- Showed that **adding protected attributes increases bias** (Black–White gap rises from 20 to 24 pp) and that removing them is **not enough**, because features like lender, location, and income act as proxies.
- Delivered findings AI4ALL can use as concrete teaching and funder-facing evidence that models trained on historically biased data reproduce that bias.

---

## 👩🏽‍💻 Setup and Installation

### Repository structure

```
├── data/                     # Place the HMDA CSV here (not committed; see below)
│   └── models/               # Saved trained models
├── notebooks/                # Exploration, analysis, and fairness notebooks
│   ├── Data Understanding.ipynb
│   ├── Duplicates and Outliers.ipynb
│   ├── Feature_Engineering.ipynb
│   ├── Model_Analysis.ipynb
│   ├── Fairness_Analysis.ipynb
│   ├── Fairness_Analysis_Denials.ipynb
│   └── Fairness_Analysis_EER.ipynb
├── scripts/                  # Reproducible pipeline: cleaning, features, training, fairness eval
├── tests/                    # Unit tests (fairness evaluation)
├── docs/images/              # Figures used in this README
├── main.py                   # Runs the core pipeline end to end
└── requirements.txt
```

### Step-by-step

1. **Clone the repository**
   ```bash
    git clone https://github.com/Break-Through-Tech/Fair-Lending-1B-mortgage-approval-and-denial-prediction.git
    cd Fair-Lending-1B-mortgage-approval-and-denial-prediction
   ```
2. **Create a virtual environment and install dependencies** (Python 3.10+ recommended)
   ```bash
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
   ```

    Main libraries: pandas, numpy, scikit-learn, xgboost, keras/torch, matplotlib, joblib, kagglehub. The notebooks also need Jupyter (`pip install jupyter`).
3. **Download the data.** Get the [NY Home Mortgage dataset from Kaggle](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage) (~355 MB CSV) and save it as:
   ```
    data/ny_hmda_2015.csv
   ```

    The `data/` folder is git-ignored, so the raw file and every generated file stay on your machine.
4. **Run the core pipeline.** This builds EDA charts, engineers features, trains all five models (including Random Forest and the neural network), and runs the fairness evaluation:
   ```bash
    python main.py
   ```
5. **Run the tests**
   ```bash
    python -m pytest tests/
   ```
6. **Explore the analysis.** Open the notebooks in `notebooks/` (Jupyter, VS Code, or Google Colab) to reproduce the EDA, model comparison, and fairness charts.

---

## 🏗️ Project Overview

**Program context.** This project was completed as part of the **Break Through Tech AI Program**, through the **AI Studio** Challenge Project, with host company **AI4ALL**. Our Challenge Advisor was David Taiwo Balogun and our AI Studio Coach was Hrushikesh Shetty.

**Objective.** This is a supervised binary classification problem: we predict whether a mortgage application is approved or denied, then use those models to measure where and how bias shows up in lending decisions.

**Scope.**

- 2015 Home Mortgage Disclosure Act (HMDA) data for New York State
- One-to-four family homes only
- Applications that received a final decision (approved or denied)

**Goals.**

1. Train the best-fitting model to predict loan approvals, with a target of AUC-ROC ≥ 0.80 on a held-out test set.
2. Analyze model fairness and bias across identity groups (race, sex, ethnicity) by comparing each model's denial rates to the true rates in the data.

**Motivation and relevance to AI4ALL.** AI4ALL is a national nonprofit that opens AI careers to historically excluded talent through education and mentorship. Its mission rests on the idea that AI systems built without diverse perspectives produce biased outcomes. Mortgage lending is a high-stakes domain where that bias is easy to see and explain. Our Challenge Advisor shared that the findings will likely be used for internal learning, teaching material, and presentations to funders and partners. In particular, the project helps AI4ALL:

- Use a concrete bias and fairness analysis for discovery and policy conversations
- Understand current approval thresholds and how they could inform standards for lending decisions
- Show what goes wrong when AI/ML models are trained on historically biased data
- Highlight why human judgment still matters in data-driven decisions

---

## 📊 Data Exploration

### Dataset

| | |
|---|---|
| **Source** | HMDA public loan application data, 2015 New York subset, via [Kaggle](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage) |
| **Size** | 439,654 rows × 78 columns (~355 MB CSV) |
| **Structure** | Tabular. Each row is one mortgage application, with loan, applicant, co-applicant, lender, and census-tract details |
| **Types** | Mixed numeric (loan amount, income, tract statistics) and categorical codes (loan type, purpose, applicant race/sex/ethnicity) |
| **Limitations** | No credit score, debt-to-income, or loan-to-value. These are key factors in real underwriting, so they cap how much any model can explain. |

### Defining the target

The label (`action_taken`) uses seven numeric codes. We mapped them to a binary target, `is_approved`:

| Code | Meaning | Mapped to |
|------|---------|-----------|
| 1 | Loan originated | Approved (1) |
| 2 | Approved, not accepted | Approved (1) |
| 3 | Application denied | Denied (0) |
| 7 | Pre-approval request denied | Denied (0) |
| 4, 5, 6 | Withdrawn, closed as incomplete, loan purchased | Removed (no lending decision) |

After filtering, the data is **imbalanced: about 75% approved and 25% denied** (3 approvals for every denial). A model that approves everyone would score 75% accuracy, which is why accuracy alone is a misleading metric here.

### Preprocessing and cleaning

- **Dropped 25 columns:**
  - 6 leakage columns (populated after the decision; these would reveal the label)
  - 4 constant columns (e.g., year)
  - 9 mostly empty columns
  - 2 ID-like columns
  - 2 redundant columns
  - 2 text-label columns that duplicated numeric codes
- **Removed exact duplicate rows**, plus the redundant text `*_name` columns that repeat each numeric code.
- **Narrowed the scope:**
  - Kept one-to-four family homes only. Multifamily loans (4,677 rows) have no income and follow different underwriting.
  - Removed applicants with race code 7 ("not applicable", 2,833 rows). These are non-person applicants such as companies, and we study individual borrowers.
- **Removed leakage columns:** `denial_reason_`*, `rate_spread`, `purchaser_type`, and `hoepa_status`. These are only known after the decision; `hoepa_status`, for example, is set only on loans that were made.
- **Simplified geography:** used one-hot `county_code` instead of `msamd`, dropped `hud_median_family_income` and the tract number, and kept `tract_to_msamd_income`. Counties sit inside metro areas, and the HUD income has one value per metro area, so these columns only repeated the geography and made the model's coefficients unstable.
- **Encoded the lender:** there are 800+ lenders with very different approval rates, so one-hot encoding would be mostly empty. Instead, `respondent_id` became the **lender's smoothed approval rate** (target-encoded out-of-fold on the training split) plus a lender-frequency column.
- **Handled outliers:** capped income, loan amount, and loan-to-income at the training split's 1st/99th percentiles (the raw data has top-coded values like 9999 and 99999), then log-transformed them.
- **Engineered features:**
  - `income_missing`: flags the ~5% of applications with no reported income (median-imputed)
  - `has_co_applicant`: flags applications with a co-applicant
  - `loan_to_income`: loan amount relative to applicant income
- **Encoded and scaled:** one-hot encoding for categorical features and standard scaling for numeric ones.
- **Avoided test-set leakage:** every fitted step (caps, encoders, imputers, scaler) learns from the training rows only.
- **Kept protected attributes separate:**
  - Race, sex, and ethnicity were **removed from the default model inputs** and saved to `data/features/protected_*.csv` for the fairness audit.
  - Race is stored as one 0/1 column per race (applicant and co-applicant), so people who list several races are counted in each. There are also "not provided" and "2+ races" flags.
  - A second feature set that includes protected attributes lets us compare models trained with and without them.

**Key assumption:** `minority_population` (the share of minority residents in the census tract) stays in the inputs because it describes the location, not the applicant. We recognize it can still act as a proxy for race.

### EDA insights

- **Class imbalance** (75/25) made us use balanced class weights and focus on denied-class F1 rather than accuracy.
- **Denial rates already differ sharply by race in the raw data:** 39% of Black applicants were denied, compared with 22% of White applicants (a 17 pp gap). The female–male gap is much smaller: 26% vs. 24% (2 pp). These true rates are the baseline we measured every model against (shown as "True rate" in the fairness charts below).
- **Location features can stand in for race.** Given the history of redlining, geography (county, census tract) and tract demographics can encode race even when race itself is removed.
- **Leakage was the biggest early risk.** Several columns are only filled in after a decision is made. Including them gave unrealistically high scores, so they were removed before any modeling.

![Class balance](docs/images/class_balance.png)

*After filtering to approve/deny decisions, about three-quarters of applications are approved and one-quarter are denied. So, the accuracy alone is a weak metric.*

![Applicant income distribution](docs/images/income_distribution.png)

*Most applicants report income well below the top-coded extremes; we cap and log-transform income before modeling so a few very large values do not dominate.*

---

## 🧠 Model Development

### Why these models

| Model | Why we chose it |
|-------|-----------------|
| **Logistic Regression** | Standard baseline for binary classification; simple and easy to explain |
| **Decision Tree** | Interpretable rules; shows exactly which features drive a decision |
| **Random Forest** | Averages many trees, so it resists overfitting and captures complex thresholds better than one tree |
| **XGBoost** | Gradient boosting; consistently strong on tabular data |
| **Neural Network** | Feed-forward network; tests whether a non-linear, non-tree model picks up more signal |

Training several model types also let us ask whether bias depends on the algorithm or comes from the data itself.

### Shared training setup

All models were trained and tested under identical conditions so their results are directly comparable:

- **80/20 stratified train/test split:** 251,540 training and 62,885 test applications. Denials make up 25% of both splits.
- **97 features** for every model (after one-hot encoding), with **no race, sex, or ethnicity**.
- `class_weight='balanced'` to counter the 3:1 imbalance, so models don't simply learn to approve everyone.
- **Hyperparameter tuning with** `GridSearchCV`: 5-fold cross-validation scored on F1. For example, the logistic regression baseline searched `C` from 0.1 to 100 (L2 penalty, `lbfgs` solver) and selected `C=1`. The neural network used a two-stage search.
- **Tools:** Python, scikit-learn, XGBoost, Keras/PyTorch, pandas, matplotlib, VS Code, Jupyter, and GitHub Projects for task tracking.

### Why balanced class weights matter

![Random Forest balanced vs imbalanced confusion matrices](docs/images/rf_balanced_vs_imbalanced.png)

*Both Random Forests have the same AUC (0.822), but they behave very differently. Without balancing, the model reaches higher accuracy (81.2%) mostly by approving people: it catches only 40% of real denials. With balanced weights, it catches 67% of denials at a small cost in accuracy (77.3%). We used balanced weights for our main models.*

### Fairness evaluation

For each model, we compared **predicted denial rates by group** with the true denial rates in the test data. We focused on Black vs. White applicants, female vs. male, and Hispanic vs. non-Hispanic. We also retrained Random Forest **with** protected attributes included to measure their direct effect.

---

## 💻 Code Highlights

| File | What it does |
|------|--------------|
| `main.py` | Runs the full pipeline: duplicates → EDA charts → feature engineering → all model trainers (including Random Forest and the neural network) → fairness evaluation. |
| `scripts/eda_charts.py` | Writes simple EDA figures (class balance, income distribution) to `docs/images/` for the README |
| `scripts/duplicate_handler.py` | Drops exact duplicate rows and the redundant text `*_name` columns |
| `scripts/constant_column_handler.py` | Writes a copy of the data without constant columns (exploratory; later steps don't use it) |
| `scripts/outlier_handler.py` | Outlier analysis helper |
| `scripts/feature_engineering.py` | Builds the target, applies scope filters, removes leakage, target-encodes lenders, caps and logs outliers, imputes, encodes, scales, and writes the train/test feature sets (with and without protected attributes) |
| `scripts/logistic_regression_trainer.py` | Trains and tunes the logistic regression baseline |
| `scripts/decision_tree_trainer.py` | Trains and tunes the decision tree |
| `scripts/random_forest_classifier_trainer.py` | Trains and tunes the random forest (balanced, imbalanced, and with-protected-attributes variants) |
| `scripts/xgboost_trainer.py` | Trains and tunes XGBoost |
| `scripts/neural_network_trainer.py` | Trains the feed-forward neural network with a two-stage hyperparameter search |
| `scripts/fairness_eval.py` | Computes denial rates and gaps by race, sex, and ethnicity for each model |
| `tests/test_fairness_eval.py` | Unit tests for the fairness evaluation functions |
| `notebooks/Fairness_Analysis*.ipynb` | Fairness charts, denial-rate comparisons, and error-rate (EER) analysis |
| `notebooks/Model_Analysis.ipynb` | Model comparison and feature importance |

---

## 📈 Results & Key Findings

### Model performance (test set)

| Model | Accuracy | F1 (approved) | F1 (denied) | Macro F1 | AUC-ROC | Share denied |
|-------|---------:|--------------:|------------:|---------:|--------:|-------------:|
| Logistic Regression (baseline) | 0.734 | 0.809 | 0.565 | 0.687 | 0.792 | 36.1% |
| Decision Tree | 0.739 | 0.813 | 0.571 | 0.692 | 0.801 | 35.7% |
| **Random Forest (balanced)** | **0.773** | **0.842** | **0.595** | **0.719** | **0.822** | **31.1%** |
| Random Forest (imbalanced) | 0.812 | 0.883 | 0.516 | 0.700 | 0.822 | 13.9% |
| Random Forest (balanced, with protected attributes) | 0.775 | 0.844 | 0.593 | 0.719 | 0.821 | 30.4% |
| XGBoost | 0.773 | 0.844 | 0.583 | 0.714 | 0.808 | 29.6% |
| Neural Network | 0.811 | 0.882 | 0.529 | 0.705 | 0.818 | 15.1% |

![Model accuracy comparison](docs/images/model_metrics.png)

*AUC is close across models (0.79–0.82), and all models beat the 0.80 target except the logistic regression baseline (0.792). The Neural Network and imbalanced Random Forest have the highest accuracy, but only because they deny far fewer applicants (14–15%) than the real rate (25%). Their denied-class F1 is the lowest. **Balanced Random Forest** gives the best trade-off: the highest AUC and denied F1, and the second-highest accuracy among the five main models.*

### Bias findings

![Denial rates by race across models](docs/images/denial_rate_race.png)

*In the real data, Black applicants were denied 17 pp more often than White applicants. Every model reproduced or widened that gap (18–22 pp), even though none of them could see race. The logistic regression baseline widened it the most (+22 pp).*

![Denial rates by sex across models](docs/images/denial_rate_sex.png)

*The real female–male gap is small (2 pp), but every model widened it to 3–7 pp.*

![Gap with vs. without protected attributes](docs/images/protected_vs_unprotected.png)

*Random Forest denial-rate gaps with and without protected columns. Adding race, sex, and ethnicity as inputs makes the race gap larger (20 → 24 pp) and the ethnicity gap larger (8 → 11 pp). Removing them still leaves most of the gap, so excluding protected attributes is not enough on its own.*

![Feature importance](docs/images/feature_importance.png)

*What the models rely on most. The lender's usual approval rate (the target-encoded lender feature) dominates (41–54% of total reliance), followed by loan purpose and loan-to-income ratio. Lender and county are the features most likely to carry indirect information about race.*

### Summary

1. **Best model:** Random Forest (balanced). It has the highest AUC (0.822) and denied-class F1 (0.595) and the second-highest accuracy, and it beat our 0.80 AUC target. Decision Tree and Neural Network were the next strongest when we weighed both performance and fairness.
2. **Bias exists in the data, and models amplify it.** The Black–White denial gap went from 17 pp in the data to 18–22 pp in model predictions. The female–male gap went from 2 pp to 3–7 pp.
3. **Removing protected columns is not enough.** Including them adds bias, but even without them the gap persists through proxy features such as lender, location, and income.

---

## 💬 Discussion and Reflection

**What worked**

- **Understanding the domain first.** Learning how mortgage decisions and HMDA codes work determined which columns to drop, how to define the label, and how to interpret results.
- **A shared setup for every model** (same split, features, class weighting, and tuning) made performance and fairness comparisons apples-to-apples.
- **Balanced class weights** raised the share of real denials caught from 40% to 67% for Random Forest without changing AUC.

**What didn't work, and why**

- **Accuracy was misleading.** Because of the 75/25 imbalance, a model can look strong just by approving almost everyone. The Neural Network's 81% accuracy comes mostly from under-predicting denials.
- **Leakage inflated early results.** Several columns are filled in only after a decision is made. We had to find and remove them before trusting any metric.
- **Missing underwriting data limited performance.** Without credit score, debt-to-income, or loan-to-value, AUC plateaued around 0.82 regardless of model complexity.
- **"Fairness through unawareness" failed.** Dropping race did not remove racial disparities, because other features carry the same information.

**Lessons learned**

- **Bias and fairness are different things.** Bias is the measurable gap between groups. Fairness is a judgment about whether that gap is acceptable, and by what standard.
- **Proxy discrimination is real.** Income, location, and lender choice can encode protected information, even when protected attributes are removed.

---

## 🚀 Next Steps

- **Find the proxies.** Train on different feature subsets to identify which features are acting as stand-ins for race.
- **Mitigate bias.** Try reweighting training data, group-specific thresholds, or constraints that equalize error rates (equalized odds) across demographic groups, and measure the accuracy trade-off.
- **Test the target definition.** We currently count preapproval denials (code 7) as denials. A preapproval is an earlier, property-free credit check, and approved preapprovals aren't recorded the same way. We'd re-run the pipeline with code 7 excluded, so every record is a decision on a full application, and compare how the metrics and fairness gaps change.
- **Extend over time.** Apply the same pipeline to other HMDA years to see whether gaps are shrinking or growing.
- **Study the regulations.** Dig into HMDA reporting rules and fair-lending standards to inform which fairness definition best fits lending.
- **Add richer data** where available (e.g., debt-to-income and loan-to-value in post-2018 HMDA releases) to separate legitimate risk factors from disparities.
- **Publish.** Write up the methods and findings as a research paper or AI4ALL teaching case study.

---

## 📝 License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT). 

---

## 📄 References

- Consumer Financial Protection Bureau, [Home Mortgage Disclosure Act (HMDA) data](https://www.consumerfinance.gov/data-research/hmda/)
- Kaggle, [New York Home Mortgage dataset (jboysen)](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [XGBoost documentation](https://xgboost.readthedocs.io/)

---

## 🙏 Acknowledgements

Thank you to our Challenge Advisor **David Taiwo Balogun** and **AI4ALL** for the project and guidance, to our AI Studio Coach **Hrushikesh Shetty** for his support throughout the semester, and to **Break Through Tech AI** for making this experience possible.
