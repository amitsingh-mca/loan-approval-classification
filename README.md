# 🏦 Loan Approval Classification

A machine learning project that predicts whether a loan application will be **approved** or **rejected**, with a Streamlit web app.

**Best model:** Random Forest · **Test accuracy:** 91.89% · **ROC-AUC:** 0.964

## explanation

A lender looks at details such as income, loan amount, interest rate and past defaults before deciding on a loan. This project shows a computer 31,500 past examples so it can learn that pattern. It then predicts the result for a new application.

A **Random Forest** is a group of many decision trees. Each tree gives its opinion, and the forest combines them into one answer.

## Benefits

- Gives an instant first-level decision
- Applies the same rules to every application
- Can help staff decide which applications need a closer look
- Shows which details influence the prediction most

This is a learning project and should not be used for real lending decisions.

## Dataset

`loan_data.csv` has 45,000 rows and 14 columns, with no missing values or duplicate rows. It matches the public *Loan Approval Classification Dataset* on [Kaggle](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data), which is **synthetic** data based on a credit risk dataset.

| Column | Meaning |
|---|---|
| `person_age` | Age |
| `person_gender` | Gender |
| `person_education` | Highest education |
| `person_income` | Annual income |
| `person_emp_exp` | Work experience (years) |
| `person_home_ownership` | Rent, own, mortgage or other |
| `loan_amnt` | Loan amount |
| `loan_intent` | Purpose of the loan |
| `loan_int_rate` | Interest rate (%) |
| `loan_percent_income` | Loan amount ÷ income |
| `cb_person_cred_hist_length` | Credit history length (years) |
| `credit_score` | Credit score |
| `previous_loan_defaults_on_file` | Past default (Yes/No) |
| `loan_status` | **Target:** 1 = approved, 0 = rejected |

About 22% of applications are approved and 78% rejected.

## Workflow

1. Exploratory data analysis
2. Train/test split: 70% / 30% (`random_state=42`)
3. Preprocessing: `StandardScaler` for numbers, `OneHotEncoder` for categories
4. Training five models inside scikit-learn pipelines
5. Saving the best pipeline with `pickle`
6. Streamlit app for predictions

## Model comparison

| Model | Test accuracy |
|---|---|
| **Random Forest** (100 trees, max depth 6) | **91.89%** |
| SVM | 91.37% |
| Decision Tree (max depth 6) | 91.13% |
| Logistic Regression (balanced) | 85.67% |
| Gaussian Naive Bayes | 73.27% |

## Random Forest results (13,500 test rows)

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Rejected (0) | 0.92 | 0.98 | 0.95 |
| Approved (1) | 0.91 | 0.70 | 0.79 |

| | Predicted rejected | Predicted approved |
|---|---|---|
| **Actually rejected** | 10,290 | 203 |
| **Actually approved** | 892 | 2,115 |

- Training accuracy is 92.20%, close to test accuracy, so there is little sign of overfitting.
- 5-fold cross-validation accuracy: **91.94%** (± 0.48).
- Always predicting "rejected" would score 77.73% on the test set, so compare 91.89% with that.

**Most important features:** previous loan default, loan-to-income ratio, interest rate, income and home ownership.

## Understanding the data: why loans are approved or rejected

I analysed all 45,000 rows to find out what separates approved loans from rejected ones. This is the most important section for understanding the model's behaviour.

### The big picture

- **22.2% approved** (10,000 loans) and **77.8% rejected** (35,000 loans).
- Half of the applicants (50.8%) have a previous default.
- Only a few columns really decide the outcome: previous default, loan as a share of income, interest rate, home ownership and income.

### Rule 1: a previous default means rejection

| Previous default | Applicants | Approval rate |
|---|---|---|
| Yes | 22,858 | **0%** |
| No | 22,142 | 45.2% |

Nobody with a previous default was approved. Any applicant with "Yes" is rejected by the model.

### Rule 2: among applicants with no default, these decide the result

All figures below are for applicants with no previous default.

| Factor | Lower approval rate | Higher approval rate |
|---|---|---|
| Loan as a share of income | up to 10%: **27.7%** | 30% to 40%: **89.9%** |
| Interest rate | up to 8%: **22%** | above 17%: **87%** |
| Home ownership | own: **19.2%**, mortgage: **27.4%** | rent: **58.0%** |
| Annual income | above 120,000: **21.2%** | under 30,000: **78.7%** |

Combined effects:

- Renters asking for at least 25% of their income at an interest rate of at least 12% were approved **99.3%** of the time (1,555 cases).
- Anyone asking for at least 30% of income at a rate of at least 14% was approved **94.5%** of the time (550 cases).
- Non-renters asking for under 15% of their income at under 12% interest were approved only **11.8%** of the time (3,955 cases).

### Columns that hardly matter

| Column | Approval rate by group |
|---|---|
| Gender | male 22.2%, female 22.2% |
| Education | between 21.8% and 22.9% for all five levels |
| Age | between 20.8% and 23.4% for all age groups |
| Work experience | between 20.5% and 23.8% |
| Credit history length | between 20.9% and 23.2% |

Approval rates are similar across gender and education, although this alone does not prove the model is fair. Credit score is also weak. Among applicants with no default, the median score of approved applicants (639) is slightly *lower* than that of rejected ones (655).

### Patterns that are the opposite of real banking

- **Lower income is approved more often.** A real bank prefers higher income.
- **Borrowing a larger share of income is approved more often.** A real bank sees this as riskier.
- **A higher interest rate goes with approval.** A real bank sees this as a high-risk loan.
- **Credit score has almost no effect.** A real bank puts it near the top.

### Why this happens

- **The data is synthetic.** It is a computer-generated version of a credit risk dataset, not real bank decisions. The patterns come from how it was generated.
- **The model learns the data faithfully.** It is not broken. It copies what the data shows, including the unusual parts.
- **Rejections are not all explained.** Of the 22,142 applicants with no default, 12,142 were rejected, and most of them borrow a small share of income at a low rate.
- **Do not use the model for real lending.** It would not behave like a real credit decision.

### Why the app often shows "Loan Rejected"

1. 78% of the training data is rejected, so rejection is the default answer.
2. Every applicant with a previous default is rejected.
3. Most "normal" inputs (a larger income, a small loan, a low rate, own or mortgage) look like the rejected group.

### Example that gets approved in the app

| Field | Value |
|---|---|
| Previous loan default | No |
| Home ownership | Rent |
| Annual income | 33,000 |
| Loan amount | 10,000 |
| Loan intent | Medical |
| Interest rate | 13% |
| Credit score | 680 |
| Experience | 1 year |

The model gives about an 83% chance of approval. Changing one value at a time from this example:

| Change | Result | Approval chance |
|---|---|---|
| Home ownership: Own | Rejected | 39% |
| Home ownership: Mortgage | Approved (borderline) | 51% |
| Loan amount: 3,000 | Rejected | 41% |
| Previous default: Yes | Rejected | 11% |

### How to explain this in an interview

> "When I tested the app, it rejected most inputs, so I analysed the data to find out why. Nobody with a previous default is approved. Among the rest, approvals are highest for renters borrowing a large share of their income at a high interest rate, and credit score hardly matters. That is the reverse of real banking. Gender, age and education made almost no difference. The dataset is synthetic, so the model is correctly learning the pattern in the data. For real use I would train on real lending data and handle the class imbalance and fairness issues."

Likely follow-up questions:

- **Is your model wrong?** No. It reproduces the data. The data itself is artificial.
- **How would you fix it?** Use real lending data, tune the decision threshold for recall, and check the model for fairness.
- **Which feature matters most?** Previous default, then loan share of income and interest rate.

## Limitations

- The model misses about 30% of applications that should be approved (recall 0.70).
- In this dataset, nobody with a previous default was approved. This makes many predictions easy. For applicants **without** a previous default, test accuracy is **83.52%**.
- The data is synthetic and its approval patterns are unlike real banking (see the section above), so results may not hold for real applicants.
- Gender is used as a feature, which would raise fairness concerns in real lending.
- The app often shows "Loan Rejected" because 78% of the training data is rejected and every applicant with a previous default is rejected.
- The data contains unrealistic values (age up to 144, experience up to 125 years).

## Project structure

```
├── app.py                    # Streamlit app
├── experiments.ipynb         # EDA and model training
├── loan_data.csv             # Dataset
├── best_model_pipeline.pkl   # Saved Random Forest pipeline
├── logo.png                  # App logo (optional)
├── requirements.txt          # Dependencies
└── README.md
```

## How to run

Requires Python 3.12.

```bash
python3.12 -m venv myenv
source myenv/bin/activate        # Windows: myenv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Future improvements

- Improve recall for approved loans by tuning the model or decision threshold
- Remove unrealistic values and test without gender
- Try boosting models such as XGBoost
- Show the approval probability in the app


## Author
**Amit Singh**, MCA student
- GitHub: [amitsingh-mca](https://github.com/amitsingh-mca)
- Email: amitsingh14082002@gmail.com
- LinkedIn: [Amit Singh](https://www.linkedin.com/in/amit-singh-81b5a02a4)