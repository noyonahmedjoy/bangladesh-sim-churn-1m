# Bangladesh SIM Churn (1M) | Synthetic Telecom

**Subtitle:** 1,000,000 synthetic prepaid customers, 5 features, for churn prediction & ML

## About this dataset

About 1 in 5 prepaid mobile customers leaves their SIM and switches to
another operator. Can we spot who is about to leave, early enough to send
them a retention offer?

This dataset contains **1,000,000 fictional prepaid customers** described by
five simple features, with a label showing whether each customer churned.
It was built for teaching machine learning from scratch (Python + NumPy):
exploratory analysis, feature scaling, train/test splitting, and logistic
regression implemented by hand.

> This dataset was synthetically generated and does not reflect real-world
> data. It contains no real operator or customer data.

## File

| File | Rows | Columns |
|---|---|---|
| `sim_churn_1m.csv` | 1,000,000 | 6 (5 features + 1 label) |

No missing values. No duplicate customer IDs (there is no ID column, by
design, so the file loads straight into a NumPy array).

## Column descriptors

| Column | Type | Description (EN) | বিবরণ (BN) | Range |
|---|---|---|---|---|
| `tenure` | integer | Months the customer has used the SIM | কত মাস ধরে সিম চালাচ্ছেন | 1–72 |
| `recharge` | integer | Average monthly recharge (BDT) | মাসে গড়ে কত টাকা রিচার্জ করেন | 20–2,500 |
| `complaints` | integer | Complaints made to customer care | কাস্টমার কেয়ারে কয়বার অভিযোগ করেছেন | 0–8 |
| `inactive_days` | integer | Days since the last recharge | শেষ রিচার্জের পর কতদিন পার হয়েছে | 0–90 |
| `package` | binary | Has a monthly package (1 = yes) | মাসিক প্যাকেজ নেওয়া আছে কিনা (১ = আছে) | 0/1 |
| `churned` | binary (label) | Left the SIM (1 = churned) | সিম ছেড়ে দিয়েছেন কিনা (১ = চলে গেছেন) | 0/1 |

## Summary statistics

- Churned: **200,081 customers (20.0%)**; stayed: 799,919 (80.0%)
- Has a monthly package: 43.0% of customers
- Average tenure: 17.5 months · Average recharge: 391 BDT/month
- Average complaints: 0.95 · Average inactive days: 15.2

How churned customers differ from those who stayed (group means):

| Feature | Stayed | Churned |
|---|---|---|
| tenure (months) | 18.6 | 13.1 |
| recharge (BDT) | 412 | 304 |
| complaints | 0.84 | 1.43 |
| inactive_days | 10.9 | 32.2 |
| package (share) | 47% | 25% |

## Provenance

The data were generated with a seeded Python + NumPy script
(`generate_dataset.py --n 1000000`, seed 42) using plausible distributions for a
Bangladeshi prepaid market: right-skewed tenure and recharge, mostly
0–2 complaints with a small unhappy segment, and a mixture of recently
active and long-inactive customers. The churn label was sampled from a
logistic model in which tenure, recharge, and having a package reduce
churn risk, while complaints and inactivity increase it; the intercept
was calibrated so roughly 1 in 5 customers churns. Features are
correlated with each other (for example, package holders recharge at
least 200 BDT, and low spenders go inactive for longer), so the data
behave more like real customer data than independent random columns.

## Update frequency

Static teaching dataset. It will not be updated on a schedule; any future
version would be a new synthetic draw with a different seed or size,
released as a new dataset version.

## Suggested tasks

1. **EDA:** compare churned vs. stayed customers feature by feature.
2. **Baseline:** always predicting "stayed" is already ~80% accurate.
   Why is accuracy alone misleading here?
3. **Logistic regression from scratch** (NumPy only): standardize the
   features first — notice how different the scales of `recharge` and
   `package` are — then train with gradient descent.
4. **Threshold choice:** at a 0.5 threshold, precision is high but recall
   is low. If retention offers are cheap, what threshold would you pick?
5. **Interpretation:** which feature pushes churn risk up the most?

Reference check (80/20 stratified split, logistic regression from
scratch): test accuracy 85.3% vs. 80.0% majority-class baseline,
ROC-AUC 0.84, precision 0.73, recall 0.42 at threshold 0.5.

Smaller 5,000-row and 100,000-row versions of the same dataset exist for
classroom use. This 1,000,000-row version suits scale and benchmarking
experiments (mini-batch training, data loading, timing); with only five
discrete features it adds little new statistical information beyond the
100K version.

## Quick start (NumPy only)

```python
import numpy as np

data = np.loadtxt("sim_churn_1m.csv", delimiter=",", skiprows=1)
X, y = data[:, :5], data[:, 5]
print(X.shape, y.mean())  # (1000000, 5) 0.2001
```

## Limitations

Synthetic data reflect the assumptions built into the generator, not any
real operator's customers. Relationships are mostly linear in log-odds,
so flexible models have little extra to find. Because the features are
discrete and low-cardinality, many exact duplicate rows occur naturally
at this size (about 565,000 unique rows out of 1,000,000).
Do not use this dataset for real business decisions.

## License

CC BY 4.0 — free to use with attribution.
