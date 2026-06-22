"""Synthetic Credit Card Fraud dataset generator.

Mimics the statistical properties of the Kaggle Credit Card Fraud Detection
dataset (284,807 transactions, 492 frauds, 28 PCA features V1-V28 + Time + Amount).
"""

import numpy as np
import pandas as pd


def generate_synthetic_fraud_dataset(n_samples: int = 50_000, fraud_ratio: float = 0.0017,
                                     random_seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    n_fraud = max(int(n_samples * fraud_ratio), 100)
    n_legit = n_samples - n_fraud

    # PCA feature means/stds derived from public dataset statistics
    legit_means = np.zeros(28)
    legit_stds = np.array([1.95, 1.65, 1.52, 1.42, 1.38, 1.33, 1.24, 1.19,
                           1.10, 0.97, 0.88, 0.82, 0.74, 0.70, 0.61, 0.55,
                           0.48, 0.43, 0.37, 0.32, 0.28, 0.24, 0.20, 0.18,
                           0.16, 0.15, 0.13, 0.12])

    # Fraud transactions have shifted distributions on key features
    fraud_shifts = np.array([-3.0, 2.5, -2.1, 3.3, -1.8, 2.0, -0.5, 1.2,
                              -1.5, 0.8, -0.9, 1.1, -0.6, 0.7, -0.4, 0.5,
                              -0.3, 0.4, -0.2, 0.3, -0.1, 0.2, -0.1, 0.15,
                              -0.1, 0.1, -0.05, 0.05])

    legit_features = rng.normal(legit_means, legit_stds, size=(n_legit, 28))
    fraud_features = rng.normal(legit_means + fraud_shifts, legit_stds * 1.5, size=(n_fraud, 28))

    legit_amount = rng.lognormal(mean=3.5, sigma=1.5, size=n_legit)
    legit_amount = np.clip(legit_amount, 0.01, 25_000)

    fraud_amount = rng.lognormal(mean=4.5, sigma=1.8, size=n_fraud)
    fraud_amount = np.clip(fraud_amount, 0.01, 25_000)

    total = n_legit + n_fraud
    time_vals = np.sort(rng.uniform(0, 172_800, size=total))

    features = np.vstack([legit_features, fraud_features])
    amounts = np.concatenate([legit_amount, fraud_amount])
    labels = np.array([0] * n_legit + [1] * n_fraud)

    shuffle_idx = rng.permutation(total)
    features = features[shuffle_idx]
    amounts = amounts[shuffle_idx]
    labels = labels[shuffle_idx]

    cols = {f"V{i}": features[:, i - 1] for i in range(1, 29)}
    cols["Time"] = time_vals
    cols["Amount"] = amounts
    cols["Class"] = labels

    df = pd.DataFrame(cols)
    return df
