import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

def fit_ols_robustness(df, target_col, feature_cols):
    """
    Fits an OLS regression to predict ppl_diff from confounding factors.
    Controls for sentence length, fragmentation, etc.
    """
    X = df[feature_cols]
    y = df[target_col]
    
    # Standardize features for comparable coefficients
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
    X_scaled = sm.add_constant(X_scaled)
    
    model = sm.OLS(y, X_scaled)
    results = model.fit()
    
    return results

def get_stratified_bins(df, col, n_bins=3):
    """Creates quantile-based bins for a column."""
    try:
        return pd.qcut(df[col], q=n_bins, labels=['low', 'medium', 'high'][:n_bins])
    except ValueError:
        # Fallback if too few unique values
        return pd.cut(df[col], bins=n_bins, labels=['low', 'medium', 'high'][:n_bins])
