"""Model fitting and scoring helpers."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def score_model(y_test, y_pred):
    """Q17: return R², MAE and RMSE for a set of predictions."""
    return {
        "R2": r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
    }


def fit_and_score(name, features, X_train, y_train, X_test, y_test):
    """Fit a linear regression on the given feature list and score it on the test set."""
    model = LinearRegression().fit(X_train[features], y_train)
    y_pred = model.predict(X_test[features])
    return model, {"model": name, "n_features": len(features), **score_model(y_test, y_pred)}


def baseline(y_train, y_test):
    """Model 0: predict the training mean for every movie."""
    y_pred = np.full(len(y_test), y_train.mean())
    return {"model": "Model 0: baseline (train mean)", "n_features": 0, **score_model(y_test, y_pred)}


def ols_summary(features, X_train, y_train):
    """Fit the same model in statsmodels to get coefficients and p-values."""
    return sm.OLS(y_train, sm.add_constant(X_train[features].astype(float))).fit()


def coef_table(ols_result):
    return (pd.DataFrame({"coef": ols_result.params, "p_value": ols_result.pvalues})
              .drop(index="const").sort_values("p_value").round(4))
