import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


class CustomLinearRegression:
    def __init__(self, *, fit_intercept=True):
        self.fit_intercept = fit_intercept
        self.coefficient = None
        self.intercept = None

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if self.fit_intercept:
            ones = np.ones((X.shape[0], 1))
            X_model = np.hstack((ones, X))
        else:
            X_model = X

        beta = np.linalg.inv(X_model.T @ X_model) @ X_model.T @ y

        if self.fit_intercept:
            self.intercept = beta[0]
            self.coefficient = beta[1:]
        else:
            self.intercept = 0
            self.coefficient = beta

    def predict(self, X):
        X = np.array(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        return self.intercept + X @ self.coefficient

    def r2_score(self, y, yhat):
        y = np.array(y, dtype=float)
        yhat = np.array(yhat, dtype=float)

        ss_res = np.sum((y - yhat) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        return float(1 - ss_res / ss_tot)

    def rmse(self, y, yhat):
        y = np.array(y, dtype=float)
        yhat = np.array(yhat, dtype=float)

        mse = np.mean((y - yhat) ** 2)
        return float(np.sqrt(mse))


f1 = [2.31, 7.07, 7.07, 2.18, 2.18, 2.18, 7.87, 7.87, 7.87, 7.87]
f2 = [65.2, 78.9, 61.1, 45.8, 54.2, 58.7, 96.1, 100.0, 85.9, 94.3]
f3 = [15.3, 17.8, 17.8, 18.7, 18.7, 18.7, 15.2, 15.2, 15.2, 15.2]
y = [24.0, 21.6, 34.7, 33.4, 36.2, 28.7, 27.1, 16.5, 18.9, 15.0]

X = np.array([f1, f2, f3]).T
y = np.array(y, dtype=float)

regCustom = CustomLinearRegression(fit_intercept=True)
regCustom.fit(X, y)
y_pred_custom = regCustom.predict(X)

regSci = LinearRegression(fit_intercept=True)
regSci.fit(X, y)
y_pred_sci = regSci.predict(X)

custom_rmse = regCustom.rmse(y, y_pred_custom)
custom_r2 = regCustom.r2_score(y, y_pred_custom)

sci_rmse = float(np.sqrt(mean_squared_error(y, y_pred_sci)))
sci_r2 = float(r2_score(y, y_pred_sci))

result = {
    "Intercept": float(abs(regSci.intercept_ - regCustom.intercept)),
    "Coefficient": np.abs(regSci.coef_ - regCustom.coefficient),
    "R2": float(abs(sci_r2 - custom_r2)),
    "RMSE": float(abs(sci_rmse - custom_rmse))
}

print(result)