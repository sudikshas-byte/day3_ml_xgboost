import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# -----------------------------
# 1. Load & Clean
# -----------------------------
df = pd.read_csv(r"C:\Users\sudiksha\Downloads\archive (7)\AirPassengers.csv")
df = df.rename(columns={"#Passengers": "Passengers"})

# -----------------------------
# 2. MORE & BETTER FEATURES
# (this is what improves RMSE the most)
# -----------------------------

# Lag features (past values)
for lag in [1, 2, 3, 6, 12]:          # 12 = same month last year!
    df[f"lag_{lag}"] = df["Passengers"].shift(lag)

# Rolling statistics (trend + smoothing)
df["rolling_mean_3"]  = df["Passengers"].shift(1).rolling(3).mean()
df["rolling_mean_6"]  = df["Passengers"].shift(1).rolling(6).mean()
df["rolling_mean_12"] = df["Passengers"].shift(1).rolling(12).mean()
df["rolling_std_3"]   = df["Passengers"].shift(1).rolling(3).std()

# Time features (seasonality)
df["Month"]  = pd.to_datetime(df["Month"])
df["month_num"]    = df["Month"].dt.month       # 1–12 (captures seasonality)
df["year"]         = df["Month"].dt.year        # captures upward trend
df["quarter"]      = df["Month"].dt.quarter     # Q1/Q2/Q3/Q4

df = df.dropna()

# -----------------------------
# 3. Features & Target
# -----------------------------
FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "rolling_mean_3", "rolling_mean_6", "rolling_mean_12", "rolling_std_3",
    "month_num", "year", "quarter"
]

X = df[FEATURES]
y = df["Passengers"]

# -----------------------------
# 4. Train-Test Split (no shuffle!)
# -----------------------------
split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -----------------------------
# 5. Better XGBoost Params
# -----------------------------
model = XGBRegressor(
    n_estimators=500,          # more trees
    learning_rate=0.05,        # slower = more precise
    max_depth=4,               # slightly deeper
    subsample=0.8,             # prevents overfitting
    colsample_bytree=0.8,      # prevents overfitting
    reg_alpha=0.1,             # L1 regularization
    reg_lambda=1.0,            # L2 regularization
    early_stopping_rounds=30,  # stops if no improvement
    random_state=42
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

# -----------------------------
# 6. Predict & Evaluate
# -----------------------------
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = np.mean(np.abs(y_test.values - y_pred))
mape = np.mean(np.abs((y_test.values - y_pred) / y_test.values)) * 100
r2   = 1 - np.sum((y_test.values - y_pred)**2) / np.sum((y_test.values - y_test.mean())**2)

print("=" * 40)
print("        MODEL PERFORMANCE")
print("=" * 40)
print(f"  RMSE : {rmse:.2f}  passengers")
print(f"  MAE  : {mae:.2f}  passengers")
print(f"  MAPE : {mape:.2f} %")
print(f"  R²   : {r2:.4f}")
print("=" * 40)

# -----------------------------
# 7. Results Table
# -----------------------------
results = pd.DataFrame({
    "Actual"   : y_test.values,
    "Predicted": np.round(y_pred, 1),
    "Error"    : np.round(np.abs(y_test.values - y_pred), 1)
})
print("\nSample Predictions:")
print(results.head(10).to_string(index=False))

# ----------------------------
# 8. Plots
# ----------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("XGBoost — Air Passengers Improved Model", fontsize=13, fontweight='bold')

# Plot 1: Actual vs Predicted
ax = axes[0]
ax.plot(y_test.values, label="Actual",    color='royalblue', marker='o', markersize=4)
ax.plot(y_pred,        label="Predicted", color='tomato',    marker='x', markersize=4)
ax.set_title(f"Actual vs Predicted  |  RMSE: {rmse:.2f}")
ax.set_xlabel("Time Step")
ax.set_ylabel("Passengers")
ax.legend(); ax.grid(True, alpha=0.3)

# Plot 2: Feature Importance
ax = axes[1]
fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
fi.plot(kind='barh', ax=ax, color='steelblue', edgecolor='navy')
ax.set_title("Feature Importance")
ax.set_xlabel("Score")
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig("airpassengers_improved.png", dpi=150, bbox_inches='tight')
plt.show()
print("\nPlot saved to airpassengers_improved.png")
