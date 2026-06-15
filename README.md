# day3_ml_xgboost
Learning XGBoost algorithm 
# ✈️ Air Passengers Forecasting using XGBoost

## 📌 Overview
This project forecasts monthly airline passenger counts using the classic Air Passengers dataset.  
The problem is transformed from a time series task into a supervised machine learning problem using feature engineering.

An **XGBoost Regressor** is used to capture complex patterns, trends, and seasonality.

---

## 🧠 Key Idea
Instead of using traditional time series models (ARIMA/Prophet), we:
- Convert time series → supervised dataset
- Create lag + rolling + time-based features
- Train XGBoost for non-linear forecasting

---

## 📊 Dataset
- Air Passengers dataset
- Columns:
  - Month
  - #Passengers (renamed to Passengers)

---

## 🔧 Feature Engineering

### 🔁 Lag Features
- lag_1, lag_2, lag_3, lag_6, lag_12

### 📉 Rolling Features
- rolling_mean_3
- rolling_mean_6
- rolling_mean_12
- rolling_std_3

### 📅 Time Features
- month_num
- year
- quarter

---

## 🤖 Model Used
- XGBoost Regressor

### Parameters:
- n_estimators = 500  
- learning_rate = 0.05  
- max_depth = 4  
- subsample = 0.8  
- colsample_bytree = 0.8  
- reg_alpha = 0.1  
- reg_lambda = 1.0  
- early stopping enabled  

---

## 📈 Evaluation Metrics
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)
- R² Score

---

## 📊 Results
The model generates:
- Actual vs Predicted graph
- Feature importance plot
- Sample prediction table

Saved plot:


By
SUDIKSHA SURESH KUMAR
