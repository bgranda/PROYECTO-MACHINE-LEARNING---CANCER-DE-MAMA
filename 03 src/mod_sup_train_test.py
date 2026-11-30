# Modelo Regresion lineal: extrapolable a los demás modelos

lm = LinearRegression()
lm.fit(X_train, y_train)

# Entrenamiento
y_pred_lm_train = lm.predict(X_train)

mae_lm_train = mean_absolute_error(y_train, y_pred_lm_train)
mape_lm_train = mean_absolute_percentage_error(y_train, y_pred_lm_train)
mse_lm_train = mean_squared_error(y_train, y_pred_lm_train)
rmse_lm_train = np.sqrt(mse_lm_train)
r2_lm_train = r2_score(y_train, y_pred_lm_train)

# Evaluacion

y_pred_lm_test = lm.predict(X_test)

mae_lm_test = mean_absolute_error(y_test, y_pred_lm_test)
mape_lm_test = mean_absolute_percentage_error(y_test, y_pred_lm_test)
mse_lm_test = mean_squared_error(y_test, y_pred_lm_test)
rmse_lm_test = np.sqrt(mse_lm_test)
r2_lm_test = r2_score(y_test, y_pred_lm_test)

# Modelo SVR - necesario escalar antes de entrenar

# Escalado
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Modelo SVR
svr = SVR(
    kernel='rbf',
    C=10,
    epsilon=0.1,
    gamma='scale'
)

svr.fit(X_train_scaled, y_train)

# Entrenamiento

y_pred_svr_train = svr.predict(X_train_scaled)

mae_svr_train = mean_absolute_error(y_train, y_pred_svr_train)
mape_svr_train = mean_absolute_percentage_error(y_train, y_pred_svr_train)
mse_svr_train = mean_squared_error(y_train, y_pred_svr_train)
rmse_svr_train = np.sqrt(mse_svr_train)
r2_svr_train = r2_score(y_train, y_pred_svr_train)

# Evaluación

y_pred_svr_test = svr.predict(X_test_scaled)

mae_svr_test = mean_absolute_error(y_test, y_pred_svr_test)
mape_svr_test = mean_absolute_percentage_error(y_test, y_pred_svr_test)
mse_svr_test = mean_squared_error(y_test, y_pred_svr_test)
rmse_svr_test = np.sqrt(mse_svr_test)
r2_svr_test = r2_score(y_test, y_pred_svr_test)

# Guardar modelos

with open("../04 models/01 baseline/linear_regression.pkl", "wb") as f:
    pickle.dump(lm, f)

# Guardar resultados métricas

os.makedirs("../04 models/03 results", exist_ok=True)

resultados_modelos = {

    "Linear Regression": {
        "MAE": mae_lm_test,
        "MAPE": mape_lm_test,
        "MSE": mse_lm_test,
        "RMSE": rmse_lm_test,
        "R2": r2_lm_test
    },

    "Random Forest": {
        "MAE": mae_rf_test,
        "MAPE": mape_rf_test,
        "MSE": mse_rf_test,
        "RMSE": rmse_rf_test,
        "R2": r2_rf_test
    },

    "Random Forest Regularized": {
        "MAE": mae_rfg_test,
        "MAPE": mape_rfg_test,
        "MSE": mse_rfg_test,
        "RMSE": rmse_rfg_test,
        "R2": r2_rfg_test
    },

    "Gradient Boosting": {
        "MAE": mae_gbr_test,
        "MAPE": mape_gbr_test,
        "MSE": mse_gbr_test,
        "RMSE": rmse_gbr_test,
        "R2": r2_gbr_test
    },

    "XGBoost": {
        "MAE": mae_xgb_test,
        "MAPE": mape_xgb_test,
        "MSE": mse_xgb_test,
        "RMSE": rmse_xgb_test,
        "R2": r2_xgb_test
    },

    "SVR": {
        "MAE": mae_svr_test,
        "MAPE": mape_svr_test,
        "MSE": mse_svr_test,
        "RMSE": rmse_svr_test,
        "R2": r2_svr_test
    },

    "Random Forest Hyperparametrized": {
        "MAE": 18.427,
        "MAPE": 54.06,
        "MSE": 502.805,
        "RMSE": 22.423,
        "R2": 0.059,
        "RMSE_CV": 22.577
    },

    "Gradient Boosting Hyperparametrized": {
        "MAE": 18.435,
        "MAPE": 54.13,
        "MSE": 504.781,
        "RMSE": 22.467,
        "R2": 0.056,
        "RMSE_CV": 22.582
    },

    "XGBoost Hyperparametrized": {
        "MAE": 18.404,
        "MAPE": 53.92,
        "MSE": 502.504,
        "RMSE": 22.417,
        "R2": 0.060,
        "RMSE_CV": 22.580
    },

    "SVR Hyperparametrized": {
        "MAE": 18.546,
        "MAPE": 55.70,
        "MSE": 514.670,
        "RMSE": 22.686,
        "R2": 0.037,
        "RMSE_CV": 22.674
    }
}

with open("../04 models/03 results/resultados_modelos.pkl", "wb") as f:
    pickle.dump(resultados_modelos, f)

print("Resultados guardados correctamente.")