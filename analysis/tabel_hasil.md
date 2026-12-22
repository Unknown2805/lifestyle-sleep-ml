| Model | Pencarian | CV MAE baseline | CV MAE tuned | Test MAE | Test RMSE | Test R² | R² validasi berulang (5×5) | Parameter terbaik |
|---|---|---|---|---|---|---|---|---|
| CatBoost | RandomizedSearchCV | 0.2190 | 0.1832 | 0.2213 | 0.4585 | 0.7600 | 0.881 ± 0.065 | depth=3, iterations=300, l2_leaf_reg=0.5, learning_rate=0.086894 |
| Random Forest | RandomizedSearchCV | 0.1974 | 0.1959 | 0.1391 | 0.3208 | 0.8825 | 0.899 ± 0.060 | n_estimators=100, min_samples_leaf=1, max_features=1.0, max_depth=12 |
| Ridge Regression | GridSearchCV | 0.3087 | 0.3080 | 0.3064 | 0.4306 | 0.7884 | 0.870 ± 0.057 | alpha=0.5 |
