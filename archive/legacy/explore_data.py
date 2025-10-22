import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, KFold, cross_val_score

def load_csv_data(file_path):
    return pd.read_csv(file_path)

def explore_dataframe(df, name="DataFrame"):
    print(f"\n--- {name}: First 5 Rows ---")
    print(df.head())
    print(f"\n--- {name}: Data Types ---")
    print(df.dtypes)
    print(f"\n--- {name}: Missing Values ---")
    print(df.isnull().sum())

if __name__ == "__main__":
    USE_SMALL_DATA = False
    train_df = load_csv_data("train.csv")
    test_df = load_csv_data("test.csv")
    test_ids = test_df['ID'].copy()
    if 'ID' in train_df.columns:
        train_df = train_df.drop(columns=['ID'])
    if 'ID' in test_df.columns:
        test_df = test_df.drop(columns=['ID'])
    explore_dataframe(train_df, name="Train Data")
    explore_dataframe(test_df, name="Test Data")
    train_df = train_df.drop(columns=['country'])
    test_df = test_df.drop(columns=['country'])
    threshold = 0.2 * len(train_df)
    cols_to_drop = [col for col in train_df.columns if train_df[col].isnull().sum() > threshold]
    train_df = train_df.drop(columns=cols_to_drop)
    test_df = test_df.drop(columns=[col for col in cols_to_drop if col in test_df.columns])
    numeric_cols = train_df.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        if train_df[col].isnull().any():
            median = train_df[col].median()
            train_df[col] = train_df[col].fillna(median)
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(median)
    categorical_cols = train_df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if train_df[col].isnull().any():
            mode = train_df[col].mode()[0]
            train_df[col] = train_df[col].fillna(mode)
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(mode)
    train_df = train_df.drop(columns=['fullAddress', 'postcode', 'outcode'])
    test_df = test_df.drop(columns=['fullAddress', 'postcode', 'outcode'])
    train_df = pd.get_dummies(train_df, drop_first=True)
    test_df = pd.get_dummies(test_df, drop_first=True)
    train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)
    print("\n--- Train Data After Cleaning ---")
    print(train_df.info())
    print(train_df.head())
    print("\n--- Test Data After Cleaning ---")
    print(test_df.info())
    print(test_df.head())
    print("\n--- Statistical Summary (Train Data) ---")
    print(train_df.describe().T)
    figure_explanations = []
    important_features = [col for col in train_df.columns if col not in ['ID', 'price'] and train_df[col].dtype in ['float64', 'int64']]
    for idx, col in enumerate(important_features, 1):
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.hist(train_df[col], bins=30, color='skyblue', edgecolor='black')
        plt.title(f'Histogram of {col}')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.subplot(1, 2, 2)
        sns.boxplot(x=train_df[col], color='lightgreen')
        plt.title(f'Boxplot of {col}')
        plt.tight_layout()
        plt.show()
        desc = train_df[col].describe()
        skew = 'right' if desc['mean'] > desc['50%'] else 'left' if desc['mean'] < desc['50%'] else 'symmetric'
        outliers = ((train_df[col] < desc['25%'] - 1.5 * (desc['75%'] - desc['25%'])) | (train_df[col] > desc['75%'] + 1.5 * (desc['75%'] - desc['25%']))).sum()
        figure_explanations.append({
            'idx': idx,
            'title': f'Histogram and Boxplot of {col}',
            'col': col,
            'desc': desc,
            'skew': skew,
            'outliers': outliers
        })
    for fig in figure_explanations:
        print(f"\nFigure {fig['idx']}: {fig['title']}")
        print(f"  • What it shows: Distribution and spread of '{fig['col']}' in the training data.")
        print(f"  • How to read it: The x-axis is the value of '{fig['col']}', the y-axis is the frequency (histogram) or value (boxplot). Bars show how many houses have each value; the boxplot shows quartiles and outliers.")
        print(f"  • What it tells us: The distribution is {fig['skew']} skewed. There are {fig['outliers']} outliers. Median: {fig['desc']['50%']}, Mean: {fig['desc']['mean']:.2f}.")
        print(f"  • Why it matters: This helps us see if '{fig['col']}' has useful variation for predicting price, if there are many zeros or missing values, and if the feature might need transformation or special handling.")
    corr = train_df.corr(numeric_only=True)
    print("\n--- Correlation Matrix (Train Data) ---")
    print(corr)
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True)
    plt.title('Correlation Heatmap')
    plt.show()
    outlier_report = {}
    for col in important_features:
        q1 = train_df[col].quantile(0.25)
        q3 = train_df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = train_df[(train_df[col] < lower) | (train_df[col] > upper)][col]
        outlier_report[col] = len(outliers)
        if len(outliers) > 0:
            print(f"Feature '{col}' has {len(outliers)} outliers (using 1.5*IQR rule). Example values: {outliers.values[:5]}")
    print("\n--- Outlier Summary ---")
    print(outlier_report)
    X = train_df.drop(columns=['price'])
    y = np.log1p(train_df['price'])
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\nTrain shape: {X_train.shape}, Validation shape: {X_val.shape}")
    numeric_features = X_train.select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', drop='first'))
    ])
    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, numeric_features),
        ('cat', categorical_pipeline, categorical_features)
    ])
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    print(f"\nProcessed train shape: {X_train_processed.shape}, Processed val shape: {X_val_processed.shape}")
    try:
        from xgboost import XGBRegressor
        xgb_available = True
    except ImportError:
        xgb_available = False
    try:
        from lightgbm import LGBMRegressor
        lgbm_available = True
    except ImportError:
        lgbm_available = False
    def evaluate_model(name, model, X_val, y_val):
        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(np.expm1(y_val), np.expm1(preds)))
        mae = mean_absolute_error(np.expm1(y_val), np.expm1(preds))
        print(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}")
        return {'name': name, 'rmse': rmse, 'mae': mae}
    models = [
        ("Linear Regression", LinearRegression()),
        ("Ridge Regression", Ridge()),
        ("Lasso Regression", Lasso()),
        ("Decision Tree", DecisionTreeRegressor(random_state=42)),
        ("Random Forest", RandomForestRegressor(random_state=42)),
    ]
    if xgb_available:
        models.append(("XGBoost", XGBRegressor(random_state=42, verbosity=0)))
    elif lgbm_available:
        models.append(("LightGBM", LGBMRegressor(random_state=42)))
    results = []
    for name, model in models:
        print(f"\nTraining {name}...")
        model.fit(X_train_processed, y_train)
        result = evaluate_model(name, model, X_val_processed, y_val)
        results.append(result)
    print("\n--- Model Performance Summary (Validation Set) ---")
    for res in results:
        print(f"{res['name']}: RMSE={res['rmse']:.2f}, MAE={res['mae']:.2f}")
    rf_model = None
    for name, model in models:
        if name == "Random Forest":
            rf_model = model
            break
    if rf_model is not None:
        X_full = np.vstack([X_train_processed, X_val_processed])
        y_full = np.concatenate([y_train, y_val])
        rf_model.fit(X_full, y_full)
        X_test = test_df.copy()
        if 'ID' in X_test.columns:
            X_test = X_test.drop(columns=['ID'])
        X_test_processed = preprocessor.transform(X_test)
        rf_preds = rf_model.predict(X_test_processed)
        rf_preds = np.expm1(rf_preds)
        rf_submission = pd.DataFrame({
            'Id': test_ids,
            'price': rf_preds
        })
        assert len(rf_submission) == len(test_ids), f"Submission length {len(rf_submission)} does not match test set {len(test_ids)}"
        rf_submission.to_csv('submission_rf.csv', index=False)
        print("\nEarly Random Forest submission file 'submission_rf.csv' created. Head:")
        print(rf_submission.head())
    else:
        print("Random Forest model not found for early submission.")
    best_models = []
    for name, model in models:
        if name in ["Random Forest", "XGBoost", "LightGBM"]:
            best_models.append((name, model))
    param_grids = {
        "Random Forest": {
            "n_estimators": [50, 100],
            "max_depth": [None, 10, 20],
        },
        "XGBoost": {
            "n_estimators": [50, 100],
            "max_depth": [3, 6],
        },
        "LightGBM": {
            "n_estimators": [50, 100],
            "max_depth": [3, 6],
        },
    }
    tuned_results = []
    for name, model in best_models:
        print(f"\nTuning {name} with cross-validation...")
        param_grid = param_grids.get(name, {})
        if param_grid:
            search = GridSearchCV(model, param_grid, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1)
            search.fit(X_train_processed, y_train)
            best_model = search.best_estimator_
            print(f"Best params for {name}: {search.best_params_}")
            val_preds = best_model.predict(X_val_processed)
            rmse = np.sqrt(mean_squared_error(np.expm1(y_val), np.expm1(val_preds)))
            mae = mean_absolute_error(np.expm1(y_val), np.expm1(val_preds))
            print(f"{name} (tuned): RMSE={rmse:.2f}, MAE={mae:.2f}")
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(best_model, X_train_processed, y_train, cv=kf, scoring='neg_root_mean_squared_error')
            print(f"{name} (tuned) 5-Fold CV RMSE: {(-cv_scores).mean():.2f} ± {(-cv_scores).std():.2f}")
            tuned_results.append({'name': name, 'rmse': rmse, 'mae': mae, 'cv_rmse_mean': (-cv_scores).mean(), 'cv_rmse_std': (-cv_scores).std()})
        else:
            print(f"No hyperparameter grid for {name}, skipping tuning.")
    print("\n--- Tuned Model Performance Summary (Validation Set) ---")
    for res in tuned_results:
        print(f"{res['name']}: RMSE={res['rmse']:.2f}, MAE={res['mae']:.2f}, CV RMSE={res['cv_rmse_mean']:.2f} ± {res['cv_rmse_std']:.2f}")
    if 'tuned_results' in locals() and tuned_results:
        best_name = tuned_results[0]['name']
        for name, model in best_models:
            if name == best_name:
                best_model = model
                break
        X_full = np.vstack([X_train_processed, X_val_processed])
        y_full = np.concatenate([y_train, y_val])
        if 'search' in locals():
            best_model.set_params(**search.best_params_)
        best_model.fit(X_full, y_full)
        X_test = test_df.copy()
        if 'ID' in X_test.columns:
            X_test = X_test.drop(columns=['ID'])
        X_test_processed = preprocessor.transform(X_test)
        test_preds = best_model.predict(X_test_processed)
        test_preds = np.expm1(test_preds)
        submission = pd.DataFrame({
            'Id': test_ids,
            'price': test_preds
        })
        assert len(submission) == len(test_df), f"Submission length {len(submission)} does not match test set {len(test_df)}"
        submission.to_csv('submission.csv', index=False)
        print("\nSubmission file 'submission.csv' created. Head:")
        print(submission.head())
        submission.to_csv('submission_B.csv', index=False)
        print("Submission file 'submission_B.csv' also created.")
    else:
        print("No tuned model available for final prediction.")