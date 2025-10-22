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

# Function: load_csv_data
# Purpose: Loads a CSV file into a pandas DataFrame.
# Input: file_path (str) - Path to the CSV file.
# Output: pd.DataFrame - DataFrame containing the loaded data.
def load_csv_data(file_path):
    """
    Loads a CSV file into a pandas DataFrame.
    Args:
        file_path (str): Path to the CSV file.
    Returns:
        pd.DataFrame: DataFrame containing the loaded data.
    """
    return pd.read_csv(file_path)

# Function: explore_dataframe
# Purpose: Displays the first few rows, data types, and missing value counts of a DataFrame for initial exploration.
# Input: df (pd.DataFrame) - The DataFrame to explore.
# Output: None (prints information to stdout)
def explore_dataframe(df, name="DataFrame"):
    """
    Displays the first few rows, data types, and missing value counts of a DataFrame.
    Args:
        df (pd.DataFrame): The DataFrame to explore.
        name (str): Name of the DataFrame (for display purposes).
    Returns:
        None
    """
    print(f"\n--- {name}: First 5 Rows ---")
    print(df.head())
    print(f"\n--- {name}: Data Types ---")
    print(df.dtypes)
    print(f"\n--- {name}: Missing Values ---")
    print(df.isnull().sum())

if __name__ == "__main__":
    # Set this flag to True to use only 50% of the data for faster testing
    USE_SMALL_DATA = False  # Always use full data for final submission

    # Load training and test data
    train_df = load_csv_data("train.csv")
    test_df = load_csv_data("test.csv")

    # Save test IDs for submission
    test_ids = test_df['ID'].copy()

    # Drop ID from train and test before any modeling/pipeline
    if 'ID' in train_df.columns:
        train_df = train_df.drop(columns=['ID'])
    if 'ID' in test_df.columns:
        test_df = test_df.drop(columns=['ID'])

    # Explore training data
    # Expectation: Output will show sample data, data types, and missing value counts
    explore_dataframe(train_df, name="Train Data")
    # Explore test data
    explore_dataframe(test_df, name="Test Data")

    # =============================
    # Block 2: Data Cleaning and Preprocessing
    # =============================

    # 1. Remove constant or irrelevant columns
    # Rationale: 'country' is constant and provides no useful information for prediction.
    train_df = train_df.drop(columns=['country'])
    test_df = test_df.drop(columns=['country'])

    # 2. Handle missing values
    # Strategy:
    # - Drop columns with >20% missing values (currentEnergyRating, bathrooms, livingRooms)
    #   Rationale: Too much missing data to impute reliably.
    # - Impute remaining missing values:
    #   - Numeric: median (robust to outliers)
    #   - Categorical: mode (most frequent value)
    threshold = 0.2 * len(train_df)
    cols_to_drop = [col for col in train_df.columns if train_df[col].isnull().sum() > threshold]
    train_df = train_df.drop(columns=cols_to_drop)
    test_df = test_df.drop(columns=[col for col in cols_to_drop if col in test_df.columns])

    # Impute numeric columns with median
    numeric_cols = train_df.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        if train_df[col].isnull().any():
            median = train_df[col].median()
            train_df[col] = train_df[col].fillna(median)
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(median)

    # Impute categorical columns with mode
    categorical_cols = train_df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if train_df[col].isnull().any():
            mode = train_df[col].mode()[0]
            train_df[col] = train_df[col].fillna(mode)
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(mode)

    # 3. Convert categorical variables to numeric
    # Strategy:
    # - Use One-Hot Encoding for nominal variables (e.g., propertyType, tenure)
    # - Drop 'fullAddress', 'postcode', 'outcode' as they are high-cardinality and not directly useful
    #   (unless feature engineering is planned)
    train_df = train_df.drop(columns=['fullAddress', 'postcode', 'outcode'])
    test_df = test_df.drop(columns=['fullAddress', 'postcode', 'outcode'])

    # One-Hot Encode remaining categoricals
    train_df = pd.get_dummies(train_df, drop_first=True)
    test_df = pd.get_dummies(test_df, drop_first=True)

    # Align columns in train and test (required after encoding)
    train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)

    # Final check after cleaning
    print("\n--- Train Data After Cleaning ---")
    print(train_df.info())
    print(train_df.head())
    print("\n--- Test Data After Cleaning ---")
    print(test_df.info())
    print(test_df.head())
    # TODO: Save cleaned data or proceed to modeling 

    # =============================
    # Block 3: Exploratory Data Analysis (EDA)
    # =============================

    # 1. Statistical summaries
    # Purpose: Understand central tendency and spread of features
    print("\n--- Statistical Summary (Train Data) ---")
    print(train_df.describe().T)

    # =============================
    # PATCH: Only plot for numeric (not boolean) columns
    # =============================
    # 2. Visualize important features and their distributions
    # Purpose: See distribution, skewness, and spot potential outliers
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
        # Collect info for explanations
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

    # After plotting, print explanations
    for fig in figure_explanations:
        print(f"\nFigure {fig['idx']}: {fig['title']}")
        print(f"  • What it shows: Distribution and spread of '{fig['col']}' in the training data.")
        print(f"  • How to read it: The x-axis is the value of '{fig['col']}', the y-axis is the frequency (histogram) or value (boxplot). Bars show how many houses have each value; the boxplot shows quartiles and outliers.")
        print(f"  • What it tells us: The distribution is {fig['skew']} skewed. There are {fig['outliers']} outliers. Median: {fig['desc']['50%']}, Mean: {fig['desc']['mean']:.2f}.")
        print(f"  • Why it matters: This helps us see if '{fig['col']}' has useful variation for predicting price, if there are many zeros or missing values, and if the feature might need transformation or special handling.")

    # 3. Correlation matrix and heatmap
    # Purpose: Find relationships between features and with house price
    corr = train_df.corr(numeric_only=True)
    print("\n--- Correlation Matrix (Train Data) ---")
    print(corr)
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True)
    plt.title('Correlation Heatmap')
    plt.show()

    # 4. Identify and comment on outliers
    # Purpose: Spot extreme values that may affect modeling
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

    # 5. Insights from EDA
    # TODO: Summarize key findings and their implications for modeling in the documentation file. 

    # =============================
    # Block 4: Build Data Pipeline and Train-Test Split
    # =============================

    # 1. Split training data into train/validation sets (80/20 split)
    # Purpose: To evaluate model performance on unseen data
    X = train_df.drop(columns=['price'])
    # LOG-TRANSFORM the target variable for regression
    y = np.log1p(train_df['price'])
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\nTrain shape: {X_train.shape}, Validation shape: {X_val.shape}")

    # 2. Build a reusable data pipeline
    # Identify column types
    numeric_features = X_train.select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    # Numeric pipeline: impute missing with median, then scale
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical pipeline: impute missing with mode, then one-hot encode
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', drop='first'))
    ])

    # Combine pipelines
    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, numeric_features),
        ('cat', categorical_pipeline, categorical_features)
    ])

    # Example: Fit and transform the training data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    print(f"\nProcessed train shape: {X_train_processed.shape}, Processed val shape: {X_val_processed.shape}")

    # The pipeline is reusable: use preprocessor.transform(X_test) for test data
    # TODO: Integrate this pipeline into the modeling workflow 

    # =============================
    # Block 5: Train Multiple Regression Models
    # =============================

    # Try to import XGBoost and LightGBM, fallback if not available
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

    # Helper function to evaluate models
    def evaluate_model(name, model, X_val, y_val):
        preds = model.predict(X_val)
        # Inverse log-transform for metrics
        rmse = np.sqrt(mean_squared_error(np.expm1(y_val), np.expm1(preds)))
        mae = mean_absolute_error(np.expm1(y_val), np.expm1(preds))
        print(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}")
        return {'name': name, 'rmse': rmse, 'mae': mae}

    # List of models to train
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

    # Print summary table
    print("\n--- Model Performance Summary (Validation Set) ---")
    for res in results:
        print(f"{res['name']}: RMSE={res['rmse']:.2f}, MAE={res['mae']:.2f}")
    # TODO: Add comments on which model performed best and why 

    # =============================
    # EARLY SUBMISSION: Random Forest Prediction Before Tuning
    # =============================
    # Find the trained Random Forest model
    rf_model = None
    for name, model in models:
        if name == "Random Forest":
            rf_model = model
            break
    if rf_model is not None:
        # Refit on all available training data (train + val)
        X_full = np.vstack([X_train_processed, X_val_processed])
        y_full = np.concatenate([y_train, y_val])
        rf_model.fit(X_full, y_full)
        # Prepare test data (robustly drop ID)
        X_test = test_df.copy()
        if 'ID' in X_test.columns:
            X_test = X_test.drop(columns=['ID'])
        X_test_processed = preprocessor.transform(X_test)
        rf_preds = rf_model.predict(X_test_processed)
        # Inverse log-transform for submission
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

    # =============================
    # Block 6: Model Tuning and Cross-Validation
    # =============================

    # 1. Select best-performing model(s) from previous block
    # For demonstration, let's assume Random Forest and XGBoost/LightGBM are best
    best_models = []
    for name, model in models:
        if name in ["Random Forest", "XGBoost", "LightGBM"]:
            best_models.append((name, model))

    # 2. Define hyperparameter grids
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
            # Evaluate on validation set
            val_preds = best_model.predict(X_val_processed)
            rmse = np.sqrt(mean_squared_error(np.expm1(y_val), np.expm1(val_preds)))
            mae = mean_absolute_error(np.expm1(y_val), np.expm1(val_preds))
            print(f"{name} (tuned): RMSE={rmse:.2f}, MAE={mae:.2f}")
            # K-Fold cross-validation on full training set
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(best_model, X_train_processed, y_train, cv=kf, scoring='neg_root_mean_squared_error')
            print(f"{name} (tuned) 5-Fold CV RMSE: {(-cv_scores).mean():.2f} ± {(-cv_scores).std():.2f}")
            tuned_results.append({'name': name, 'rmse': rmse, 'mae': mae, 'cv_rmse_mean': (-cv_scores).mean(), 'cv_rmse_std': (-cv_scores).std()})
        else:
            print(f"No hyperparameter grid for {name}, skipping tuning.")

    # 3. Compare tuned model performance with previous results
    print("\n--- Tuned Model Performance Summary (Validation Set) ---")
    for res in tuned_results:
        print(f"{res['name']}: RMSE={res['rmse']:.2f}, MAE={res['mae']:.2f}, CV RMSE={res['cv_rmse_mean']:.2f} ± {res['cv_rmse_std']:.2f}")
    # TODO: Document findings and improvements in the documentation file

    # =============================
    # FINAL: Generate Kaggle submission file
    # =============================
    if 'tuned_results' in locals() and tuned_results:
        best_name = tuned_results[0]['name']
        for name, model in best_models:
            if name == best_name:
                best_model = model
                break
        # Refit best model on all training data (train + val)
        X_full = np.vstack([X_train_processed, X_val_processed])
        y_full = np.concatenate([y_train, y_val])
        if 'search' in locals():
            best_model.set_params(**search.best_params_)
        best_model.fit(X_full, y_full)
        # Prepare test data (robustly drop ID)
        X_test = test_df.copy()
        if 'ID' in X_test.columns:
            X_test = X_test.drop(columns=['ID'])
        X_test_processed = preprocessor.transform(X_test)
        # Predict
        test_preds = best_model.predict(X_test_processed)
        # Inverse log-transform for submission
        test_preds = np.expm1(test_preds)
        # Create submission DataFrame
        submission = pd.DataFrame({
            'Id': test_ids,
            'price': test_preds
        })
        assert len(submission) == len(test_df), f"Submission length {len(submission)} does not match test set {len(test_df)}"
        submission.to_csv('submission.csv', index=False)
        print("\nSubmission file 'submission.csv' created. Head:")
        print(submission.head())
        # Also save as submission_B.csv
        submission.to_csv('submission_B.csv', index=False)
        print("Submission file 'submission_B.csv' also created.")
    else:
        print("No tuned model available for final prediction.")