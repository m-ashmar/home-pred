import pytest
import pandas as pd
from explore_data import load_csv_data, explore_dataframe
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for tests
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Test: load_csv_data
# Purpose: Ensure the function loads a CSV file and returns a DataFrame.
# Input: Path to a valid CSV file (e.g., 'train.csv').
# Output: A pandas DataFrame with data from the CSV.
def test_load_csv_data_returns_dataframe():
    df = load_csv_data('train.csv')
    assert isinstance(df, pd.DataFrame), "Expected output to be a pandas DataFrame."
    # Optionally check for non-empty DataFrame
    assert not df.empty, "DataFrame should not be empty."

# Test: explore_dataframe
# Purpose: Ensure the function runs without error and prints expected info.
# Input: A pandas DataFrame and a name string.
# Output: None (side effect: prints to stdout)
def test_explore_dataframe_runs_without_error(capsys):
    df = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
    explore_dataframe(df, name="Test Data")
    captured = capsys.readouterr()
    assert "Test Data" in captured.out, "Output should contain the DataFrame name."
    assert "A" in captured.out and "B" in captured.out, "Output should contain column names."

# Block 2: Data Cleaning and Preprocessing Tests

def get_cleaned_dataframes(train_df, test_df):
    """
    Helper function to apply Block 2 cleaning steps to mock DataFrames.
    Returns cleaned train_df, test_df.
    """
    # Remove constant column
    train_df = train_df.drop(columns=['country'])
    test_df = test_df.drop(columns=['country'])
    # Drop columns with >20% missing values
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
    # Drop high-cardinality columns
    for col in ['fullAddress', 'postcode', 'outcode']:
        if col in train_df.columns:
            train_df = train_df.drop(columns=[col])
        if col in test_df.columns:
            test_df = test_df.drop(columns=[col])
    # One-hot encode
    train_df = pd.get_dummies(train_df, drop_first=True)
    test_df = pd.get_dummies(test_df, drop_first=True)
    # Align columns
    train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)
    return train_df, test_df

# Test: Removal of constant/irrelevant columns
def test_remove_constant_column():
    df = pd.DataFrame({'A': [1, 2], 'country': ['UK', 'UK']})
    cleaned, _ = get_cleaned_dataframes(df, df.copy())
    assert 'country' not in cleaned.columns, "Constant column 'country' should be removed."

# Test: Drop columns with too many missing values
def test_drop_high_missing_columns():
    df = pd.DataFrame({
        'A': [1, 2, 3, 4, 5],
        'B': [np.nan, np.nan, np.nan, 4, 5],  # 60% missing
        'country': ['UK']*5,
        'fullAddress': ['a']*5,
        'postcode': ['b']*5,
        'outcode': ['c']*5
    })
    cleaned, _ = get_cleaned_dataframes(df, df.copy())
    assert 'B' not in cleaned.columns, "Column with >20% missing should be dropped."

# Test: Impute numeric columns with median
def test_impute_numeric_median():
    df = pd.DataFrame({
        'A': [1, np.nan, 3, 4, 5],
        'country': ['UK']*5,
        'fullAddress': ['a']*5,
        'postcode': ['b']*5,
        'outcode': ['c']*5
    })
    cleaned, _ = get_cleaned_dataframes(df, df.copy())
    # Median of [1,3,4,5] is 3.5
    assert cleaned['A'].isnull().sum() == 0, "All missing values in numeric columns should be imputed."
    assert 3.0 <= cleaned['A'].median() <= 4.0, "Median imputation should be used."

# Test: Impute categorical columns with mode
def test_impute_categorical_mode():
    df = pd.DataFrame({
        'A': [1, 2, 3, 4, 5],
        'cat': ['x', 'x', np.nan, 'y', 'y'],
        'country': ['UK']*5,
        'fullAddress': ['a']*5,
        'postcode': ['b']*5,
        'outcode': ['c']*5
    })
    cleaned, _ = get_cleaned_dataframes(df, df.copy())
    # With drop_first=True, only 'cat_y' will exist if 'y' is not the first category
    assert 'cat_y' in cleaned.columns, "One-hot encoding should create 'cat_y' column."
    # All missing values should be imputed, so no NaNs in the one-hot columns
    assert cleaned['cat_y'].isnull().sum() == 0, "No missing values should remain in one-hot encoded columns."

# Test: One-hot encoding and column alignment
def test_one_hot_encoding_and_alignment():
    train = pd.DataFrame({
        'A': [1, 2],
        'cat': ['x', 'y'],
        'country': ['UK', 'UK'],
        'fullAddress': ['a', 'b'],
        'postcode': ['c', 'd'],
        'outcode': ['e', 'f']
    })
    test = pd.DataFrame({
        'A': [3],
        'cat': ['y'],
        'country': ['UK'],
        'fullAddress': ['b'],
        'postcode': ['d'],
        'outcode': ['f']
    })
    cleaned_train, cleaned_test = get_cleaned_dataframes(train, test)
    assert set(cleaned_train.columns) == set(cleaned_test.columns), "Train and test columns should be aligned after encoding."
    assert 'cat_y' in cleaned_train.columns, "One-hot encoding should be applied to categorical columns."

# TODO: Add more edge case tests as needed for robustness.

# TODO: Add more tests for edge cases, such as missing files or malformed CSVs, as needed for robustness.

# Block 3: Exploratory Data Analysis (EDA) Tests

def test_statistical_summary_output(capsys):
    """
    Test that statistical summary prints expected output for numeric columns.
    """
    df = pd.DataFrame({'A': [1, 2, 3, 4, 5], 'B': [10, 20, 30, 40, 50], 'price': [100, 200, 300, 400, 500]})
    print(df.describe().T)
    captured = capsys.readouterr()
    assert 'mean' in captured.out and 'std' in captured.out, "Statistical summary should include mean and std."
    assert 'A' in captured.out and 'B' in captured.out, "Summary should include all numeric columns."

def test_feature_distribution_plots(monkeypatch):
    """
    Test that histograms and boxplots are generated for numeric features without error.
    """
    df = pd.DataFrame({'A': [1, 2, 3, 4, 5], 'B': [10, 20, 30, 40, 50], 'price': [100, 200, 300, 400, 500]})
    important_features = [col for col in df.columns if col not in ['price']]
    # Patch plt.show to avoid opening windows
    monkeypatch.setattr(plt, 'show', lambda: None)
    for col in important_features:
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.hist(df[col], bins=5, color='skyblue', edgecolor='black')
        plt.title(f'Histogram of {col}')
        plt.subplot(1, 2, 2)
        sns.boxplot(x=df[col], color='lightgreen')
        plt.title(f'Boxplot of {col}')
        plt.tight_layout()
        plt.show()
    # If no error, test passes

def test_correlation_matrix_and_heatmap(monkeypatch):
    """
    Test that correlation matrix and heatmap are generated without error.
    """
    df = pd.DataFrame({'A': [1, 2, 3, 4, 5], 'B': [10, 20, 30, 40, 50], 'price': [100, 200, 300, 400, 500]})
    corr = df.corr(numeric_only=True)
    # Patch plt.show to avoid opening windows
    monkeypatch.setattr(plt, 'show', lambda: None)
    plt.figure(figsize=(6, 4))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True)
    plt.title('Correlation Heatmap')
    plt.show()
    # If no error, test passes

def test_outlier_detection(capsys):
    """
    Test that outlier detection identifies correct number of outliers using 1.5*IQR rule.
    """
    df = pd.DataFrame({'A': [1, 2, 3, 4, 100], 'B': [10, 20, 30, 40, 50], 'price': [100, 200, 300, 400, 500]})
    important_features = [col for col in df.columns if col != 'price']
    outlier_report = {}
    for col in important_features:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower) | (df[col] > upper)][col]
        outlier_report[col] = len(outliers)
        if len(outliers) > 0:
            print(f"Feature '{col}' has {len(outliers)} outliers (using 1.5*IQR rule). Example values: {outliers.values[:5]}")
    print("\n--- Outlier Summary ---")
    print(outlier_report)
    captured = capsys.readouterr()
    assert "outlier" in captured.out or "Outlier" in captured.out, "Should print outlier information."
    assert outlier_report['A'] == 1, "Should detect 1 outlier in column 'A'."

# TODO: Add more EDA tests for edge cases or new visualizations as needed.

# Block 4: Data Pipeline and Train-Test Split Tests

def test_train_test_split_shapes():
    """
    Test that train_test_split splits data into correct shapes.
    """
    df = pd.DataFrame({
        'A': range(10),
        'B': range(10, 20),
        'cat': ['x', 'y']*5,
        'price': range(100, 110)
    })
    X = df.drop(columns=['price'])
    y = df['price']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    assert X_train.shape[0] == 8 and X_val.shape[0] == 2, "80/20 split should result in correct row counts."
    assert y_train.shape[0] == 8 and y_val.shape[0] == 2, "80/20 split should result in correct target counts."

def test_pipeline_imputation_encoding_scaling():
    """
    Test that the pipeline imputes, encodes, and scales features as expected.
    """
    df = pd.DataFrame({
        'A': [1, 2, np.nan, 4, 5],
        'B': [10, 20, 30, 40, 50],
        'cat': ['x', np.nan, 'x', 'y', 'y'],
        'price': [100, 200, 300, 400, 500]
    })
    X = df.drop(columns=['price'])
    y = df['price']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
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
    # Check shapes
    assert X_train_processed.shape[0] == X_train.shape[0], "Processed train rows should match input."
    assert X_val_processed.shape[0] == X_val.shape[0], "Processed val rows should match input."
    # Check scaling: mean ~0, std ~1 for train
    if X_train_processed.shape[1] > 0:
        means = X_train_processed[:, :len(numeric_features)].mean(axis=0)
        stds = X_train_processed[:, :len(numeric_features)].std(axis=0)
        assert np.all(np.abs(means) < 1e-6), "Numeric features should be scaled to mean ~0."
        assert np.all(np.abs(stds - 1) < 1e-6), "Numeric features should be scaled to std ~1."
    # Check encoding: one-hot columns exist
    cat_enc = preprocessor.named_transformers_['cat'].named_steps['encoder']
    assert hasattr(cat_enc, 'categories_'), "OneHotEncoder should be fitted."

def test_pipeline_reusability():
    """
    Test that the pipeline can transform new data (reusability).
    """
    df = pd.DataFrame({
        'A': [1, 2, 3, 4, 5],
        'B': [10, 20, 30, 40, 50],
        'cat': ['x', 'y', 'x', 'y', 'x'],
        'price': [100, 200, 300, 400, 500]
    })
    X = df.drop(columns=['price'])
    y = df['price']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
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
    preprocessor.fit(X_train)
    # Simulate new test data
    X_new = pd.DataFrame({'A': [6], 'B': [60], 'cat': ['y']})
    X_new_processed = preprocessor.transform(X_new)
    assert X_new_processed.shape[0] == 1, "Pipeline should process new data with correct shape."
    # Check that no error is raised and output is numeric
    assert np.issubdtype(X_new_processed.dtype, np.number), "Pipeline output should be numeric."

# TODO: Add more pipeline tests for edge cases as needed. 

# Block 5: Model Training and Evaluation Tests

def test_regression_models_fit_predict():
    """
    Test that all regression models can fit and predict on small mock data.
    """
    X = np.array([[1, 10], [2, 20], [3, 30], [4, 40], [5, 50]])
    y = np.array([100, 200, 300, 400, 500])
    models = [
        LinearRegression(),
        Ridge(),
        Lasso(),
        DecisionTreeRegressor(random_state=42),
        RandomForestRegressor(random_state=42, n_estimators=5)
    ]
    for model in models:
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == y.shape, f"{model.__class__.__name__} should predict correct shape."
        assert np.all(np.isfinite(preds)), f"{model.__class__.__name__} predictions should be finite."
    # Optionally test XGBoost/LightGBM if available
    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=5, random_state=42, verbosity=0)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == y.shape
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=5, random_state=42)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == y.shape
    except ImportError:
        pass

def test_evaluation_metrics():
    """
    Test that RMSE and MAE are computed correctly for known predictions.
    """
    y_true = np.array([100, 200, 300])
    y_pred = np.array([110, 190, 310])
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    assert np.isclose(rmse, 10.0), "RMSE should be 10.0 for this example."
    assert np.isclose(mae, 10.0), "MAE should be 10.0 for this example."

# TODO: Add more model tests for edge cases or new algorithms as needed. 

# Block 6: Model Tuning and Cross-Validation Tests

def test_gridsearchcv_finds_best_params():
    """
    Test that GridSearchCV finds the best parameters for a simple model.
    """
    X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
    y = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    model = DecisionTreeRegressor(random_state=42)
    param_grid = {'max_depth': [1, 2, 3]}
    search = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_squared_error')
    search.fit(X, y)
    assert search.best_estimator_ is not None, "GridSearchCV should find a best estimator."
    assert search.best_params_['max_depth'] in [1, 2, 3], "Best param should be in grid."

def test_cross_val_score_runs():
    """
    Test that cross_val_score computes scores for a regression model.
    """
    X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
    y = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    model = LinearRegression()
    kf = KFold(n_splits=4, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=kf, scoring='neg_root_mean_squared_error')
    assert len(scores) == 4, "Should return one score per fold."
    assert np.all(np.isfinite(scores)), "All cross-validation scores should be finite."

# TODO: Add more tuning and CV tests for edge cases or new algorithms as needed. 