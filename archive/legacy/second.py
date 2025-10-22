import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

#  Data Loading
print("[INFO] Loading data...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
print(f"[INFO] Train shape: {train.shape}, Test shape: {test.shape}")

# Save test IDs for submission
if 'ID' in test.columns:
    test_ids = test['ID'].copy()
else:
    raise ValueError("Test set must have 'ID' column for submission.")

#  2. Feature Engineering
print("[INFO] Feature engineering...")
def create_features(df, is_train=True):
    # Property age (relative to most recent sale year in train)
    base_year = train['sale_year'].max() if is_train else train['sale_year'].max()
    df['property_age'] = base_year - df['sale_year']
    # Geocluster (rounded lat/lon)
    df['geo_cluster'] = (df['latitude']*100).round().astype(int).astype(str) + '_' + \
                        (df['longitude']*100).round().astype(int).astype(str)
    # Seasonality
    df['winter_sale'] = df['sale_month'].isin([11, 12, 1, 2]).astype(int)
    # Room density
    df['room_density'] = df['bedrooms'] / (df['floorAreaSqM'] + 1e-3)
    # Bath/bed ratio
    df['bath_bed_ratio'] = df['bathrooms'] / (df['bedrooms'] + 1)
    # Price per sqm (train only)
    if is_train and 'price' in df.columns:
        df['price_per_sqm'] = df['price'] / (df['floorAreaSqM'] + 1e-3)
    else:
        df['price_per_sqm'] = np.nan
    return df

train = create_features(train, is_train=True)
test = create_features(test, is_train=False)

#  3. Missingness Flags 
print("[INFO] Adding missingness flags...")
def add_missing_flags(df, ref_cols):
    for col in ref_cols:
        if df[col].isnull().any():
            df[f'{col}_missing'] = df[col].isnull().astype(int)
    return df

all_cols = set(train.columns) | set(test.columns)
train = add_missing_flags(train, all_cols)
test = add_missing_flags(test, all_cols)

#  4. Drop Irrelevant/High-Missing Columns
print("[INFO] Dropping irrelevant/high-missing columns...")
# Drop constant/irrelevant columns
for col in ['country', 'fullAddress', 'postcode']:
    if col in train.columns:
        train = train.drop(columns=[col])
    if col in test.columns:
        test = test.drop(columns=[col])
# Drop columns with >20% missing in train
total_rows = len(train)
missing_thresh = 0.2 * total_rows
cols_to_drop = [col for col in train.columns if train[col].isnull().sum() > missing_thresh]
train = train.drop(columns=cols_to_drop)
test = test.drop(columns=[col for col in cols_to_drop if col in test.columns])

# 5. Outlier Capping ======
print("[INFO] Capping outliers in numeric features...")
outlier_cap_features = ['price', 'floorAreaSqM', 'bedrooms', 'bathrooms', 'livingRooms']
for col in outlier_cap_features:
    if col in train.columns:
        lower = train[col].quantile(0.01)
        upper = train[col].quantile(0.99)
        train[col] = train[col].clip(lower, upper)
    if col in test.columns:
        lower = train[col].quantile(0.01)
        upper = train[col].quantile(0.99)
        test[col] = test[col].clip(lower, upper)

# 6. Imputation ========
print("[INFO] Imputing missing values...")
# Identify categorical and numeric columns
def get_col_types(df):
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    return num_cols, cat_cols

num_cols, cat_cols = get_col_types(train)
if 'price' in num_cols:
    num_cols.remove('price')

# Impute numerics with IterativeImputer, categoricals with mode
def impute_data(train, test, num_cols, cat_cols):
    # Combine for consistent imputation
    combined = pd.concat([train.drop(columns=['price']), test], axis=0, ignore_index=True)
    # Numeric imputation
    num_imputer = IterativeImputer(max_iter=10, random_state=42)
    combined_num = pd.DataFrame(num_imputer.fit_transform(combined[num_cols]), columns=num_cols)
    # Categorical imputation
    combined_cat = combined[cat_cols].copy()
    for col in cat_cols:
        mode = combined_cat[col].mode()[0]
        combined_cat[col] = combined_cat[col].fillna(mode)
    # Recombine
    combined_imputed = pd.concat([combined_num, combined_cat], axis=1)
    # Restore order
    train_imputed = combined_imputed.iloc[:len(train)].reset_index(drop=True)
    test_imputed = combined_imputed.iloc[len(train):].reset_index(drop=True)
    return train_imputed, test_imputed

X_train_imp, X_test_imp = impute_data(train, test, num_cols, cat_cols)
print(f"[INFO] Imputed train shape: {X_train_imp.shape}, test shape: {X_test_imp.shape}")

# ======= 7. Encoding ===
print("[INFO] Encoding categorical features...")
# One-hot encode all categoricals (including geo_cluster)
X_all = pd.concat([X_train_imp, X_test_imp], axis=0, ignore_index=True)
X_all_encoded = pd.get_dummies(X_all, drop_first=True)
X_train_enc = X_all_encoded.iloc[:len(train)]
X_test_enc = X_all_encoded.iloc[len(train):]

# ========== 8 Align Columns ====
print("[INFO] Aligning train and test columns...")
X_train_enc, X_test_enc = X_train_enc.align(X_test_enc, join='left', axis=1, fill_value=0)

# ==========  Target and Scaling 
print("[INFO] Preparing target and scaling features...")
y_train = np.log1p(train['price'])
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_enc)
X_test_scaled = scaler.transform(X_test_enc)

# =====  Modeling and Cross-Validation =======
print("[INFO] Training LightGBM with 7-fold CV ensemble...")
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.05,
    'num_leaves': 127,
    'max_depth': -1,
    'min_child_samples': 20,
    'reg_alpha': 0.2,
    'reg_lambda': 0.4,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.9,
    'bagging_freq': 5,
    'verbose': -1,
    'n_jobs': -1
}

kf = KFold(n_splits=7, shuffle=True, random_state=42)
test_preds = []
for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_scaled), 1):
    print(f"[INFO] Fold {fold}/7: Training...")
    X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    fold_preds = np.expm1(model.predict(X_test_scaled))
    test_preds.append(fold_preds)
    print(f"[INFO] Fold {fold} done.")

# ========== 11. Ensemble and Submission ==========
print("[INFO] Ensembling predictions and creating submission...")
final_preds = np.median(test_preds, axis=0)
submission = pd.DataFrame({
    'ID': test_ids,
    'price': final_preds
})
submission.to_csv('submission.csv', index=False)
print("[INFO] Submission file 'submission.csv' created. Head:")
print(submission.head())
print(f"[INFO] Submission shape: {submission.shape}")