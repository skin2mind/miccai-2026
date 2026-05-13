'''
Training script for skin -> binary screening prediction (方案一：二分类筛查).

This script provides a complete pipeline for:
1. Loading CV splits
2. Feature preprocessing (INCLUDING categorical features)
3. Model training with 5-fold CV
4. Evaluation and metrics
5. Handling class imbalance

Target: Healthy (No symptoms) vs At-Risk (Any symptom)

NOTE: This version INCLUDES categorical features (e.g., Skin_Type, Severity) 
and encodes them using LabelEncoder. Use train_exclude_categorical.py to exclude them.
'''

import pandas as pd
import numpy as np
import os
import sys
from typing import Dict, List, Tuple
from pathlib import Path
from datetime import datetime
from io import StringIO

# Machine learning libraries
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')


class TeeOutput:
    """Class to capture stdout and write to both console and file."""
    def __init__(self, file_path):
        self.file = open(file_path, 'w', encoding='utf-8')
        self.stdout = sys.stdout
    
    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()
    
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    
    def close(self):
        self.file.close()
        sys.stdout = self.stdout


def load_fold_data(fold_dir: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Load train/valid/test data for a single fold.
    
    Args:
        fold_dir: Path to fold directory (e.g., 'binary_screening_splits/fold1')
    
    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    fold_path = Path(fold_dir)
    
    # Load features
    X_train = pd.read_csv(fold_path / 'train.csv')
    X_val = pd.read_csv(fold_path / 'valid.csv')
    X_test = pd.read_csv(fold_path / 'test.csv')
    
    # Load labels
    y_train = pd.read_csv(fold_path / 'train_labels.csv')['label']
    y_val = pd.read_csv(fold_path / 'valid_labels.csv')['label']
    y_test = pd.read_csv(fold_path / 'test_labels.csv')['label']
    
    # Define metadata columns to exclude (not skin phenotypes)
    # These include identifiers, coordinates, and lab_color which should NOT be encoded
    # Note: Column names may have leading/trailing spaces, so we strip them for comparison
    metadata_cols_base = [
        'ID', 'report_id', 'user_id', 'detection_source', 'detection_date',
        'name', 'gender', 'phone_number', 'age', 'remark',
        # Coordinate columns (should NOT be encoded)
        'left_cheek_apple_peak_coord', 'right_cheek_apple_peak_coord',
        'left_mouth_corner_pouch_peak_coord', 'right_mouth_corner_pouch_peak_coord',
        # Lab color (JSON string, should NOT be encoded)
        'lab_color'
    ]
    
    # Create a set of stripped column names for comparison
    train_cols_stripped = {col.strip(): col for col in X_train.columns}
    metadata_cols = [train_cols_stripped.get(col.strip(), col) for col in metadata_cols_base if col.strip() in train_cols_stripped]
    
    # Remove metadata columns, keep only skin phenotype features
    # Use original column names (with spaces) for filtering
    skin_phenotype_cols = [col for col in X_train.columns if col.strip() not in [m.strip() for m in metadata_cols_base]]
    X_train = X_train[skin_phenotype_cols]
    X_val = X_val[skin_phenotype_cols]
    X_test = X_test[skin_phenotype_cols]
    
    print(f"  Loaded {len(skin_phenotype_cols)} skin phenotype features")
    print(f"  Excluded {len(metadata_cols)} metadata columns")
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def preprocess_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series = None,
    scale: bool = True,
    impute: bool = True,
    feature_selection: bool = False,
    n_features: int = 100
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Preprocess features: imputation, scaling, categorical encoding, and optional feature selection.
    
    This version INCLUDES categorical features (unlike train_exclude_categorical.py).
    Categorical features are encoded using LabelEncoder for ordinal or OneHotEncoder for nominal.
    
    ENCODABLE CATEGORICAL COLUMNS (will be encoded):
    - All categorical columns EXCEPT the following non-encodable ones:
      * Identifiers: ID, report_id, user_id, detection_source, detection_date, name, gender, phone_number, age, remark
      * Coordinates: left_cheek_apple_peak_coord, right_cheek_apple_peak_coord, 
                     left_mouth_corner_pouch_peak_coord, right_mouth_corner_pouch_peak_coord
      * Special format: lab_color (JSON string)
    
    Examples of ENCODABLE categorical columns:
    - skin_type, skin_tone_code, skin_undertone
    - aging_level, wrinkle_severity, tear_trough_severity, etc.
    - All *_severity columns (Mild/Moderate/Severe)
    - All grade/level columns
    
    Args:
        X_train, X_val, X_test: Feature DataFrames
        scale: Whether to scale features (default: True)
        impute: Whether to impute missing values (default: True)
        feature_selection: Whether to perform feature selection (default: False)
        n_features: Number of features to select if feature_selection=True
    
    Returns:
        Preprocessed X_train, X_val, X_test
    """
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder
    
    # First, convert percentage columns (containing '%') from strings to numeric
    # This handles columns like "2.3243%" that are stored as strings
    # Converts 2.3% to 0.023 (divides by 100)
    def convert_percentage_to_numeric(df):
        df_converted = df.copy()
        converted_count = 0
        for col in df_converted.columns:
            # Check if column contains percentage strings
            sample_values = df_converted[col].dropna().astype(str).head(10)
            if any('%' in str(v) for v in sample_values):
                # Convert percentage strings to numeric (remove '%', convert, then divide by 100)
                numeric_values = pd.to_numeric(
                    df_converted[col].astype(str).str.replace('%', '').str.strip(),
                    errors='coerce'
                )
                # Divide by 100 to convert percentage to decimal (e.g., 2.3% -> 0.023)
                df_converted[col] = numeric_values / 100.0
                converted_count += 1
        return df_converted, converted_count
    
    X_train, train_conv_count = convert_percentage_to_numeric(X_train)
    X_val, val_conv_count = convert_percentage_to_numeric(X_val)
    X_test, test_conv_count = convert_percentage_to_numeric(X_test)
    
    if train_conv_count > 0:
        print(f"  Converted {train_conv_count} percentage columns to numeric")
    
    # Define non-encodable categorical columns (should be excluded from encoding)
    # These are identifiers, coordinates, and special format columns
    # Note: Column names may have leading/trailing spaces, so we compare using stripped names
    non_encodable_categorical_base = [
        'ID', 'report_id', 'user_id', 'detection_source', 'detection_date',
        'name', 'gender', 'phone_number', 'age', 'remark',
        # Coordinate columns (4 columns with tuple format)
        'left_cheek_apple_peak_coord', 'right_cheek_apple_peak_coord',
        'left_mouth_corner_pouch_peak_coord', 'right_mouth_corner_pouch_peak_coord',
        # Lab color (JSON string format)
        'lab_color'
    ]
    
    # Create a set of stripped non-encodable column names for comparison
    non_encodable_stripped = {col.strip() for col in non_encodable_categorical_base}
    
    # Separate numeric and categorical columns
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    all_categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # Filter out non-encodable categorical columns
    # Only encode categorical columns that are NOT in the non-encodable list
    # Compare using stripped column names
    categorical_cols = [col for col in all_categorical_cols if col.strip() not in non_encodable_stripped]
    excluded_categorical = [col for col in all_categorical_cols if col.strip() in non_encodable_stripped]
    
    print(f"  Found {len(numeric_cols)} numeric features")
    print(f"  Found {len(all_categorical_cols)} total categorical features:")
    print(f"    - {len(categorical_cols)} ENCODABLE categorical features (will be encoded)")
    print(f"    - {len(excluded_categorical)} NON-ENCODABLE categorical features (excluded from encoding)")
    if excluded_categorical:
        print(f"    Excluded: {', '.join(excluded_categorical[:5])}{'...' if len(excluded_categorical) > 5 else ''}")
    
    # Process numeric features
    X_train_numeric = X_train[numeric_cols].copy()
    X_val_numeric = X_val[numeric_cols].copy()
    X_test_numeric = X_test[numeric_cols].copy()
    
    # Process ENCODABLE categorical features only
    X_train_categorical_encoded = pd.DataFrame(index=X_train.index)
    X_val_categorical_encoded = pd.DataFrame(index=X_val.index)
    X_test_categorical_encoded = pd.DataFrame(index=X_test.index)
    
    if len(categorical_cols) > 0:
        print(f"\n  Encoding {len(categorical_cols)} ENCODABLE categorical features...")
        
        for col in categorical_cols:
            # Use LabelEncoder for categorical features (simpler than OneHotEncoder)
            # This works well for ordinal categories and reduces dimensionality
            le = LabelEncoder()
            
            # Fit on training data (combine train, val, test to get all possible values)
            # IMPORTANT: Use fillna('missing') BEFORE astype(str) to handle NaN consistently
            all_values = pd.concat([X_train[col], X_val[col], X_test[col]], axis=0)
            all_values_filled = all_values.fillna('missing').astype(str)
            unique_values = all_values_filled.unique()
            le.fit(unique_values)
            
            # Transform each split (use fillna BEFORE astype(str) to avoid 'nan' strings)
            X_train_categorical_encoded[col] = le.transform(X_train[col].fillna('missing').astype(str))
            X_val_categorical_encoded[col] = le.transform(X_val[col].fillna('missing').astype(str))
            X_test_categorical_encoded[col] = le.transform(X_test[col].fillna('missing').astype(str))
            
            print(f"    - {col}: {len(le.classes_)} unique values")
        
        # Combine numeric and encoded categorical features
        X_train = pd.concat([X_train_numeric, X_train_categorical_encoded], axis=1)
        X_val = pd.concat([X_val_numeric, X_val_categorical_encoded], axis=1)
        X_test = pd.concat([X_test_numeric, X_test_categorical_encoded], axis=1)
        
        print(f"\n  Combined features: {X_train.shape[1]} total features")
        print(f"    - {len(numeric_cols)} numeric features")
        print(f"    - {len(categorical_cols)} encoded categorical features")
    else:
        X_train = X_train_numeric
        X_val = X_val_numeric
        X_test = X_test_numeric
        print(f"  Using {len(numeric_cols)} numeric skin phenotype features (no encodable categorical features found)")
    
    # Imputation
    if impute:
        # Remove columns that are all NaN before imputation
        # (SimpleImputer will fail or produce unexpected results for all-NaN columns)
        all_nan_cols = X_train.columns[X_train.isna().all()].tolist()
        if all_nan_cols:
            print(f"  Removing {len(all_nan_cols)} columns with all NaN values: {all_nan_cols[:5]}{'...' if len(all_nan_cols) > 5 else ''}")
            X_train = X_train.drop(columns=all_nan_cols)
            X_val = X_val.drop(columns=all_nan_cols)
            X_test = X_test.drop(columns=all_nan_cols)
        
        imputer = SimpleImputer(strategy='median')
        X_train_imputed = imputer.fit_transform(X_train)
        X_val_imputed = imputer.transform(X_val)
        X_test_imputed = imputer.transform(X_test)
        
        # Create DataFrames with correct shape
        X_train = pd.DataFrame(
            X_train_imputed,
            columns=X_train.columns,
            index=X_train.index
        )
        X_val = pd.DataFrame(
            X_val_imputed,
            columns=X_val.columns,
            index=X_val.index
        )
        X_test = pd.DataFrame(
            X_test_imputed,
            columns=X_test.columns,
            index=X_test.index
        )
    
    # Feature selection (before scaling, using training data only)
    if feature_selection:
        if y_train is None:
            raise ValueError("y_train is required for feature selection")
        
        # Calculate F-scores and p-values for all features
        f_scores, p_values = f_classif(X_train, y_train)
        
        # Select top k features
        selector = SelectKBest(f_classif, k=min(n_features, X_train.shape[1]))
        X_train_selected = selector.fit_transform(X_train, y_train)
        
        # Get selected feature names and their statistics
        selected_indices = selector.get_support(indices=True)
        selected_features = [X_train.columns[i] for i in selected_indices]
        selected_p_values = p_values[selected_indices]
        selected_f_scores = f_scores[selected_indices]
        
        # Print top selected features for analysis
        print(f"  Selected {len(selected_features)} features (out of {X_train.shape[1]})")
        print(f"  Top 5 features by p-value:")
        top_5_idx = np.argsort(selected_p_values)[:5]
        for idx in top_5_idx:
            feat_name = selected_features[idx]
            print(f"    - {feat_name}: p={selected_p_values[idx]:.6f}, F={selected_f_scores[idx]:.4f}")
        
        # Check if top feature is significant
        min_p_value = selected_p_values.min()
        if min_p_value > 0.05:
            print(f"  ⚠️  WARNING: Best feature p-value ({min_p_value:.6f}) > 0.05")
            print(f"     No statistically significant features found!")
            print(f"     This suggests skin features alone may not predict At-Risk status.")
        
        X_train = pd.DataFrame(
            X_train_selected,
            columns=selected_features,
            index=X_train.index
        )
        X_val = pd.DataFrame(
            selector.transform(X_val),
            columns=selected_features,
            index=X_val.index
        )
        X_test = pd.DataFrame(
            selector.transform(X_test),
            columns=selected_features,
            index=X_test.index
        )
    
    # Scaling
    if scale:
        scaler = RobustScaler()  # More robust to outliers than StandardScaler
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_val = pd.DataFrame(
            scaler.transform(X_val),
            columns=X_val.columns,
            index=X_val.index
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
    
    return X_train, X_val, X_test


def calculate_class_weights(y: pd.Series) -> Dict[int, float]:
    """
    Calculate class weights for imbalanced data.
    
    Args:
        y: Target labels
    
    Returns:
        Dictionary of class weights
    """
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    return dict(zip(classes, weights))


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    model_type: str = 'random_forest',
    use_class_weights: bool = True
) -> Tuple:
    """
    Train a model on training data.
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        model_type: Type of model ('random_forest', 'logistic', 'svm', 'gradient_boosting', 'mlp')
        use_class_weights: Whether to use class weights for imbalanced data
    
    Returns:
        Tuple of (trained_model, val_predictions, val_proba)
    """
    # Calculate class weights if needed
    class_weights = None
    if use_class_weights:
        class_weights = calculate_class_weights(y_train)
        print(f"  Class weights: {class_weights}")
    
    # Initialize model
    if model_type == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight=class_weights if use_class_weights else 'balanced',
            random_state=42,
            n_jobs=-1
        )
    elif model_type == 'logistic':
        model = LogisticRegression(
            class_weight=class_weights if use_class_weights else 'balanced',
            max_iter=1000,
            random_state=42,
            solver='liblinear',
            penalty='l1',  # Use L1 (Lasso) regularization
            C=0.01  # Strong regularization to prevent overfitting
        )
    elif model_type == 'svm':
        model = SVC(
            class_weight=class_weights if use_class_weights else 'balanced',
            probability=True,
            random_state=42,
            kernel='rbf',
            C=1.0
        )
    elif model_type == 'gradient_boosting':
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
    elif model_type == 'mlp':
        from sklearn.neural_network import MLPClassifier
        
        # MLP doesn't support class_weight or sample_weight parameters
        # Use SMOTE oversampling to handle class imbalance if needed
        if use_class_weights:
            print(f"  MLP doesn't support class weights, attempting SMOTE oversampling...")
            print(f"  Original class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
            
            # Try to import and use SMOTE
            try:
                from imblearn.over_sampling import SMOTE
                smote = SMOTE(random_state=42)
                X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
                print(f"  After SMOTE: {dict(zip(*np.unique(y_train_balanced, return_counts=True)))}")
                X_train_to_use = X_train_balanced
                y_train_to_use = y_train_balanced
            except ImportError:
                print(f"  ⚠️  imblearn not installed, skipping SMOTE (install with: pip install imbalanced-learn)")
                X_train_to_use = X_train
                y_train_to_use = y_train
            except Exception as e:
                print(f"  ⚠️  SMOTE failed: {e}, using original data")
                X_train_to_use = X_train
                y_train_to_use = y_train
        else:
            X_train_to_use = X_train
            y_train_to_use = y_train
        
        model = MLPClassifier(
            hidden_layer_sizes=(100, 50),  # Two hidden layers: 100 -> 50 neurons
            activation='relu',
            solver='adam',
            alpha=0.01,  # L2 regularization
            batch_size='auto',
            learning_rate='adaptive',
            max_iter=500,
            early_stopping=True,  # Stop if validation score doesn't improve
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=42
        )
        
        # Fit MLP (no sample_weight support)
        model.fit(X_train_to_use, y_train_to_use)
        val_pred = model.predict(X_val)
        val_proba = model.predict_proba(X_val)[:, 1]
        return model, val_pred, val_proba
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    val_pred = model.predict(X_val)
    val_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else val_pred
    
    return model, val_pred, val_proba


def evaluate_model(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray = None) -> Dict:
    """
    Evaluate model performance with multiple metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional, for AUC)
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_proba is not None:
        try:
            metrics['auc'] = roc_auc_score(y_true, y_proba)
        except:
            metrics['auc'] = 0.0
    
    return metrics


def print_metrics(metrics: Dict, split_name: str = ''):
    """Print metrics in a formatted way."""
    print(f"\n{split_name} Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-score:  {metrics['f1']:.4f}")
    if 'auc' in metrics:
        print(f"  AUC-ROC:   {metrics['auc']:.4f}")


def save_results_table(
    avg_val_metrics: Dict,
    std_val_metrics: Dict,
    avg_test_metrics: Dict,
    std_test_metrics: Dict,
    model_type: str = 'random_forest',
    use_class_weights: bool = True,
    feature_selection: bool = False,
    n_features: int = 100,
    output_dir: str = None
):
    """
    Save results table to CSV file.
    
    Format: level1_binary_screening, metric_name, val_mean, val_std, test_mean, test_std
    """
    import os
    from datetime import datetime
    
    if output_dir is None:
        # Default to results subdirectory in the same directory as this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        base_results_dir = os.path.join(script_dir, 'results')
        
        # Create timestamp subdirectory for this run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(base_results_dir, timestamp)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create results row (one row per model configuration)
    model_name = f'{model_type}_classweights{use_class_weights}_featsel{feature_selection}'
    
    # Build validation results
    val_results_row = {
        'level1_binary_screening': model_name,
        'accuracy': f"{avg_val_metrics['accuracy']:.4f} ({std_val_metrics['accuracy']:.4f})",
        'precision': f"{avg_val_metrics['precision']:.4f} ({std_val_metrics['precision']:.4f})",
        'recall': f"{avg_val_metrics['recall']:.4f} ({std_val_metrics['recall']:.4f})",
        'f1': f"{avg_val_metrics['f1']:.4f} ({std_val_metrics['f1']:.4f})",
        'auc': f"{avg_val_metrics['auc']:.4f} ({std_val_metrics['auc']:.4f})"
    }
    
    # Build test results
    test_results_row = {
        'level1_binary_screening': model_name,
        'accuracy': f"{avg_test_metrics['accuracy']:.4f} ({std_test_metrics['accuracy']:.4f})",
        'precision': f"{avg_test_metrics['precision']:.4f} ({std_test_metrics['precision']:.4f})",
        'recall': f"{avg_test_metrics['recall']:.4f} ({std_test_metrics['recall']:.4f})",
        'f1': f"{avg_test_metrics['f1']:.4f} ({std_test_metrics['f1']:.4f})",
        'auc': f"{avg_test_metrics['auc']:.4f} ({std_test_metrics['auc']:.4f})"
    }
    
    # Save validation results
    val_results_file = os.path.join(output_dir, 'include_categorical_results_table_val.csv')
    val_df = pd.DataFrame([val_results_row])
    
    if os.path.exists(val_results_file):
        try:
            existing_val_df = pd.read_csv(val_results_file)
            existing_val_df.columns = existing_val_df.columns.str.strip()
            
            if 'level1_binary_screening' in existing_val_df.columns:
                if model_name in existing_val_df['level1_binary_screening'].values:
                    # Update existing row
                    idx = existing_val_df[existing_val_df['level1_binary_screening'] == model_name].index[0]
                    existing_val_df.loc[idx] = val_results_row
                    val_df = existing_val_df
                else:
                    # Append new row
                    val_df = pd.concat([existing_val_df, val_df], ignore_index=True)
            else:
                val_df = pd.DataFrame([val_results_row])
        except Exception as e:
            print(f"Warning: Could not read existing validation results file: {e}")
            val_df = pd.DataFrame([val_results_row])
    
    val_df.to_csv(val_results_file, index=False)
    
    # Save test results
    test_results_file = os.path.join(output_dir, 'include_categorical_results_table_test.csv')
    test_df = pd.DataFrame([test_results_row])
    
    if os.path.exists(test_results_file):
        try:
            existing_test_df = pd.read_csv(test_results_file)
            existing_test_df.columns = existing_test_df.columns.str.strip()
            
            if 'level1_binary_screening' in existing_test_df.columns:
                if model_name in existing_test_df['level1_binary_screening'].values:
                    # Update existing row
                    idx = existing_test_df[existing_test_df['level1_binary_screening'] == model_name].index[0]
                    existing_test_df.loc[idx] = test_results_row
                    test_df = existing_test_df
                else:
                    # Append new row
                    test_df = pd.concat([existing_test_df, test_df], ignore_index=True)
            else:
                test_df = pd.DataFrame([test_results_row])
        except Exception as e:
            print(f"Warning: Could not read existing test results file: {e}")
            test_df = pd.DataFrame([test_results_row])
    
    test_df.to_csv(test_results_file, index=False)
    
    print(f"\n{'='*60}")
    print("Results saved:")
    print(f"  Validation results: {val_results_file}")
    print(f"  Test results:       {test_results_file}")
    print(f"  Model: {model_name}")
    print(f"{'='*60}")


def run_cv_training(
    splits_dir: str = 'binary_screening_splits',
    n_folds: int = 5,
    model_type: str = 'random_forest',
    use_class_weights: bool = True,
    feature_selection: bool = False,
    n_features: int = 100,
    output_dir: str = None
):
    """
    Run 5-fold cross-validation training.
    
    Args:
        splits_dir: Directory containing fold directories
        n_folds: Number of folds
        model_type: Type of model to train
        use_class_weights: Whether to use class weights
        feature_selection: Whether to perform feature selection
        n_features: Number of features to select
    """
    print("=" * 60)
    print(f"5-Fold Cross-Validation Training")
    print(f"Model: {model_type}")
    print(f"Target: Binary Screening (Healthy vs At-Risk)")
    print("=" * 60)
    
    splits_path = Path(splits_dir)
    fold_metrics = []
    test_metrics = []
    
    for fold_idx in range(1, n_folds + 1):
        print(f"\n{'='*60}")
        print(f"Fold {fold_idx}/{n_folds}")
        print(f"{'='*60}")
        
        # Load fold data
        fold_dir = splits_path / f'fold{fold_idx}'
        X_train, y_train, X_val, y_val, X_test, y_test = load_fold_data(fold_dir)
        
        print(f"\nData shapes:")
        print(f"  Train: {X_train.shape}")
        print(f"  Val:   {X_val.shape}")
        print(f"  Test:  {X_test.shape}")
        print(f"  Train labels - At-Risk: {y_train.sum()}, Healthy: {(y_train==0).sum()}")
        
        # Preprocess
        print(f"\nPreprocessing features...")
        X_train, X_val, X_test = preprocess_features(
            X_train, X_val, X_test,
            y_train=y_train,
            scale=True,
            impute=True,
            feature_selection=feature_selection,
            n_features=n_features
        )
        
        # Train model
        print(f"\nTraining {model_type}...")
        model, val_pred, val_proba = train_model(
            X_train, y_train, X_val, y_val,
            model_type=model_type,
            use_class_weights=use_class_weights
        )
        
        # Evaluate on validation set
        val_metrics = evaluate_model(y_val, val_pred, val_proba)
        print_metrics(val_metrics, "Validation")
        fold_metrics.append(val_metrics)
        
        # Evaluate on test set
        test_pred = model.predict(X_test)
        test_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else test_pred
        test_metrics_fold = evaluate_model(y_test, test_pred, test_proba)
        print_metrics(test_metrics_fold, "Test")
        test_metrics.append(test_metrics_fold)
    
    # Summary
    print(f"\n{'='*60}")
    print("Cross-Validation Summary")
    print(f"{'='*60}")
    
    # Average validation metrics
    print("\nAverage Validation Metrics (across folds):")
    avg_val_metrics = {
        'accuracy': np.mean([m['accuracy'] for m in fold_metrics]),
        'precision': np.mean([m['precision'] for m in fold_metrics]),
        'recall': np.mean([m['recall'] for m in fold_metrics]),
        'f1': np.mean([m['f1'] for m in fold_metrics]),
        'auc': np.mean([m.get('auc', 0) for m in fold_metrics])
    }
    std_val_metrics = {
        'accuracy': np.std([m['accuracy'] for m in fold_metrics]),
        'precision': np.std([m['precision'] for m in fold_metrics]),
        'recall': np.std([m['recall'] for m in fold_metrics]),
        'f1': np.std([m['f1'] for m in fold_metrics]),
        'auc': np.std([m.get('auc', 0) for m in fold_metrics])
    }
    print_metrics(avg_val_metrics, "Mean")
    print("\nStandard Deviation:")
    for key in avg_val_metrics:
        print(f"  {key.capitalize()}: {std_val_metrics[key]:.4f}")
    
    # Average test metrics
    print("\nAverage Test Metrics (across folds):")
    avg_test_metrics = {
        'accuracy': np.mean([m['accuracy'] for m in test_metrics]),
        'precision': np.mean([m['precision'] for m in test_metrics]),
        'recall': np.mean([m['recall'] for m in test_metrics]),
        'f1': np.mean([m['f1'] for m in test_metrics]),
        'auc': np.mean([m.get('auc', 0) for m in test_metrics])
    }
    std_test_metrics = {
        'accuracy': np.std([m['accuracy'] for m in test_metrics]),
        'precision': np.std([m['precision'] for m in test_metrics]),
        'recall': np.std([m['recall'] for m in test_metrics]),
        'f1': np.std([m['f1'] for m in test_metrics]),
        'auc': np.std([m.get('auc', 0) for m in test_metrics])
    }
    print_metrics(avg_test_metrics, "Mean")
    
    # Save results to CSV
    save_results_table(
        avg_val_metrics, std_val_metrics,
        avg_test_metrics, std_test_metrics,
        model_type=model_type,
        use_class_weights=use_class_weights,
        feature_selection=feature_selection,
        n_features=n_features,
        output_dir=output_dir
    )
    
    return fold_metrics, test_metrics


if __name__ == '__main__':
    # Setup output logging to file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create timestamp subdirectory for CSV results and log
    timestamp_dir = os.path.join(results_dir, timestamp)
    os.makedirs(timestamp_dir, exist_ok=True)
    
    # Create log file with timestamp in the timestamp directory
    log_file = os.path.join(timestamp_dir, f'training_log_{timestamp}.txt')
    
    # Redirect output to both console and file
    tee = TeeOutput(log_file)
    sys.stdout = tee
    
    try:
        # Example usage - Run multiple models
        print("Starting training pipeline for Binary Screening (Healthy vs At-Risk)...")
        print("="*60)
        print(f"\nLog file: {log_file}")
        print(f"Results directory: {timestamp_dir}")
        
        # Define models to train
        models_to_train = [
            # Baseline models with feature selection
            {'model_type': 'logistic', 'use_class_weights': True, 'feature_selection': True, 'n_features': 15},
            {'model_type': 'random_forest', 'use_class_weights': True, 'feature_selection': True, 'n_features': 15},
            {'model_type': 'svm', 'use_class_weights': True, 'feature_selection': True, 'n_features': 15},
            {'model_type': 'gradient_boosting', 'use_class_weights': True, 'feature_selection': True, 'n_features': 15},
            {'model_type': 'mlp', 'use_class_weights': True, 'feature_selection': True, 'n_features': 15},
        ]
        
        all_results = {}
        
        for i, config in enumerate(models_to_train, 1):
            print(f"\n{'='*60}")
            print(f"Training Model {i}/{len(models_to_train)}: {config['model_type']}")
            print(f"{'='*60}")
            
            try:
                # Get splits directory from environment variable or use default
                splits_dir = os.environ.get('SPLITS_DIR_ENV', 'binary_screening_splits_20260126')
                # Convert to absolute path if relative
                if not os.path.isabs(splits_dir):
                    splits_dir = os.path.join(script_dir, '..', splits_dir)
                    splits_dir = os.path.abspath(splits_dir)
                
                fold_metrics, test_metrics = run_cv_training(
                    splits_dir=splits_dir,
                    n_folds=5,
                    model_type=config['model_type'],
                    use_class_weights=config.get('use_class_weights', True),
                    feature_selection=config.get('feature_selection', True),
                    n_features=config.get('n_features', 15),
                    output_dir=timestamp_dir
                )
                all_results[config['model_type']] = {'fold_metrics': fold_metrics, 'test_metrics': test_metrics}
            except Exception as e:
                print(f"\nError training {config['model_type']}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n" + "="*60)
        print("All Models Training Completed!")
        print("="*60)
        print(f"\nTrained {len(all_results)} model(s):")
        for model_name in all_results.keys():
            print(f"  - {model_name}")
        print(f"\nResults saved to:")
        print(f"  - {timestamp_dir}/include_categorical_results_table_val.csv")
        print(f"  - {timestamp_dir}/include_categorical_results_table_test.csv")
        print("\n" + "="*60)
        print("Analysis Recommendations:")
        print("="*60)
        print("1. Focus on Sensitivity (Recall) for screening task")
        print("2. Check if Val AUC > 0.5 (should be at least 0.55-0.60)")
        print("3. If AUC still < 0.5, the features may have no linear signal")
        print("4. This provides motivation for using MANet to extract deep features")
        print("5. Compare results: logistic with 15 features should be most stable")
        print("\nNext steps:")
        print("1. Review feature p-values printed during training")
        print("2. If top feature p-value > 0.05, consider feature engineering")
        print("3. Try different n_features (5, 10, 15) to find optimal")
        print("4. Consider ensemble methods or deep learning (MANet)")
        print(f"\n{'='*60}")
        print(f"Training log saved to: {log_file}")
        print(f"{'='*60}")
    finally:
        # Restore stdout and close log file
        tee.close()

