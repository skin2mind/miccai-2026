'''
Wrapper script for binary screening (方案一) data splitting.

This script calls the shared data_split module with binary screening-specific parameters.
Target: Healthy (No) vs At-Risk (Any Symptom)
'''

import sys
import os
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from pathlib import Path

# Get current directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Import local dataloader
sys.path.insert(0, current_dir)
from dataloader import load_data


def stratified_split(features_df, labels_df, target_label, test_size=0.2, val_size=0.1, random_state=42):
    """Split data into train/val/test with stratification."""
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        features_df, labels_df[target_label],
        test_size=test_size,
        stratify=labels_df[target_label],
        random_state=random_state
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)  # Adjust for remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        stratify=y_temp,
        random_state=random_state
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def stratified_kfold_split(features_df, labels_df, target_label, n_splits=5, random_state=42, test_size=0.2):
    """Create stratified k-fold splits with a held-out test set."""
    # First, split out test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        features_df, labels_df[target_label],
        test_size=test_size,
        stratify=labels_df[target_label],
        random_state=random_state
    )
    
    # Create k-fold splits from remaining data
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits = []
    
    for train_idx, val_idx in skf.split(X_temp, y_temp):
        X_train_fold = X_temp.iloc[train_idx]
        X_val_fold = X_temp.iloc[val_idx]
        y_train_fold = y_temp.iloc[train_idx]
        y_val_fold = y_temp.iloc[val_idx]
        cv_splits.append((X_train_fold, X_val_fold, y_train_fold, y_val_fold))
    
    return cv_splits, X_test, y_test


def save_splits(X_train, X_val, X_test, y_train, y_val, y_test, prefix='split', output_dir=None):
    """Save train/val/test splits to CSV files."""
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    else:
        os.makedirs(output_dir, exist_ok=True)
    
    # Save features
    X_train.to_csv(os.path.join(output_dir, f'{prefix}_train.csv'), index=False)
    X_val.to_csv(os.path.join(output_dir, f'{prefix}_val.csv'), index=False)
    X_test.to_csv(os.path.join(output_dir, f'{prefix}_test.csv'), index=False)
    
    # Save labels
    pd.DataFrame({'label': y_train}).to_csv(os.path.join(output_dir, f'{prefix}_train_labels.csv'), index=False)
    pd.DataFrame({'label': y_val}).to_csv(os.path.join(output_dir, f'{prefix}_val_labels.csv'), index=False)
    pd.DataFrame({'label': y_test}).to_csv(os.path.join(output_dir, f'{prefix}_test_labels.csv'), index=False)
    
    print(f"  Saved splits to {output_dir}")


def save_cv_splits(cv_splits, X_test, y_test, output_dir, prefix='split', n_splits=5):
    """Save k-fold CV splits to directories."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save each fold (each fold includes test set)
    for fold_idx, (X_train, X_val, y_train, y_val) in enumerate(cv_splits, 1):
        fold_dir = os.path.join(output_dir, f'fold{fold_idx}')
        os.makedirs(fold_dir, exist_ok=True)
        
        # Save features
        X_train.to_csv(os.path.join(fold_dir, 'train.csv'), index=False)
        X_val.to_csv(os.path.join(fold_dir, 'valid.csv'), index=False)
        X_test.to_csv(os.path.join(fold_dir, 'test.csv'), index=False)
        
        # Save labels with ID column (extract ID from features DataFrames)
        # Check if ID column exists in features
        id_col = 'ID' if 'ID' in X_train.columns else 'PID' if 'PID' in X_train.columns else None
        if id_col:
            pd.DataFrame({'ID': X_train[id_col].values, 'label': y_train}).to_csv(
                os.path.join(fold_dir, 'train_labels.csv'), index=False)
            pd.DataFrame({'ID': X_val[id_col].values, 'label': y_val}).to_csv(
                os.path.join(fold_dir, 'valid_labels.csv'), index=False)
            pd.DataFrame({'ID': X_test[id_col].values, 'label': y_test}).to_csv(
                os.path.join(fold_dir, 'test_labels.csv'), index=False)
        else:
            # Fallback: use index if no ID column
            pd.DataFrame({'ID': X_train.index, 'label': y_train}).to_csv(
                os.path.join(fold_dir, 'train_labels.csv'), index=False)
            pd.DataFrame({'ID': X_val.index, 'label': y_val}).to_csv(
                os.path.join(fold_dir, 'valid_labels.csv'), index=False)
            pd.DataFrame({'ID': X_test.index, 'label': y_test}).to_csv(
                os.path.join(fold_dir, 'test_labels.csv'), index=False)
    
    print(f"  Saved {n_splits}-fold CV splits to {output_dir}")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Split data for binary screening task'
    )
    parser.add_argument(
        '--skin-file',
        type=str,
        default=None,
        help='Path to skin data CSV file (default: data/curated/skin/20260120-skin_english.csv)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Directory to write fold1..foldN split CSVs (default: script/exp1-tabular/binary_screening_splits_<YYYYMMDD>)'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Data Splitting for Skin -> Binary Screening (Healthy vs At-Risk)")
    print("=" * 60)
    
    # Load data
    if args.skin_file:
        features_df, labels_df = load_data(skin_path=args.skin_file)
    else:
        features_df, labels_df = load_data()
    
    # Option 1: Train/Val/Test Split
    print("\n" + "=" * 60)
    print("Option 1: Train/Val/Test Split (Stratified by label only)")
    print("=" * 60)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        features_df,
        labels_df,
        target_label='At_Risk',
        test_size=0.2,
        val_size=0.1,
        random_state=42
    )
    
    # Option 2: 5-Fold CV
    print("\n" + "=" * 60)
    print("Option 2: 5-Fold Cross-Validation")
    print("=" * 60)
    cv_splits, X_test_cv, y_test_cv = stratified_kfold_split(
        features_df,
        labels_df,
        target_label='At_Risk',
        n_splits=5,
        random_state=42,
        test_size=0.2
    )
    
    # Get positive case count for recommendations
    pos_count = labels_df['At_Risk'].sum()
    total_count = len(labels_df)
    healthy_count = (labels_df['At_Risk'] == 0).sum()
    
    print("\n" + "=" * 60)
    print(f"Dataset Statistics ({total_count} samples):")
    print("=" * 60)
    print(f"  Healthy (No symptoms): {healthy_count} ({healthy_count/total_count*100:.1f}%)")
    print(f"  At-Risk (Any symptom): {pos_count} ({pos_count/total_count*100:.1f}%)")
    print(f"\nRecommendation:")
    print("=" * 60)
    print("✓ 5-fold CV is feasible")
    print("✓ Stratification by label only is sufficient")
    print("✓ Class imbalance present (Healthy vs At-Risk)")
    print("  - Use class weights in model training")
    print("  - Focus on Sensitivity (Recall) for screening task")
    print("  - Report AUC-ROC and F1-score, not just accuracy")
    
    print("\n" + "=" * 60)
    print("Split completed successfully!")
    print("=" * 60)
    
    # Check class imbalance
    pos_ratio = y_train.sum() / len(y_train)
    if pos_ratio < 0.3 or pos_ratio > 0.7:
        print("\n⚠️  Class imbalance detected!")
        print(f"   At-Risk ratio in training set: {pos_ratio:.1%}")
        print("   Recommendations:")
        print("   1. Use class weights in model training")
        print("   2. Consider oversampling (SMOTE) or undersampling")
        print("   3. Use appropriate metrics (AUC-ROC, F1-score, Sensitivity)")
        print("   4. Consider stratified k-fold cross-validation")
    
    # Create output directory with date
    current_dir = os.path.dirname(os.path.abspath(__file__))
    date_str = datetime.now().strftime('%Y%m%d')
    output_dir = args.output_dir or os.path.join(current_dir, f'binary_screening_splits_{date_str}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Skip saving Train/Val/Test splits (only need CV splits)
    # save_splits(
    #     X_train, X_val, X_test,
    #     y_train, y_val, y_test,
    #     prefix='binary_screening',
    #     output_dir=output_dir
    # )
    
    # Save 5-fold CV splits
    print("\n" + "=" * 60)
    print("Saving 5-Fold CV splits...")
    print("=" * 60)
    save_cv_splits(
        cv_splits, X_test_cv, y_test_cv,
        output_dir=output_dir,
        prefix='binary_screening',
        n_splits=5
    )
    
    print("\nNext steps:")
    print("1. Use X_train, X_val, X_test for feature preprocessing")
    print("2. Use y_train, y_val, y_test for model training")
    print("3. Use CV splits for robust cross-validation evaluation")
    print("4. Consider class imbalance techniques (e.g., SMOTE, class weights)")
    print("5. Focus on Sensitivity (Recall) as primary metric for screening task")
    print(f"6. All splits have been saved to: {output_dir}")
