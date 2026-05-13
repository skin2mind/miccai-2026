'''
Data loader for binary screening task (方案一).

This module loads and merges sleep-psy and skin data, and creates a binary
label for Healthy (No) vs At-Risk (Any Symptom): 
- 0 = Healthy (No symptoms)
- 1 = At-Risk (Any symptom present)
'''

import pandas as pd
import numpy as np
import os
from typing import Tuple

# Define DSM5 labels for compatibility with shared data_split module
DSM5_LABELS = [
    'Depression', 'Anger', 'Mania', 'Anxiety', 'Somatization', 'Sleep', 'OCD', 'Substance_Use'
]


# Note: parse_binary_screening_label is no longer needed since labels are already in skin data
# Keeping it for backward compatibility if needed elsewhere
def parse_binary_screening_label(label_str: str) -> int:
    """
    Parse Level1_Continue_Level2 and convert to binary screening label.
    
    Args:
        label_str: String containing DSM5 labels, e.g., "Depression; Anger" or "No"
    
    Returns:
        0 if "No", 1 otherwise
    """
    if pd.isna(label_str) or str(label_str).strip() == '' or str(label_str).strip() == 'nan':
        return 1
    
    label_str = str(label_str).strip()
    label_lower = label_str.lower()
    
    # "No" -> 0 (Healthy), everything else -> 1 (At-Risk)
    if label_lower == 'no':
        return 0
    else:
        return 1


def load_data(
    skin_path: str = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load skin data with ID and label columns already present.
    
    Args:
        skin_path: Path to skin CSV file (should have ID in first column and label in second column)
    
    Returns:
        Tuple of (features_df, labels_df)
        - features_df: DataFrame with all skin phenotype features (ID in first column)
        - labels_df: DataFrame with 'At_Risk' binary label (0=Healthy, 1=At-Risk)
    """
    # Set default path relative to project root
    if skin_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.join(script_dir, '..', '..')  # Go up from script/exp_1 to project root
        skin_path = os.path.join(project_root, 'data', 'curated', 'skin', '20260120-skin_english.csv')
    
    # Load skin data
    print(f"Loading skin data from: {skin_path}")
    # Use skipinitialspace to handle spaces in column names
    skin_df = pd.read_csv(skin_path, skipinitialspace=True)
    print(f"  Loaded {len(skin_df)} rows, {len(skin_df.columns)} columns")
    
    # Check for ID/PID and label columns
    id_col = None
    label_col = None
    
    for col in skin_df.columns:
        col_stripped = col.strip()
        if col_stripped == 'ID' or col_stripped == 'PID':
            id_col = col
        elif col_stripped == 'label':
            label_col = col
    
    if id_col is None:
        raise ValueError("Could not find 'ID' or 'PID' column in skin data. Expected ID/PID in first column.")
    if label_col is None:
        raise ValueError("Could not find 'label' column in skin data. Expected label in second column.")
    
    print(f"  Found ID column: '{id_col}'")
    print(f"  Found label column: '{label_col}'")
    
    # Clean ID and label columns
    skin_df['ID_clean'] = skin_df[id_col].astype(str).str.strip()
    skin_df['label_clean'] = skin_df[label_col].astype(float)  # Convert to float to handle NaN
    
    # Filter: keep only rows with valid P001 format IDs/PIDs and valid labels
    valid_mask = (
        skin_df['ID_clean'].notna() & 
        (skin_df['ID_clean'] != '') & 
        (skin_df['ID_clean'] != 'nan') &
        (skin_df['ID_clean'].str.match(r'^P\d{3}$', na=False)) &
        skin_df['label_clean'].notna()
    )
    skin_df = skin_df[valid_mask].copy()
    skin_df = skin_df.reset_index(drop=True)
    
    print(f"After filtering: {len(skin_df)} rows with valid ID and label")
    
    # Create labels DataFrame
    final_labels = pd.DataFrame({
        'ID': skin_df['ID_clean'].values,
        'At_Risk': skin_df['label_clean'].astype(int).values  # Convert to int (0 or 1)
    })
    
    # Create features DataFrame (exclude ID, label, and temporary columns)
    exclude_cols = ['ID_clean', 'label_clean', id_col, label_col]
    feature_cols = [col for col in skin_df.columns if col not in exclude_cols]
    merged_features = skin_df[feature_cols].copy()
    
    # Add ID back as first column for reference
    merged_features.insert(0, 'ID', skin_df['ID_clean'].values)
    
    healthy_count = (final_labels['At_Risk'] == 0).sum()
    at_risk_count = final_labels['At_Risk'].sum()
    
    print(f"\nFinal dataset:")
    print(f"  Features: {len(merged_features)} rows, {len(merged_features.columns)} columns")
    print(f"  Labels: {len(final_labels)} rows")
    print(f"  Healthy (At_Risk=0): {healthy_count}")
    print(f"  At-Risk (At_Risk=1): {at_risk_count}")
    
    return merged_features, final_labels


def get_binary_labels(labels_df: pd.DataFrame) -> np.ndarray:
    """
    Get binary labels for the screening task.
    
    Args:
        labels_df: DataFrame with 'At_Risk' column
    
    Returns:
        Binary labels as numpy array (0=Healthy, 1=At-Risk)
    """
    if 'At_Risk' not in labels_df.columns:
        raise ValueError(f"'At_Risk' column not found in labels_df. Available columns: {labels_df.columns.tolist()}")
    
    return labels_df['At_Risk'].values

