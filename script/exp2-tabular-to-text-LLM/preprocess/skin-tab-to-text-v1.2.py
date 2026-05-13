#!/usr/bin/env python3
"""
Convert skin tabular data to natural language text format.
Each row is converted to: "The [feature] is [value]. The [feature] is [value]. ..."
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re


def column_to_natural_language(col_name: str) -> str:
    """
    Convert column name to natural language.
    Examples:
        skin_age -> "skin age"
        wrinkle_score -> "wrinkle score"
        left_eye_dark_circle_score -> "left eye dark circle score"
    """
    special_cases = {
        "skin_tone_evenness_level": "level (skin tone evenness)",
        "skin_tone_evenness_status": "status (skin tone evenness)",
    }
    if col_name in special_cases:
        return special_cases[col_name]

    # Replace underscores with spaces
    text = col_name.replace('_', ' ')
    # Add space before capital letters (if any)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return text.lower()


def format_value(value) -> str:
    """
    Format a value for natural language output.
    Handles NaN, None, percentages, coordinates, etc.
    """
    if pd.isna(value) or value == '' or str(value).strip() == 'nan':
        return None  # Skip empty values
    
    value_str = str(value).strip()
    
    # Handle percentage values (already have %)
    if '%' in value_str:
        return value_str
    
    # Handle coordinate tuples like "(40.2583,2.5455,129.6159)"
    if value_str.startswith('(') and value_str.endswith(')'):
        return value_str
    
    # Handle numeric values
    try:
        float_val = float(value_str)
        # If it's a whole number, return as int
        if float_val.is_integer():
            return str(int(float_val))
        # Otherwise, format with appropriate precision
        if abs(float_val) < 0.001:
            return f"{float_val:.6f}"
        elif abs(float_val) < 1:
            return f"{float_val:.4f}"
        else:
            return f"{float_val:.2f}".rstrip('0').rstrip('.')
    except (ValueError, TypeError):
        # Return as string for categorical values
        return value_str


def row_to_text(row: pd.Series, columns: list) -> str:
    """
    Convert a row to natural language text.
    Includes age and gender at the beginning if available.
    """
    sentences = []
    
    # Add age and gender at the beginning if available
    # Check for age column (case-insensitive)
    age_col = None
    for col in row.index:
        if col.lower() == 'age':
            age_col = col
            break
    
    if age_col and pd.notna(row[age_col]):
        age_value = format_value(row[age_col])
        if age_value is not None:
            sentences.append(f"The age is {age_value}.")
    
    # Check for gender column (case-insensitive)
    gender_col = None
    for col in row.index:
        if col.lower() == 'gender':
            gender_col = col
            break
    
    if gender_col and pd.notna(row[gender_col]):
        gender_value = format_value(row[gender_col])
        if gender_value is not None:
            sentences.append(f"The gender is {gender_value}.")
    
    # Add other features
    for col in columns:
        value = row[col]
        formatted_value = format_value(value)
        
        if formatted_value is None:
            continue  # Skip empty values
        
        feature_name = column_to_natural_language(col)
        sentence = f"The {feature_name} is {formatted_value}."
        sentences.append(sentence)
    
    return " ".join(sentences)


def convert_csv_to_text(
    csv_path: Path,
    output_dir: Path,
    start_col: str = "skin_age",
    end_col: str = "right_jawline_angle"
):
    """
    Convert CSV file to text files.
    
    Args:
        csv_path: Path to input CSV file
        output_dir: Directory to save output text files
        start_col: Starting column name (inclusive)
        end_col: Ending column name (inclusive)
    """
    print(f"Reading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Find column indices
    if start_col not in df.columns:
        raise ValueError(f"Start column '{start_col}' not found in CSV")
    if end_col not in df.columns:
        raise ValueError(f"End column '{end_col}' not found in CSV")
    
    start_idx = df.columns.get_loc(start_col)
    end_idx = df.columns.get_loc(end_col)
    
    selected_columns = df.columns[start_idx:end_idx + 1].tolist()
    print(f"  Selected {len(selected_columns)} columns (from '{start_col}' to '{end_col}')")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert each row to text
    print(f"\nConverting rows to text...")
    for idx, row in df.iterrows():
        text = row_to_text(row, selected_columns)
        
        # Generate output filename (prioritize PID column, then ID)
        if 'PID' in df.columns and pd.notna(row['PID']):
            # Use PID directly (e.g., P001, P002)
            pid_value = str(row['PID']).strip()
            filename = f"{pid_value}.txt"
        elif 'ID' in df.columns and pd.notna(row['ID']):
            # Use ID directly (e.g., P001, P002)
            id_value = str(row['ID']).strip()
            filename = f"{id_value}.txt"
        elif 'report_id' in df.columns and pd.notna(row['report_id']):
            filename = f"report_{int(row['report_id'])}.txt"
        elif 'Name' in df.columns and pd.notna(row['Name']):
            # Use name as filename (sanitize)
            name = str(row['Name']).strip()
            filename = f"{name.replace(' ', '_').replace('/', '_')}.txt"
        else:
            filename = f"row_{idx:04d}.txt"
        
        output_path = output_dir / filename
        
        # Write text file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)
        
        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx + 1}/{len(df)} rows...")
    
    print(f"\n✅ Conversion complete!")
    print(f"  Saved {len(df)} text files to: {output_dir}")
    
    # Print sample
    if len(df) > 0:
        sample_text = row_to_text(df.iloc[0], selected_columns)
        print(f"\nSample output (first row, first 200 chars):")
        print(f"  {sample_text[:200]}...")


if __name__ == "__main__":
    import sys
    
    # Default paths (use merged file with correct PIDs, age, gender)
    csv_path = Path(__file__).parent.parent.parent.parent / "data" / "skin-tabular" / "merged" / "20260120-skin_merged.csv"
    output_dir = Path(__file__).parent.parent.parent.parent / "data" / "skin-text" / "raw_v1.2"
    
    # Allow command line arguments
    if len(sys.argv) > 1:
        csv_path = Path(sys.argv[1])
    if len(sys.argv) > 2:
        output_dir = Path(sys.argv[2])
    
    convert_csv_to_text(
        csv_path=csv_path,
        output_dir=output_dir,
        start_col="skin_age",
        end_col="right_jawline_angle"
    )
