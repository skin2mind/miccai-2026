#!/usr/bin/env python3
"""
Extract embeddings from Qwen2.5-7B (non-instruct) model for skin analysis records.
Uses AutoModel (not AutoModelForCausalLM) for clean embedding extraction without instruction bias.
Supports mean pooling and EOS pooling.
"""

import os
import sys
import argparse
import torch
import gc
import numpy as np
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

# ==========================================
# 1. Configuration
# ==========================================
def get_model_dir_name(model_name: str) -> str:
    """Extract directory name from model name."""
    if '/' in model_name:
        model_name = model_name.split('/')[-1]
    return model_name.lower()

def parse_args():
    parser = argparse.ArgumentParser(description="Extract embeddings from Qwen2.5-7B (non-instruct)")
    parser.add_argument(
        "--use-4bit",
        action="store_true",
        help="Use 4-bit quantization (default: False, use full precision)"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Input directory containing .txt files (e.g., data/skin-text/raw_v1)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for .npy embeddings"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help="Model name or path (default: Qwen/Qwen2.5-7B)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum sequence length (default: None, uses model's model_max_length)"
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=["mean", "eos"],
        help="Pooling method: 'mean' for mean pooling, 'eos' for last token (default: mean)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for processing (default: 1)"
    )
    parser.add_argument(
        "--include-schema",
        action="store_true",
        help="Include schema prefix before report text (default: False, report only)"
    )
    return parser.parse_args()

# ==========================================
# 2. Load Model
# ==========================================
def load_model(model_name: str, use_4bit: bool, device: torch.device):
    """Load Qwen2.5-7B (non-instruct) model using AutoModel for embedding extraction.
    
    Args:
        model_name: Model identifier (e.g., "Qwen/Qwen2.5-7B")
        use_4bit: Whether to use 4-bit quantization
        device: Device (cuda or cpu)
    """
    print(f"Loading {model_name}...")
    print(f"  Mode: {'4-bit quantization' if use_4bit else 'Full precision'}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    # Set pad_token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model (AutoModel, not AutoModelForCausalLM)
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        model = AutoModel.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto" if device.type == 'cuda' else None,
            trust_remote_code=True
        )
    else:
        dtype = torch.float16 if device.type == 'cuda' else torch.float32
        
        # Try different parameter names based on transformers version compatibility
        # Some versions use 'dtype', others use 'torch_dtype', and some don't support it
        model_kwargs = {
            "device_map": "auto" if device.type == 'cuda' else None,
            "trust_remote_code": True
        }
        
        # Try loading with dtype parameter (newer transformers)
        try:
            model = AutoModel.from_pretrained(
                model_name,
                dtype=dtype,
                **model_kwargs
            )
        except TypeError:
            # If dtype doesn't work, try torch_dtype (older transformers)
            try:
                model = AutoModel.from_pretrained(
                    model_name,
                    torch_dtype=dtype,
                    **model_kwargs
                )
            except TypeError:
                # If neither works, load without dtype and convert after loading
                model = AutoModel.from_pretrained(
                    model_name,
                    **model_kwargs
                )
                # Convert to desired dtype after loading
                if device.type == 'cuda':
                    model = model.to(dtype)
        
        if device.type == 'cpu':
            model = model.to(device)
    
    model.eval()
    # Freeze model parameters
    for p in model.parameters():
        p.requires_grad = False
    
    print(f"  Model loaded on device: {next(model.parameters()).device}")
    return model, tokenizer

# ==========================================
# 3. Extract Embedding
# ==========================================
def get_embedding(text: str, model, tokenizer, max_length: int, pooling: str = "mean"):
    """
    Extract embedding from text using the model.
    
    Args:
        text: Input text to encode (raw text, no chat template)
        model: Loaded AutoModel
        tokenizer: Loaded tokenizer
        max_length: Maximum sequence length
        pooling: "eos" for last token, "mean" for mean pooling
    """
    # Direct tokenization (no chat template, no system prompt)
    tokenizer_kwargs = {
        "return_tensors": "pt",
        "padding": True,
        "truncation": True
    }
    if max_length is not None:
        tokenizer_kwargs["max_length"] = max_length
    
    inputs = tokenizer(text, **tokenizer_kwargs).to(model.device)
    
    # Extract embedding
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
        hidden_states = outputs.last_hidden_state  # [batch_size, seq_len, hidden_dim]
        
        if pooling == "eos":
            # Last non-padding token pooling (correct way)
            attention_mask = inputs["attention_mask"][0]  # [seq_len]
            last_idx = attention_mask.sum().item() - 1  # Index of last non-padding token
            embedding = hidden_states[0, last_idx, :].cpu().float().numpy()
        else:  # mean pooling
            # Mean pooling with attention mask
            # Convert to float32 before calculation to avoid numerical overflow
            hidden_states_f32 = hidden_states.float()  # [batch_size, seq_len, hidden_dim]
            attention_mask = inputs["attention_mask"].unsqueeze(-1).float()  # [batch_size, seq_len, 1]
            # Sum over sequence dimension, divide by number of non-padding tokens
            embedding = (hidden_states_f32 * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
            embedding = embedding.squeeze(0).cpu().numpy()
    
    # Clean up
    del inputs, outputs
    torch.cuda.empty_cache()
    
    return embedding

# ==========================================
# 4. Load Schema
# ==========================================
def load_schema(project_root: Path) -> str:
    """Load schema text from file."""
    schema_file = project_root / "data" / "skin-text" / "system_prompt" / "schema.text"
    if schema_file.exists():
        with open(schema_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    else:
        print(f"  ⚠️  Schema file not found: {schema_file}")
        return ""

# ==========================================
# 5. Process Files
# ==========================================
def process_folder(input_dir: str, output_dir: str, model, tokenizer, max_length: int, 
                   tag: str = "", pooling: str = "mean", include_schema: bool = False,
                   schema_text: str = ""):
    """Process all .txt files in input_dir and save embeddings to output_dir."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all .txt files
    files = sorted(input_path.glob("*.txt"))
    print(f"\n🚀 Processing {tag}: {len(files)} files")
    print(f"   Input: {input_dir}")
    print(f"   Output: {output_dir}")
    print(f"   Pooling: {pooling}")
    print(f"   Include schema: {include_schema}")
    
    if len(files) == 0:
        print(f"  ⚠️  No .txt files found in {input_dir}")
        return
    
    processed = 0
    skipped = 0
    errors = 0
    
    for fp in tqdm(files, desc=f"Processing {tag}"):
        pid = fp.stem  # e.g., "P001" from "P001.txt"
        out_path = output_path / f"{pid}.npy"
        
        # Skip if already exists
        if out_path.exists():
            skipped += 1
            continue
        
        # Read text
        try:
            with open(fp, "r", encoding="utf-8") as f:
                report_text = f.read().strip()
        except Exception as e:
            print(f"  ❌ Error reading {fp.name}: {e}")
            errors += 1
            continue
        
        if not report_text:
            print(f"  ⚠️  Empty file: {fp.name}")
            skipped += 1
            continue
        
        # Combine schema + report if needed
        if include_schema and schema_text:
            # Add [REPORT] separator between schema and report
            text = schema_text.strip() + "\n\n[REPORT]\n\n" + report_text
        else:
            # Report only: still add [REPORT] marker for consistency
            text = "[REPORT]\n\n" + report_text
        
        # Extract embedding
        try:
            embedding = get_embedding(text, model, tokenizer, max_length, pooling=pooling)
            np.save(out_path, embedding)
            processed += 1
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  ❌ OOM on {fp.name}. Skipping.")
                torch.cuda.empty_cache()
                gc.collect()
                errors += 1
            else:
                print(f"  ❌ Error on {fp.name}: {e}")
                errors += 1
        except Exception as e:
            print(f"  ❌ Unexpected error on {fp.name}: {e}")
            errors += 1
    
    print(f"\n✅ Completed {tag}:")
    print(f"   Processed: {processed}")
    print(f"   Skipped (already exists): {skipped}")
    print(f"   Errors: {errors}")

# ==========================================
# 6. Main
# ==========================================
def main():
    args = parse_args()
    
    # Get project root
    project_root = Path(__file__).parent.parent.parent.parent
    
    # Setup paths
    input_dir = project_root / args.input_dir
    
    # Load schema if needed
    schema_text = ""
    if args.include_schema:
        schema_text = load_schema(project_root)
        if not schema_text:
            print("  ⚠️  Warning: Schema requested but not found. Proceeding with report only.")
    
    # Auto-generate output directory if not specified
    if args.output_dir is None:
        model_dir_name = get_model_dir_name(args.model_name)
        input_dir_name = Path(args.input_dir).name
        precision_suffix = "4bit" if args.use_4bit else "full"
        pooling_suffix = args.pooling
        schema_suffix = "schema" if args.include_schema else "report_only"
        output_dir = project_root / "data" / "skin-text" / f"embed-{model_dir_name}" / f"qwen_no_instruct_text_{input_dir_name}_{pooling_suffix}_{precision_suffix}_{schema_suffix}"
        print(f"📁 Auto-generated output directory: {output_dir}")
    else:
        output_dir = project_root / args.output_dir
    
    # Validate input directory
    if not input_dir.exists():
        print(f"❌ Error: Input directory does not exist: {input_dir}")
        sys.exit(1)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load model
    model, tokenizer = load_model(args.model_name, args.use_4bit, device)
    
    # Determine tag from input directory name
    tag = Path(args.input_dir).name
    if args.include_schema:
        tag += "_schema"
    else:
        tag += "_report_only"
    
    # Process files
    process_folder(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        model=model,
        tokenizer=tokenizer,
        max_length=args.max_length,
        tag=tag,
        pooling=args.pooling,
        include_schema=args.include_schema,
        schema_text=schema_text
    )
    
    print("\n🎉 All Done!")

if __name__ == "__main__":
    main()

