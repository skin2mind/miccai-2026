#!/usr/bin/env python3
"""
Extract image embeddings from DermLIP model for skin analysis images.

Uses open_clip with the DermLIP checkpoint: hf-hub:redlessone/DermLIP_ViT-B-16
"""

import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import open_clip


def parse_args():
    parser = argparse.ArgumentParser(description="Extract DermLIP embeddings from skin images")
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Input directory containing patient subdirectories with images (e.g., data/skin-cropped/20260120)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for .npy embeddings (default: data/skin-embeddings/panderm-clip-16)"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="hf-hub:redlessone/DermLIP_ViT-B-16",
        help="Model name/checkpoint (default: DermLIP_ViT-B-16)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for processing images (default: 32)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npy files"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to use (default: auto, uses cuda if available)"
    )
    return parser.parse_args()


def load_model(model_name: str, device: torch.device):
    """Load DermLIP model and preprocessing."""
    print(f"Loading model: {model_name}")
    model, _, preprocess = open_clip.create_model_and_transforms(model_name)
    model = model.to(device)
    model.eval()
    
    # Freeze model parameters
    for p in model.parameters():
        p.requires_grad = False
    
    print(f"✅ Model loaded on device: {device}")
    return model, preprocess


def extract_embedding(
    image_path: Path,
    model,
    preprocess,
    device: torch.device,
) -> Optional[np.ndarray]:
    """Extract embedding from a single image."""
    try:
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        image_tensor = preprocess(image).unsqueeze(0).to(device)
        
        # Extract embedding
        with torch.inference_mode(), torch.autocast(device_type=device.type if device.type == "cuda" else "cpu"):
            image_features = model.encode_image(image_tensor)
            # Normalize features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Convert to numpy
        embedding = image_features.cpu().float().numpy().squeeze(0)  # [D]
        
        # Cleanup
        del image_tensor, image_features
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        return embedding
    except Exception as e:
        print(f"  ❌ Error processing {image_path.name}: {e}")
        return None


def process_batch(
    image_paths: list[Path],
    model,
    preprocess,
    device: torch.device,
) -> list[tuple[Path, Optional[np.ndarray]]]:
    """Process a batch of images."""
    results = []
    for img_path in image_paths:
        emb = extract_embedding(img_path, model, preprocess, device)
        results.append((img_path, emb))
    return results


def get_output_filename(image_path: Path, patient_dir: Path) -> str:
    """Generate output filename from image path.
    
    Example:
        P001/P001-Cross-cropped.jpg -> P001-Cross.npy
        P001/P001-UV-cropped.jpg -> P001-UV.npy
        P001/P001-White-cropped.jpg -> P001-White.npy
    """
    # Get patient ID from directory name
    patient_id = patient_dir.name
    
    # Get image type from filename (remove patient_id prefix and -cropped.jpg suffix)
    img_name = image_path.stem  # e.g., "P001-Cross-cropped"
    img_type = img_name.replace(f"{patient_id}-", "").replace("-cropped", "")
    
    return f"{patient_id}-{img_type}.npy"


def process_folder(
    input_dir: Path,
    output_dir: Path,
    model,
    preprocess,
    device: torch.device,
    batch_size: int,
    overwrite: bool,
):
    """Process all images in patient subdirectories."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all patient directories
    patient_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    
    if not patient_dirs:
        print(f"⚠️  No patient directories found in {input_dir}")
        return
    
    print(f"📁 Found {len(patient_dirs)} patient directories")
    
    # Collect all image files
    all_images = []
    for patient_dir in patient_dirs:
        # Find all image files in this patient directory
        image_files = sorted(patient_dir.glob("*.jpg")) + sorted(patient_dir.glob("*.png"))
        for img_path in image_files:
            output_filename = get_output_filename(img_path, patient_dir)
            output_path = output_dir / output_filename
            
            if output_path.exists() and not overwrite:
                continue
            
            all_images.append((img_path, output_path, patient_dir))
    
    if not all_images:
        print("⚠️  No images to process (all already exist or no images found)")
        return
    
    print(f"🚀 Processing {len(all_images)} images...")
    
    # Process in batches
    processed = 0
    skipped = 0
    errors = 0
    
    for i in tqdm(range(0, len(all_images), batch_size), desc="Batches"):
        batch = all_images[i:i + batch_size]
        batch_paths = [item[0] for item in batch]
        batch_outputs = [item[1] for item in batch]
        
        # Process batch
        results = process_batch(batch_paths, model, preprocess, device)
        
        # Save embeddings
        for (img_path, output_path, _), (_, embedding) in zip(batch, results):
            if embedding is None:
                errors += 1
                continue
            
            # Validate embedding
            if not np.all(np.isfinite(embedding)):
                print(f"  ⚠️  Non-finite embedding for {img_path.name}, skipping")
                errors += 1
                continue
            
            # Save as float32 numpy array
            np.save(output_path, embedding.astype(np.float32))
            processed += 1
    
    print(f"\n✅ Completed:")
    print(f"   Processed: {processed}")
    print(f"   Skipped (already exists): {skipped}")
    print(f"   Errors: {errors}")


def main():
    args = parse_args()
    
    # Get project root
    project_root = Path(__file__).parent.parent.parent.parent
    
    # Setup paths
    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = project_root / input_dir
    
    if not input_dir.exists():
        print(f"❌ Error: Input directory does not exist: {input_dir}")
        return 1
    
    if args.output_dir is None:
        output_dir = project_root / "data" / "skin-embeddings" / "panderm-clip-16"
    else:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = project_root / output_dir
    
    # Setup device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"✅ Using device: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load model
    model, preprocess = load_model(args.model_name, device)
    
    # Process images
    process_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        model=model,
        preprocess=preprocess,
        device=device,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )
    
    print("\n🎉 All Done!")
    return 0


if __name__ == "__main__":
    exit(main())

