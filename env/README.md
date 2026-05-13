# skin2mind environment files

This directory contains exports of the **`skin2mind`** conda environment used for the Skin2Mind pipeline (tabular processing, Qwen text embeddings, PanDerm-style image embeddings, and fusion experiments).

## Files

| File | Description |
|------|-------------|
| **`skin2mind_environment.yml`** | Full conda environment specification (`conda env create -f ...`). |
| **`skin2mind_requirements.txt`** | Pip-style dependency list (for pip-only installs or inspection). |

## Snapshot metadata (export date: 2026-01-26)

These versions reflect the machine that produced the export; **your resolved versions may differ** after `conda env update` or platform-specific wheels.

- **Environment name:** `skin2mind`
- **Python:** 3.10.x (see the YAML for the exact pin at export time)

### Deep learning

- PyTorch: 2.10.0+cu128 (CUDA 12.8) — adjust if your cluster uses another CUDA major.
- Transformers: 5.1.0
- Accelerate: 1.12.0

### Tabular / ML utilities

- NumPy: 1.26.4
- Pandas: 2.3.3
- scikit-learn: 1.7.2
- SciPy: 1.15.3

## Usage

### Recreate with conda (recommended)

From the repository root (parent of `env/`):

```bash
conda env create -f env/skin2mind_environment.yml
conda activate skin2mind
```

### Install with pip only

Create a **Python 3.10** virtual environment first, then:

```bash
pip install -r env/skin2mind_requirements.txt
```

You may need to install **PyTorch** separately for your CUDA / CPU target from [pytorch.org](https://pytorch.org). Image embedding scripts typically also need **`open-clip-torch`** (or equivalent) if not already pulled in.

## Notes

1. The export targets **GPU nodes** with CUDA 12.8–compatible PyTorch wheels. On CPU-only machines, `torch.cuda.is_available()` will be `False`; that is expected.
2. Some entries in `requirements.txt` use normal version pins, while the live conda env may still contain **local build paths** for a few packages; treat the YAML as the primary reproducibility artifact when in doubt.
3. After major upgrades, regenerate `skin2mind_environment.yml` from a clean solve on your target OS/GPU stack and bump the snapshot note above.

## See also

Repository overview and how this bundle fits together: **`../README.md`**.
