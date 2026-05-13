# Skin2Mind: A Multimodal Framework for Mental Health Risk Screening via Facial Images and Structured Skin Reports

![Skin2Mind technical roadmap: mental health risk prediction from multimodal skin data (tabular skin reports and facial images)](figures/skin2mind-framework-overview.png)

*Overview figure rendered from the paper PDF ([`miccai-final.pdf`](miccai-final.pdf)).*

---

## Open-source bundle (this repository)

This repository is published as a **minimal bundle** containing only:

| Directory | Purpose |
|-----------|---------|
| **`script/`** | Runnable pipeline stages: tabular splits, tabular→text, Qwen text embeddings, PanDerm image embeddings, image-anchor fusion. |
| **`env/`** | Conda environment export and pip requirements for reproducing the runtime. |
| **`config/`** | Example environment file for path and hyperparameter wiring (`pipeline.env.example`). |
| **`figures/`** | Framework overview image for this README (rasterized from the paper PDF). |

Everything else (raw data, cropped images, embeddings, checkpoints, SLURM drivers, top-level `run_pipeline.sh`, etc.) is **out of scope for this release** and remains on your side. Treat this tree as a **drop-in `script/` + `env/` + `config/`** layer you place next to your own project root, data layout, and orchestration.

Scripts assume a **project root** directory: either set `PROJECT_ROOT` in `config/pipeline.env` or run commands from the parent folder that also holds your `data/` and paths referenced in the config.

---

## Layout (what is in this bundle)

```text
figures/
  skin2mind-framework-overview.png
script/
  exp1-tabular/
    data_split.py              # stratified k-fold CSV splits
    dataloader.py              # helpers for binary screening labels / merges
    train_include_categorical.py
  exp2-tabular-to-text-LLM/
    preprocess/skin-tab-to-text-v1.2.py
    qwen2.5-7b-no-instruct/get_embed.py
  exp3-skin-image/
    panderm-clip/get_embed.py
  exp4-fusion/
    ours/mlp_fusion_image_anchor.py
env/
  skin2mind_environment.yml
  skin2mind_requirements.txt
  README.md                    # environment notes
config/
  pipeline.env.example         # copy → pipeline.env and edit
  pipeline.env                 # local only; do not commit secrets
  pipeline_oldnames.env        # legacy reference
```

**Note:** If you add results or checkpoints under `script/`, keep them out of public git (see below).

---

## Environment (`env/`)

```bash
conda env create -f env/skin2mind_environment.yml
conda activate skin2mind
```

Or pip-only (after creating Python 3.10):

```bash
pip install -r env/skin2mind_requirements.txt
```

Details and CUDA notes: **`env/README.md`**. Image embedding typically needs **`open_clip`** / **`open-clip-torch`** in addition to the core stack.

---

## Configuration (`config/`)

```bash
cp config/pipeline.env.example config/pipeline.env
```

Edit paths so they resolve from your **project root** (see variables such as `RAW_SKIN_CSV`, `ENGLISH_CSV`, `SPLITS_DIR`, `TEXT_*`, `IMAGE_EMBED_DIR`, `FUSION_OUTPUT_DIR`). The example file documents the **AUC ≈ 0.8166** fusion setting (`IMAGE_FUSION_METHOD`, `HIDDEN_LAYERS`, etc.).

- **Version control:** commit **`config/pipeline.env.example`** only; keep real **`config/pipeline.env`** local if it contains private paths or tokens.

---

## Running stages (manual `python` invocations)

If you use a shell driver that `source`s `config/pipeline.env`, export the same variables before running. Otherwise substitute real paths for the placeholders below (`ENGLISH_CSV`, `SPLITS_DIR`, …).

### 1. Stratified splits (tabular)

```bash
python script/exp1-tabular/data_split.py \
  --skin-file ENGLISH_CSV \
  --output-dir SPLITS_DIR
```

Expected layout: `SPLITS_DIR/fold{k}/{train,valid,test}.csv` (and label sidecars if generated).

### 2. Tabular rows → text reports

```bash
python script/exp2-tabular-to-text-LLM/preprocess/skin-tab-to-text-v1.2.py \
  ENGLISH_CSV TEXT_RAW_DIR
```

### 3. Text embeddings (Qwen2.5-7B, non-instruct, mean pool + schema)

```bash
python script/exp2-tabular-to-text-LLM/qwen2.5-7b-no-instruct/get_embed.py \
  --input-dir TEXT_RAW_DIR \
  --output-dir TEXT_EMBED_DIR \
  --model-name Qwen/Qwen2.5-7B \
  --pooling mean \
  --include-schema
```

### 4. Image embeddings (PanDerm / DermLIP ViT-B/16)

```bash
python script/exp3-skin-image/panderm-clip/get_embed.py \
  --input-dir CROPPED_INPUT_DIR \
  --output-dir IMAGE_EMBED_DIR \
  --batch-size 32 \
  --overwrite
```

### 5. Image-anchor multimodal fusion (evaluation)

```bash
python script/exp4-fusion/ours/mlp_fusion_image_anchor.py \
  --image-embed-dir IMAGE_EMBED_DIR \
  --text-embed-dir TEXT_EMBED_DIR \
  --splits-dir SPLITS_DIR \
  --n-folds 5 \
  --image-fusion-method uv_addon_cross_white \
  --final-fusion-method residual_gate \
  --hidden-layers 128 64 \
  --max-iter 500 \
  --random-state 42 \
  --gate-lambda 1e-3 \
  --early-stopping-patience 20 \
  --dropout 0.3 \
  --output-dir FUSION_OUTPUT_DIR
```

Typical fusion outputs: `ours_embedding_results_table_test.csv`, `detailed_results.csv`, `best_checkpoints/fold*_best_model.pt` under `FUSION_OUTPUT_DIR`.

---

## Upstream steps **not** included in this three-folder release

The following are **not** shipped here; you must provide compatible artifacts or your own drivers:

- Raw Chinese skin CSV → English merged tabular (column translation, PID merge, image path columns).
- Input validation, image cropping, and SLURM / `run_pipeline.sh` orchestration.
- De-identification tables, sleep-psy CSVs, and schema prompts under `data/`.

If you later publish a fuller repo, you can reattach those pieces unchanged; this bundle stays the **portable code + env + config template** slice.

---

## Reference setting (reported reproduction)

- Image embeddings: PanDerm-CLIP ViT-B/16–style stack (`panderm-clip-16` in prose).
- Text embeddings: Qwen2.5-7B non-instruct, mean pooling, schema prefix enabled.
- Image fusion: `uv_addon_cross_white`; final fusion: `residual_gate`.
- Classifier MLP: hidden `128, 64`; dropout `0.3`; `max_iter` `500`; `random_state` `42`; `gate_lambda` `1e-3`.

Example reported test AUC (your cohort; new data will differ):

```text
0.8166 (0.0432)
```

---

## Git / redistribution notes

- **Intended open contents:** `script/`, `env/`, `config/pipeline.env.example` (and optionally `config/pipeline_oldnames.env` as documentation).
- **Do not commit:** raw or de-identified patient data, embeddings, checkpoints, logs, local `config/pipeline.env`, or large CSVs dropped under `script/`.
- Add a root `.gitignore` that excludes `data/`, `**/results/`, `**/*.pt`, `**/*.npy`, etc., when you initialize the public repo.

---

## License

Add your preferred `LICENSE` file at the repository root when you publish; it is not part of the three-folder bundle itself.
