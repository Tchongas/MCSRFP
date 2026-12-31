# MCSR Fingerprint — Online & 24/7 Production Guide

Concise setup guide for training **`iron` / `diamond` / `netherite`** on Colab and running **24/7 continuous `.rrf` ingestion + alt-account checking** with SQLite WAL.

---

## 1. Model Tiers
| Tier | Channels | Width / Emb | Params | Use |
|---|---|---:|---:|---|
| `bedrock` | 23 (legacy) | 64 / 64-d | ~230k | Frozen baseline fallback (`s44-60ep`) |
| `iron` | 16 (lean) | 48 / 64-d | ~125k | Fast / lightweight |
| `diamond` *(default)* | 16 (lean) | 64 / 64-d | ~224k | Balanced lean production |
| `netherite` | 16 (lean) | 128 / 128-d | ~0.90M | Flagship high-capacity |

---

## 2. Google Drive Layout (`My Drive / mcsrfp /`)
```text
My Drive / mcsrfp /
├── data_<hash>.tar    # Optional: only needed to train/eval models
├── prod.sqlite3       # 24/7 SQLite WAL vector store (~10–25 MB)
└── runs /             # Checkpoints (best.pt) & reports (auto-synced)
```

---

## 3. Colab Setup (Notebook: `colab_runner.ipynb`)
1. Open [`colab_runner.ipynb`](colab_runner.ipynb) in Google Colab (**Runtime → T4 GPU**).
2. Run **Section 0** (mounts Drive, pulls repo, installs deps including `zstandard`).
3. **To train a new tier:** run **Section 1** (pick `TIER`, `SEEDS = (42, 43)`) → **Section 2** (Gate M & S7 vs `bedrock`).
4. **To run 24/7 ingestion & alt checks:** skip Sections 1–2 and run **Section 3**:
   - **3A** copies `prod.sqlite3` from Drive → `/content/prod.sqlite3`, ingests `.rrf` files in RAM (zero `.npz` written), and backs up cleanly to Drive after every batch.
   - **3B** runs `mcsrfp check <suspect.rrf>` and prints the Top-15 most similar player pairs.

---

## 4. Local PC / VPS Continuous Ingestion (No Drive Copy Needed)
```bash
# 1. Install (inside TCC virtualenv or any Python 3.11+ env)
pip install -e . pyarrow pyyaml scikit-learn tabulate zstandard rich

# 2. One-shot ingest of a folder of .rrf replays (skips already-seen files in O(1))
mcsrfp prod-ingest /path/to/replays --ckpt runs/<tier>/best.pt --db data/prod.sqlite3 --max-runs 60

# 2b. 24/7 continuous watcher (Ctrl+C safe; polls every 60s, embeds only new .rrf files)
mcsrfp prod-watch /path/to/replays --ckpt runs/<tier>/best.pt --db data/prod.sqlite3 --interval 60

# 3. Check a suspect .rrf (~1-2s, returns top-K players + old/middle/recent bin + verdict)
mcsrfp check /path/to/suspect.rrf --ckpt runs/<tier>/best.pt --db data/prod.sqlite3

# 3b. List Top-20 most similar player pairs across the entire SQLite database
mcsrfp prod-pairs --db data/prod.sqlite3 --topk 20

# 4. Re-embed everything if you ever swap to a new checkpoint
mcsrfp prod-reembed /path/to/replays --ckpt runs/<new_tier>/best.pt --db data/prod_v2.sqlite3
```

---

## 5. Packing a Capped Training Bundle (PC → Drive)
Only needed when training new models on Colab:
```powershell
python scripts/pack_colab_data.py --max-runs-per-player 60
```
Upload the generated `data_<hash>.tar` to `My Drive / mcsrfp /`. *(Never includes `data/private/` or `.rrf` files.)*
