# HybridSwarm_TextClassification

Text classification on the AG News dataset using baseline models (LSTM, CNN, BERT) and swarm-optimized models (PSO, GWO, ACO, Firefly, hybrid PSO-GWO) for hyperparameter tuning and feature selection.

## Project structure

```
notebooks/
  01_data_preprocessing.ipynb     # cleaning, TF-IDF, SVD
  02_baseline_models.ipynb        # LSTM / CNN / BERT baselines
  03_swarm_optimization.ipynb     # PSO / GWO hyperparameter search
  03a_other_optimization.ipynb    # grid / random search comparisons
  03b_other_optimization.ipynb
  04_hybrid_experiments.ipynb     # hybrid swarm experiments
  feature_selection_swarm.ipynb   # swarm-based feature selection
src/
  models.py                       # model definitions
  swarm_algorithms*.py            # swarm optimizer implementations
  predict_text.py                 # inference helper
outputs/                          # result tables and plots
results/                          # feature-selection results and plots
requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Data and trained models

The dataset, processed features and trained models are too large for git, so they are attached to the
[v2.0 release](https://github.com/Shalin056/HybridSwarm_TextClassification/releases/tag/v2.0).
Download the zips you need and unzip them in the repository root (each zip already contains its `data/`, `outputs/models/` or `results/` paths):

| Asset | Contents |
|---|---|
| `data_raw_AG_news.zip` | AG News train/test CSVs (`data/raw/AG_news/`) |
| `data_processed_core.zip` | Preprocessed CSVs, TF-IDF vectorizer, SVD model |
| `data_processed_tfidf_full.zip` | Full TF-IDF matrices (~5 GB unzipped) |
| `models.zip` | Trained Keras models (`outputs/models/`) |
| `feature_selection_data.zip` | Feature-selected matrices per swarm algorithm |

The SVD-reduced matrices (`train_tfidf_reduced.pkl`, `test_tfidf_reduced.pkl`, ~2 GB) are too large to attach here (a Google Drive link will be added). You can also rebuild them from the SVD model and full TF-IDF matrices above (after unzipping `data_processed_core.zip` and `data_processed_tfidf_full.zip`). The test matrix comes out identical; the train matrix matches up to tiny floating-point differences, because the original was produced with `fit_transform`:

```python
import pickle
svd = pickle.load(open("data/processed/svd_model.pkl", "rb"))
for split in ("train", "test"):
    tfidf = pickle.load(open(f"data/processed/{split}_tfidf.pkl", "rb"))
    pickle.dump(svd.transform(tfidf), open(f"data/processed/{split}_tfidf_reduced.pkl", "wb"))
```

To start from scratch instead, put only the AG News CSVs in `data/raw/AG_news/` and run the notebooks in order.

## Versions

- `v1.0`: first version (baseline + PSO/GWO/hybrid LSTM).
- `v2.0`: feature-selection experiments (ACO, Firefly, GWO, PSO, hybrid PSO-GWO), grid/random search comparisons, data and models as release assets.
