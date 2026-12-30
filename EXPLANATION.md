# HybridSwarm Text Classification: Study Guide

This guide explains the whole project, from the first idea to its current state.

**How to read the labels in this guide**

| Label | Meaning |
|---|---|
| (no label) | Read directly from the code, notebooks, result files or git history |
| **Checked** | Not written in the repo. I ran the code or the released v2.0 files while writing this guide and saw this result |
| **Likely reason** | The repo does not say why. This is the most probable reason |

## Table of contents

1. [Project in 30 seconds](#1-project-in-30-seconds)
2. [The problem](#2-the-problem)
3. [The solution](#3-the-solution)
4. [Tools and languages](#4-tools-and-languages)
5. [Architecture](#5-architecture)
6. [Project flow](#6-project-flow)
7. [File-by-file guide](#7-file-by-file-guide)
8. [Key concepts](#8-key-concepts)
9. [Project journey](#9-project-journey)
10. [Current status](#10-current-status)
11. [Interview questions](#11-interview-questions)
12. [Quick revision sheet](#12-quick-revision-sheet)

---

## 1. Project in 30 seconds

Say this out loud:

> "I built a text classifier that sorts news into four topics: World, Sports, Business and Sci/Tech. It uses the AG News dataset, with 120,000 training articles and 7,600 test articles. I turned the text into TF-IDF numbers and trained LSTM, CNN and BERT baselines. Then I used swarm algorithms, such as Particle Swarm and Grey Wolf, to choose the LSTM's settings. I also built a hybrid of the two, and compared everything with grid search and random search.
>
> The tuned LSTM reached about 89.4% test accuracy. The honest finding is that every tuning method landed within about half a point of the others and of a fair baseline. So the main lesson was about careful evaluation, not about one magic optimizer."

**Three numbers to memorise**

| Number | What it is |
|---|---|
| **89.4%** | Best tuned LSTM in the main results file (GWO and grid search tie at 0.8936) |
| **88.5%** | Baseline LSTM on 2,000 reduced features |
| **89.0% to 89.2%** | Baseline LSTM on the same 5,000 features the tuned models use. This is the fair comparison |

**Remember this:** Four news topics, an LSTM on TF-IDF, tuned by swarms, about 89.4%, and tuning added very little.

---

## 2. The problem

### What it is

There are two problems, one inside the other.

1. **Text classification.** This means giving a piece of text one label from a fixed list. Here the text is a news description and the labels are World, Sports, Business and Sci/Tech.
2. **Hyperparameter tuning.** A *hyperparameter* is a setting you choose before training, such as the size of the network. The model does not learn it. Good values are hard to guess.

### Who has it

- **Text classification:** news sites, search tools, support teams and anyone who must sort a lot of text.
- **Hyperparameter tuning:** anyone who trains machine learning models.

The original folder name is "APM 523 Optimization", so this began as a university optimization course project. That is why the focus is on optimizers and not on a product.

### Why it matters

- Sorting text by hand is slow and does not scale.
- Testing one group of settings means training a whole model. That is expensive.
- Trying every combination grows very fast. With 10 choices for each of 3 settings, you need 1,000 trainings.
- So we want a method that finds good settings with few trainings.

**Remember this:** The outer problem is sorting news. The inner problem, and the real focus, is finding good model settings cheaply.

---

## 3. The solution

### The idea in steps

1. Clean the news text.
2. Turn each text into 5,000 numbers with TF-IDF (word importance scores).
3. Train simple baselines: LSTM, CNN and BERT. A *baseline* is a simple reference result to beat.
4. Let a swarm of candidates search for good LSTM settings. The three settings are `lstm_units`, `dropout_rate` and `batch_size`.
5. Score each candidate by training a small LSTM on a small part of the data and measuring validation accuracy.
6. Retrain the best candidate on the full training set.
7. Test it once on the 7,600 test articles.
8. Compare with grid search and random search.

A second experiment uses the same swarm idea to choose **which words to keep**. This is called *feature selection*.

### Real-life analogy

Imagine ten friends looking for the best restaurant in a new city.

- Each friend stands at one place. That place is one group of settings.
- Each friend tastes the food. That is training a model and measuring its score.
- They share results by phone. Everyone moves a little towards the best place found so far.
- After a few rounds, most friends gather near a good area.

**PSO** is friends who remember their own best place and the group's best place. **GWO** is a pack that follows its top three members. **The hybrid** starts with PSO to explore, then switches to GWO to close in.

**Remember this:** Each swarm member is one set of hyperparameters, and its score is validation accuracy.

---

## 4. Tools and languages

The repo does not record why each tool was chosen. So every entry in the "Why" column is a **Likely reason**.

| Tool (version in `requirements.txt`) | What it does here | Why (Likely reason) | Alternatives |
|---|---|---|---|
| Python (3.12.7, printed in notebook 04) | Main language | Standard for machine learning | R, Julia |
| Jupyter notebooks (not in `requirements.txt`) | Run the experiments and keep outputs | Easy to explore and show results | Plain scripts, Google Colab |
| NumPy 1.26.4 | Arrays, and all the swarm maths | Fast vector maths | PyTorch tensors, JAX |
| pandas 2.2.2 | Reads CSVs, builds result tables | Simple table handling | Polars |
| NLTK 3.9.1 | Splits text into words, supplies the stopword list | Simple, classic text toolkit | spaCy |
| scikit-learn 1.5.1 | TF-IDF, SVD, chi-squared filter, data split, metrics | Reliable, one common API | Gensim |
| TensorFlow / Keras 2.19.0 | Builds and trains LSTM and CNN | High-level API, little code | PyTorch |
| Keras 3.9.0 | The Keras 3 version used by TensorFlow | Pinned because newer versions (3.16) clash with NumPy 1.26.4 in the learning-rate scheduler | |
| tf_keras 2.19.0 | Builds, trains, saves and loads BERT | Required by the Transformers BERT classes | PyTorch version of BERT |
| Transformers 4.50.0 | Loads pre-trained BERT and its tokenizer | Standard source for BERT | TensorFlow Hub |
| matplotlib 3.9.2, seaborn 0.13.2 | Charts | Standard plotting tools | Plotly |
| Own swarm code (`src/swarm_algorithms*.py`) | PSO, GWO, ACO, Firefly, Bee Swarm, hybrids | The course is about optimization, so writing them shows understanding | PySwarms, Optuna, KerasTuner |
| pickle (built in) | Saves vectorizer, SVD model and matrices | Quick for Python objects | joblib, Parquet, `.npz` |
| GitHub Releases + `download_data.py` | Stores big files outside git and restores them | Data is too large for git (stated in the README) | Git LFS, DVC, S3 |

**Two Keras libraries.** TensorFlow 2.19 comes with Keras 3 (`tf.keras`). The Transformers BERT classes need the older Keras 2, a separate package called `tf_keras`. So LSTM and CNN use `tf.keras`, and everything about BERT uses `tf_keras`. `tf_keras` was missing from `requirements.txt` at first, so a clean install failed. It is there now.

**Remember this:** scikit-learn makes the features, Keras makes the models, and the swarm optimizers are written by hand in NumPy.

---

## 5. Architecture

This is an offline experiment pipeline. There is no web server, API or database. Parts connect by **saving and loading files**.

```
        data/raw/AG_news/train.csv, test.csv
                       |
                       v
        01_data_preprocessing.ipynb
        clean -> TF-IDF (5000) -> SVD (2000)
                       |
                       v
                data/processed/
          |                          |
   2000 SVD features          5000 TF-IDF features
   (+ text for BERT)                 |
          |                          +---------------------------+
          v                          v                           v
 02_baseline_models        03, 03a, 03b notebooks      feature_selection_swarm
 LSTM / CNN / BERT         tune LSTM settings          choose which words to keep
          |                          |                           |
          |        uses src/swarm_algorithms*.py  <--------------+
          |                          |
          +----> src/models.py <-----+   (builds every model)
          |                          |
          v                          v
     outputs/models/*.keras, outputs/results/*.csv      results/*.csv
          |
          +------------------+
          v                  v
 04_hybrid_experiments   src/predict_text.py
 compare and plot        type text, get a topic
```

### What each part does

| Part | Job | Connects to |
|---|---|---|
| Raw data | AG News CSVs: `Class Index`, `Title`, `Description` | Read by notebook 01 |
| Preprocessing | Cleans text, makes number features | Writes `data/processed/` |
| `src/models.py` | Functions that build LSTM, CNN and BERT | Called by notebooks and optimizers |
| `src/swarm_algorithms*.py` | The optimizers | Call `build_lstm_model` to score candidates |
| Notebooks 02, 03, 03a, 03b, 04 | Run experiments | Read features, write models and tables |
| `src/predict_text.py` | Command-line demo | Loads vectorizer and saved models |
| `download_data.py` | Restores big files | Fills `data/`, `outputs/`, `results/` |

### The key design: optimizer and objective

Every optimizer class has the same shape:

- `__init__` takes the search limits (`bounds`) and the data.
- `evaluate(position)` trains one model and returns its validation accuracy. This is the *objective function*, the number we want to make as big as possible.
- `optimize(max_iter)` moves the candidates and returns the best position and score.

`BeeSwarm` calls its scoring method `evaluate_fitness`. Grid and random search take no `max_iter`.

### The LSTM model

From `build_lstm_model` in `src/models.py`:

```python
tf.keras.layers.Input(shape=(input_dim,)),
tf.keras.layers.Reshape((1, input_dim)),
LSTM(lstm_units, return_sequences=False),
Dropout(dropout_rate),
Dense(32, activation='relu'),
Dropout(dropout_rate),
Dense(output_dim, activation='softmax')
```

Look at `Reshape((1, input_dim))`. The LSTM sees **one time step**. It never reads words in order. This is a favourite interview topic. See [LSTM](#lstm).

**Remember this:** Notebooks run the steps, `src/` holds the logic, and saved files connect everything.

---

## 6. Project flow

We follow the first row of the AG News test file. I ran it through `src/predict_text.py` with the released `gwo_lstm.keras` model, so the numbers in Part B are **Checked**.

- **Title:** "Fears for T N pension after talks"
- **Description:** "Unions representing workers at Turner   Newall say they are 'disappointed' after talks with stricken parent firm Federal Mogul."
- **True label:** 3, which means Business

### Part A: how the model is made (training)

**Step 1. Load data.** `01_data_preprocessing.ipynb` reads `train.csv` (120,000 rows) and `test.csv` (7,600 rows).

**Step 2. Clean the text.** `preprocess_text()` in notebook 01 makes it lowercase, splits it into words, and removes stopwords (common words like "the") and punctuation. Only the `Description` column is used. The title is ignored. Our example becomes:

```
unions representing workers turner newall say 'disappointed talks stricken parent firm federal mogul
```

**Step 3. Make TF-IDF features.** `TfidfVectorizer(max_features=5000)` keeps the 5,000 most frequent terms. It is *fitted* (it learns the words) on training data only, then applied to test data. This avoids data leakage.

**Step 4. Reduce with SVD.** The notebook tries 1,500 components and gets 65.35% explained variance. It then tries 2,000 and gets 73.86%. The target was 70%, so it stops. Only notebook 02 uses these 2,000 features.

**Step 5. Save.** The features, `tfidf_vectorizer.pkl` and `svd_model.pkl` go to `data/processed/`.

**Step 6. Train baselines.** `02_baseline_models.ipynb` calls `build_lstm_model`, `build_cnn_model` and `build_bert_model` from `src/models.py`.

**Step 7. Take a small sample for tuning.** `03_swarm_optimization.ipynb` picks 12,000 random rows. `train_test_split` makes 9,600 for training and 2,400 for validation. It uses the 5,000 TF-IDF features.

**Step 8. Run the swarm.** `GWO(...).optimize(max_iter=5)` runs 5 wolves for 5 rounds. That is 25 small trainings. For each wolf, `evaluate()`:

1. reads the position, for example `[34.69, 0.252, 41.65]`,
2. turns units and batch size into whole numbers with `int()`,
3. builds and trains an LSTM,
4. returns validation accuracy.

**Step 9. Retrain the winner.** The best settings train a new LSTM on the full training set. `validation_split=0.2` holds back the last 20%. Early stopping ends training when validation loss stops improving.

**Step 10. Test and save.** The model is scored on the 7,600 test rows and saved as `outputs/models/gwo_lstm.keras`.

### Part B: how one prediction is made (inference)

*Inference* means using a trained model. This part is `src/predict_text.py`.

**Step 1.** The script starts. It loads `tfidf_vectorizer.pkl`, `gwo_lstm.keras`, the saved BERT model and the BERT tokenizer.

**Step 2.** The user types the text. The `while True` loop reads it with `input()`.

**Step 3.** `predict_text(gwo_lstm_model, user_input)` calls `preprocess_text(text)`.

**Step 4.** `preprocess_text` first calls `clean_text(text)` from `src/text_cleaning.py`. This is the same cleaning as Step 2 in Part A. Then it calls `vectorizer.transform([text]).toarray()`. The result has shape `(1, 5000)`. Only 9 of the 5,000 numbers are not zero: disappointed, federal, firm, parent, representing, say, talks, unions, workers.

**Step 5.** `model.predict` returns four probabilities:

| World | Sports | **Business** | Sci/Tech |
|---|---|---|---|
| 0.0811 | 0.0023 | **0.8828** | 0.0339 |

**Step 6.** `np.argmax` picks the largest, index 2. `class_labels[2]` is "Business".

**Step 7.** The script prints:

```
GWO-LSTM Prediction: Business (Confidence: 0.8828)
```

This matches the true label. The saved output in notebook 04 shows 0.8087 for the same text, because that older demo cell does not clean the text, and it used a different trained copy of the model.

**Step 8.** The same text goes to BERT, if a usable BERT model is saved. The BERT file in the v2.0 release is broken, so with it the demo prints a message and uses only GWO-LSTM. See [Current status](#10-current-status).

### The bug that was fixed in this flow

The first version of the demo skipped `clean_text`. Words like "after", "at" and "with" got through, although training had removed them.

This is called *training-serving skew*: the model gets different input in use than in training. **Checked** on all 7,600 test descriptions with the released GWO model:

| Input | Accuracy |
|---|---|
| Raw text (demo before the fix) | **72.2%** |
| Cleaned text (demo after the fix, and training) | **89.4%** |

Why was it so bad? About 170 common English words are still in the 5,000-word vocabulary. The raw AG News text has broken line marks such as `in\the`. The cleaner sees `in\the` as one unknown word and keeps it. TF-IDF then splits it into `in` and `the`. These words became rare in the training data, so TF-IDF gives them high weight. With raw text they appear everywhere, and the model predicted Sci/Tech far too often (3,847 times out of 7,600, when the true count is 1,900).

**The fix:** `clean_text()` in `src/text_cleaning.py` repeats the cleaning from notebook 01, and the demo now calls it. **Checked:** its output is identical to the saved training-style text for all 7,600 test rows.

**What is left:** notebook 01 still has its own copy of the cleaning code, so the two must be kept the same. The old demo cells in notebook 04 still skip the cleaning.

**Remember this:** Clean, vectorize, tune on a small sample, retrain on all, test once. Skipping "clean" in the demo once cost about 17 points.

---

## 7. File-by-file guide

### Folder tree

```
HybridSwarm_TextClassification/
├── README.md
├── EXPLANATION.md                     (this guide)
├── requirements.txt
├── .gitignore
├── download_data.py
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_baseline_models.ipynb
│   ├── 03_swarm_optimization.ipynb
│   ├── 03a_other_optimization.ipynb
│   ├── 03b_other_optimization.ipynb
│   ├── 04_hybrid_experiments.ipynb
│   └── feature_selection_swarm.ipynb
├── src/
│   ├── __init__.py                    (empty)
│   ├── models.py
│   ├── predict_text.py
│   ├── swarm_algorithms.py
│   ├── swarm_algorithms_v2.py
│   ├── swarm_algorithms_v3.py
│   └── text_cleaning.py
├── outputs/
│   ├── feature_selection/             (5 .pkl files + 1 CSV)
│   ├── plots/                         (1 chart)
│   └── results/                       (3 CSVs + 8 charts)
└── results/
    ├── feature_selection_results.csv
    └── feature_selection/             (5 .npy masks + 1 CSV + 3 charts)
```

`data/` and `outputs/models/` are not in git. `download_data.py` creates them.

### Root files

**`README.md`**: project overview, setup steps, list of release files, version notes.

**`requirements.txt`**: ten pinned packages. Jupyter is missing.

**`.gitignore`**: keeps data, models, `.pkl` and `.npy` files out of git. Two exceptions allow the small feature-selection files.

**`download_data.py`**: downloads five zip files from the v2.0 release.

| Function | What it does |
|---|---|
| `sha256(path)` | Computes a file's fingerprint, reading 1 MB at a time |
| `download(name, expected_sha)` | Tries up to 3 times, checks the fingerprint, unzips, deletes the temp file |
| `already_present(name)` | Skips an archive if one marker file exists |
| `rebuild_reduced()` | Recreates the SVD matrices (needs about 7 GB of free RAM) |
| `main(argv)` | Reads the command-line options |

### `src/`

**`models.py`**: builds all models. Used by the notebooks, the optimizers and `predict_text.py`.

| Item | What it does |
|---|---|
| `build_lstm_model(...)` | Main model. Defaults: 64 units, dropout 0.5 |
| `build_cnn_model(...)` | Two convolution layers. Defaults: 32 filters, window size 5 |
| `BertClassifier` | BERT plus two dense layers |
| `build_bert_model(...)` | Creates and compiles `BertClassifier`. `max_length` is accepted but not used, because length is set when tokenizing |
| `load_bert_model(path)` | Loads a saved BERT model. Gives a clear error for old files with no BERT weights |

More than half of the file is old commented-out versions (v1, v2, v4). Only the block marked `# v3` runs.

**`swarm_algorithms.py`**: first version. Classes `PSO`, `GWO`, `HybridPSOGWO`. Supports LSTM, CNN and BERT in `evaluate()`. Trains each candidate for 2 epochs. Used by notebook 03.

**`swarm_algorithms_v2.py`**: second version. Used by notebook 03a.

- Adds `HybridPSOFA`, `GridSearch`, `RandomSearch`, `ACO`, `FireflyAlgorithm` and `BeeSwarm`.
- Adds history lists for charts, such as best score, velocity and diversity.
- Trains swarm candidates for up to 5 epochs.
- Clears memory after most evaluations.
- Supports only LSTM. **Checked:** another `model_type` crashes with `UnboundLocalError`.

**`swarm_algorithms_v3.py`**: imported by notebook 03b and `feature_selection_swarm`. It is the same as v2 except for `GridSearch.evaluate`. That method now also supports CNN and BERT, uses 5 epochs for LSTM and CNN, and raises a clear error for unknown types. Its seven swarm optimizers also accept `custom_eval`, your own scoring function. The feature-selection notebook uses it to score a set of words.

**`predict_text.py`**: interactive demo. Functions `preprocess_text` and `predict_text`. Everything loads as soon as the file runs or is imported. It uses relative paths, so run it from inside `src/`.

**`text_cleaning.py`**: one public function, `clean_text(text)`. It lowercases, splits into words, and removes stopwords and punctuation. It downloads the NLTK word lists the first time if they are missing. Used by `predict_text.py`. It must stay the same as `preprocess_text()` in notebook 01.

**`__init__.py`**: empty. Marks the folder as a package.

### `notebooks/`

| Notebook | Purpose | State of the saved run |
|---|---|---|
| `01_data_preprocessing` | Clean, TF-IDF, SVD, save | Complete |
| `02_baseline_models` | LSTM, CNN, BERT baselines on SVD features and text | Complete |
| `03_swarm_optimization` | PSO, GWO, hybrid with v1 code | Search worked. Final training stopped with `MemoryError` |
| `03a_other_optimization` | All nine search methods compared, with v2 code | Complete. The best comparison in the project |
| `03b_other_optimization` | Tries to tune features and settings together | Stopped by hand (`KeyboardInterrupt`) during PSO |
| `04_hybrid_experiments` | Combines results, draws charts, reloads models, demo | Complete, but with older numbers |
| `feature_selection_swarm` | Chooses 1,500 words with swarms | Saved run: PSO finished, then `IndexError`. The code is fixed, but the full run has not been repeated |

### Result files

| File | Contents |
|---|---|
| `outputs/results/baseline_results.csv` | Latest baseline scores |
| `outputs/results/swarm_optimization_results.csv` | Main tuning results: settings, validation and test scores |
| `outputs/results/combined_results.csv` | Merged table from an **older** run. It does not match the two files above |
| `outputs/results/*.png` | Accuracy, F1, convergence, velocity, distance, diversity and position charts |
| `outputs/plots/baseline_training_curves.png` | "Default" and "Tuned" training curves. They show overfitting. No code in the repo makes this chart |
| `outputs/feature_selection/*` | Selected feature numbers for PSO, GWO, ACO, Firefly, ABC (312 to 645 features). No code in the repo makes them |
| `results/feature_selection_results.csv` | Seven methods, all with 5,000 features, so nothing was removed |
| `results/feature_selection/*` | 0/1 masks and scores for five methods. No code in the repo makes them |

**Remember this:** `models.py` builds, `swarm_algorithms*.py` searches, notebooks run, `outputs/` and `results/` store.

---

## 8. Key concepts

### Text concepts

**Token and stopword.** A *token* is a piece of text, usually a word. A *stopword* is a very common word like "the". Removing stopwords cuts noise. *Used in:* notebook 01.

**TF-IDF.** Term Frequency times Inverse Document Frequency. It gives a high score to a word that appears often in this text but rarely in other texts. "Pension" says more than "said". It needs no training of a neural network. Its weakness is that it ignores word order. *Used in:* notebook 01, `predict_text.py`.

**Sparse and dense.** A *sparse* matrix stores only the non-zero values. **Checked:** a test row has about 17 non-zero values out of 5,000. The project calls `.toarray()`, which makes it *dense* and stores every zero. That makes the training matrix about 4.8 GB (120,000 × 5,000 × 8 bytes). This is the root of the memory problems.

**SVD (Truncated Singular Value Decomposition).** It squeezes many columns into fewer new columns and keeps most of the information. *Explained variance* says how much is kept. Here, 5,000 columns became 2,000 and kept 73.86%. *Used in:* notebook 01.

**Chi-squared test.** A statistics test that asks "does this word depend on the class?". `SelectKBest(chi2)` keeps the most useful words. *Used in:* `feature_selection_swarm.ipynb`, which goes from 5,000 to 4,874 words by removing numbers, then to 4,630 with chi-squared.

### Model concepts

#### LSTM

Long Short-Term Memory. A network built to read sequences. It has *gates* that decide what to remember and forget.

In this project the input shape is `(1, 5000)`. That is one step with 5,000 numbers. There is no sequence, so there is nothing to remember. The LSTM acts like **a dense layer with gates**. It works well because TF-IDF is already strong for topic classification.

#### CNN

Convolutional Neural Network. It slides a small window over the input to find local patterns. It needs neighbours to be related, like pixels in a photo. TF-IDF columns are in alphabetical order, so neighbours mean nothing.

- On 5,000 TF-IDF columns: about 30% (version 1, 12,000 training rows). Random guessing is 25%.
- On 2,000 SVD columns: 69.6% (all training rows).

**Likely reason** for the jump: SVD columns are ordered by importance, and the later run used more data and a wider window.

#### BERT

A large pre-trained language model that reads words in context. *Fine-tuning* means continuing to train it on your own data. The saved results show only 49.3%, which is far too low for BERT. The cause was a bug. The code is now fixed, but the full training has not been run again. See [Current status](#10-current-status).

**Softmax.** Turns four raw scores into four probabilities that add up to 1. *Used in:* last layer of every model.

**Categorical cross-entropy.** The *loss*, a number that measures how wrong the model is. It punishes confident wrong answers strongly.

**Adam.** The method that updates the weights to lower the loss.

**One-hot label.** Class 2 of 4 becomes `[0, 0, 1, 0]`. The files use labels 1 to 4, so the code subtracts 1, then calls `to_categorical`.

**Overfitting.** The model memorises training data and gets worse on new data. In the training-curves chart, training accuracy rises while validation accuracy falls.

**Dropout.** Turns off random neurons during training, so the network cannot depend on a few of them. It is one of the three tuned settings.

**Early stopping.** Stops training when validation results stop improving, and restores the best weights.

**Epoch and batch size.** An *epoch* is one full pass over the data. *Batch size* is how many rows are used per weight update.

### Evaluation concepts

**Train, validation, test.** Train teaches. Validation chooses. Test judges once at the end.

**Accuracy.** Correct answers divided by all answers. It is fair here because the classes are balanced: 30,000 training rows and 1,900 test rows per class.

**Weighted F1.** F1 combines *precision* (how many predicted Sports were really Sports) and *recall* (how many real Sports were found). "Weighted" averages over classes by size.

**Noise.** Two trainings with the same settings give slightly different scores. With 7,600 test rows and 89% accuracy, the 95% range is about ±0.7 points. Most gaps in this project are smaller than that.

### Optimizer concepts

**Exploration and exploitation.** *Exploration* tries new areas. *Exploitation* improves a known good area. Every search method must balance the two.

**Bounds.** The allowed range for each setting. Notebook 03 uses `[(32, 128), (0.2, 0.5), (16, 64)]`. Notebook 03a uses the wider `[(16, 256), (0.1, 0.5), (8, 128)]`. `np.clip` pushes candidates back inside.

**PSO (Particle Swarm Optimization).** Each particle has a position and a velocity. From `src/swarm_algorithms.py`:

```python
self.velocities = (w * self.velocities + 
                   c1 * r1 * (self.pbest_positions - self.positions) + 
                   c2 * r2 * (self.gbest_position - self.positions))
```

- `w` is *inertia*: keep going the same way.
- `c1` pulls towards the particle's own best.
- `c2` pulls towards the group's best.
- v1 uses 0.7, 2, 2. v2 and v3 use 0.9, 2.5, 1.5, which explores more.

**GWO (Grey Wolf Optimizer).** The three best wolves are alpha, beta and delta. Every wolf moves to the average of three points, one guided by each leader. The value `a` falls from 2 towards 0. Large `a` explores. Small `a` closes in.

**Hybrid PSO-GWO.** The first `max_iter // 2` rounds are PSO. The final PSO positions become the starting wolves for GWO. The better result of the two phases is returned. With 5 rounds, that is 2 of PSO and 3 of GWO.

**ACO (Ant Colony Optimization).** Each setting's range is cut into 100 levels. Each level has *pheromone*, a popularity score. Ants pick popular levels more often. Good scores add pheromone, and 10% evaporates each round.

**Firefly.** Brighter (better) fireflies attract dimmer ones. Attraction fades with distance: `beta0 * exp(-gamma * r)`, where `r` is squared distance.

**Hybrid PSO-FA.** Each round does a PSO move, then a Firefly move.

**Bee Swarm.** The best 20% of bees are kept as sites. Two new bees search near each site. The rest are random scouts.

**Grid search.** Tries every combination in a fixed list. Here 2 × 2 × 2 = 8.

**Random search.** Tries random points. Simple, and often hard to beat.

**Metaheuristic.** The family name for these methods. They search well in practice but do not promise the best answer. They need no gradient, which helps because "validation accuracy as a function of batch size" has no useful gradient.

### Engineering concepts

**SHA-256.** A fingerprint of a file. If one byte changes, the fingerprint changes. *Used in:* `download_data.py`.

**Pickle.** Python's way to save objects. Loading an untrusted pickle can run harmful code.

**Random seed.** Fixes random choices so a run can be repeated. The notebooks use 42. Results can still change because of cell order, hardware and version changes.

**Remember this:** TF-IDF has no word order, so the LSTM has no sequence to read, and the CNN has no real neighbours to scan.

---

## 9. Project journey

### Timeline from git history

| Date | Commit | What happened |
|---|---|---|
| 26 Mar 2025 | `be56b0b` | Version 1: preprocessing, baselines, PSO, GWO, hybrid |
| 26 Mar 2025 | `7a57093`, `e705e8a`, `65cc045` | First README, a placeholder download link, one empty notebook deleted |
| Apr 2025 | (no commit) | Released model files were saved on 10 and 12 April 2025. **Checked** from the dates inside the files |
| 19 Dec 2026 | `dea58e9` | Version 2: new optimizers, feature selection, results, cleaned repo, new README |
| 19 Dec 2026 | `0e723cc` | Merged GitHub's own initial commit into the project history |
| 19 Dec 2026 | `6630842` to `4d5af8e` | Release links, small feature files, `download_data.py`, README wording |

There are no commits between March 2025 and December 2026. The work in between is known only from file dates and notebook outputs.

### Major decisions

| Decision | Reason |
|---|---|
| Use 5,000 TF-IDF words | "Limit to 5000 features for efficiency" (comment in notebook 01) |
| Tune only the LSTM | **Likely reason:** it was the best baseline and fast to train |
| Tune on a small sample | **Likely reason:** each score needs a full training. Notebook 03 uses 10%, 03a uses 5% |
| Start hybrid with PSO, end with GWO | **Likely reason:** PSO spreads out first, then GWO narrows down |
| Add grid and random search | **Likely reason:** a swarm result means little without a simple rival |
| Add SVD in version 2 | **Likely reason:** less memory and faster baselines |
| Keep each version of the code (v1, v2, v3) | **Likely reason:** old notebooks still need the old classes |
| Move data to a GitHub release | Files are too large for git (README) |

### Challenges and what was done

| Challenge | Evidence | Result |
|---|---|---|
| CNN near random guessing (30%) | Version 1 notebook 02 | SVD features, all rows, new filter settings: 69.6% |
| BERT weak and slow | About 34 to 42 minutes per epoch in notebook 02 | More data and longer text were tried. Score fell from 62.8% to 49.3%. The real cause was a code bug, fixed later |
| Out of memory | `MemoryError: Unable to allocate 1.79 GiB` in notebook 03 | Smaller 5% sample and `gc.collect()` in 03a. The dense matrix remains |
| Memory growing during search | `clear_session()` added in v2 | Fixed for most optimizers |
| Search too slow | 03b stopped by hand (10 particles, 10 rounds, 19,200 rows) | 03a uses 3 rounds and 4,800 rows |
| Feature selection kept all 5,000 words | `results/feature_selection_results.csv` | New version targets 1,500 words |
| New feature selection crashed | `IndexError: index 3071 is out of bounds` | Fixed: separate variable names, and results are saved after every optimizer |
| `.gitignore` did nothing | It was saved as UTF-16, so git ignored it (commit `dea58e9`) | Rewritten, cached files removed |
| Demo gave wrong topics (72.2% on raw text) | Demo skipped the training cleanup | Shared `clean_text()` added: 89.4% |
| BERT weights never trained or saved | 4 trainable variables, 52 KB saved file | BERT rebuilt with `tf_keras`, new `load_bert_model()` |
| Hard to restore the project | Placeholder link in the first README | Release plus `download_data.py` with SHA-256 checks |

### How the results changed

| Model | Version 1 notebooks | Latest result files |
|---|---|---|
| LSTM baseline | 0.8899 (5,000 features) | 0.8850 (2,000 SVD features) |
| CNN | 0.2999 | 0.6962 |
| BERT | 0.6275 | 0.4926 |
| PSO-LSTM | 0.8928 | 0.8930 |
| GWO-LSTM | 0.8937 | 0.8936 |
| Hybrid PSO-GWO-LSTM | 0.8914 | 0.8934 |
| Grid search LSTM | not done | 0.8936 |
| Random search LSTM | not done | 0.8905 |

**Remember this:** Version 1 proved the idea, version 2 added more optimizers and fair rivals, and the last commits made it downloadable.

---

## 10. Current status

### What works

- Preprocessing, baselines and the big comparison in 03a all ran to the end.
- **Checked:** the released LSTM and CNN models load and give the expected scores. GWO 0.8937, PSO 0.8936, grid 0.8930, hybrid 0.8914, random 0.8909, baseline LSTM 0.8850, CNN 0.6962.
- **Checked:** four of the five release archives were downloaded, and their SHA-256 values match `download_data.py`. The full TF-IDF archive was not tested.

### The best comparison table (notebook 03a)

| Method | Trainings | Search time (s) | Best validation | Test accuracy |
|---|---|---|---|---|
| Firefly | 30 | 578 | 87.67% | **89.43%** |
| Random search | 20 | 331 | 87.42% | **89.43%** |
| PSO | 30 | 529 | 87.58% | 89.32% |
| ACO | 30 | 515 | 87.58% | 89.26% |
| Hybrid PSO-FA | 30 | 588 | 87.67% | 89.11% |
| Grid search | 8 | 92 | 87.33% | 89.07% |
| GWO | 12 | 288 | 87.33% | 89.05% |
| Hybrid PSO-GWO | 30 | 485 | 87.42% | 89.03% (not valid, see below) |
| Bee Swarm | 30 | 569 | **87.75%** | 89.00% |

"Trainings" is population × rounds. What this table teaches:

- The full spread is 0.43 points. That is inside the ±0.7 noise range.
- Bee Swarm had the best validation score and the **worst** test score. So these small validation gaps do not predict the winner.
- Random search tied for first place with fewer trainings.
- **The hybrid PSO-GWO test score is wrong.** Both hybrids save to the same variable, `best_params_lstm_hybrid`. PSO-FA overwrote the PSO-GWO result before final training. Both rows were trained with PSO-FA settings.

Another clue about noise: in `results/feature_selection_results.csv`, all seven methods kept all 5,000 words. They trained almost the same model, yet test scores run from 88.95% to 89.18%. That 0.24-point spread is mostly randomness.

### Bugs and limitations

**High impact**

1. **Notebook 04's demo cells still skip text cleaning.** `src/predict_text.py` had the same bug and is now fixed (72.2% to 89.4%, **Checked**).
2. **The BERT result (49.3%) is from broken code.** `TFBertModel` is a `tf_keras` model. It was placed inside a Keras 3 model, which does not see its weights. So only the 2 small top layers were trained, with a tiny learning rate (2e-5) meant for full fine-tuning. **The code is fixed:** `BertClassifier` is now a `tf_keras` model. **Checked** with the real BERT: 203 trainable variables instead of 4, and 85.5% on a 400-row test sample after one epoch on only 1,200 rows. Do not quote 85.5% as a project result. It is a quick check. The full run in notebook 02 still has to be repeated.
3. **The released BERT file is still broken.** It is 52 KB and has no BERT weights (**Checked**). Notebook 04 shows the effect: 58.4% before saving, 25.4% after loading on a 1,000-row sample. That is random guessing. New saves work: **Checked**, a saved and reloaded model gives the same predictions. Until notebook 02 is run again, notebook 04 stops with a clear error when it loads this file.
4. **Fixed: BERT could not be saved.** `get_config` used `self.dense`, which did not exist.
5. **Fixed: a clean install failed** because `tf_keras` was not in `requirements.txt`.

**Medium impact**

6. **Notebook 03b does not match its code.** It passes `n_features` to the v3 classes, which do not accept it (**Checked**: `TypeError`). The version that ran is not in the repo. The feature-selection notebook had the same problem with `custom_eval`. That one is **fixed**.
7. **Fixed: feature-selection crash.** The loop reused the name `selected_indices_original`. After PSO it had 1,500 items, so GWO's index 3071 was out of range. **Checked:** with small settings (3 candidates, 2 rounds, 6,000 rows), all seven optimizers now finish. The full run has not been repeated, so there are no new results to quote. It is long: about 2,600 small trainings.
8. **The ACO feature result is misleading.** It looks best (89.39%) because its mask keeps all 5,000 features. The others kept about half and scored 84.7% to 85.8%.
9. **Results do not match each other.** `combined_results.csv` is from an older run. The released PSO model has 16 units, but the results file says about 92.
10. **Baseline and tuned models use different inputs.** The baseline uses 2,000 SVD features. Tuned models use 5,000. Notebook 04 feeds 5,000 features to every LSTM and CNN, so it fails with today's baseline files (**Checked** with the baseline LSTM).
11. **The rules are not equal for all optimizers.** Budgets differ (8 to 30 trainings). In v2 and v3, PSO asks for early stopping on `val_loss` but passes no validation data, so it never stops early. Grid search in v2 trains 2 epochs, while others train up to 5. Notebook 03a says the objective is the same for all.

**Lower impact**

12. **Firefly attraction is almost zero.** Settings are not scaled. A difference of 10 units gives a squared distance of 100, and `exp(-100)` is about 0. Mostly small random moves remain. The Firefly step in PSO-FA has the same issue.
13. **Bee Swarm local search is tiny.** It moves ±0.1 in every setting. That is nothing for units but large for dropout.
14. **ACO `beta` is set but never used.**
15. **Fixed Windows paths.** Notebooks and `predict_text.py` contain one computer's folder path.
16. **Titles are ignored.** Only descriptions are used.
17. **No automated tests and no CI** (automatic checks on each push).

### Next steps, in order

1. Make notebooks 01 and 04 import `clean_text()` too, so there is only one copy.
2. Replace the fixed Windows paths.
3. Run notebook 02 again to retrain BERT with the fixed code. Then upload the new model and update the result tables. Also try full sentences, with stopwords kept.
4. Keep TF-IDF sparse, or use `float32`.
5. Fix the variable reuse in 03a, then rerun it. Run the fixed feature-selection notebook in full.
6. Compare fairly: same features, same budget, several seeds, mean and standard deviation.
7. Scale all settings to 0-1 inside the optimizers.
8. Add a logistic regression baseline and a real sequence LSTM with word embeddings.
9. Merge v1, v2 and v3 into one module with a shared base class. Add tests.

**Remember this:** The tuned LSTMs are real and repeatable. The demo cleaning and the BERT code are fixed. So is feature selection. BERT and feature selection both still need a full rerun.

---

## 11. Interview questions

### Basics

**1. What does the project do?**
It sorts news descriptions into four topics. It also compares swarm algorithms with grid and random search for choosing the LSTM's settings.

**2. What is the dataset?**
AG News. 120,000 training and 7,600 test rows, four balanced classes. I used the description column only.

**3. What is your best result?**
About 89.4% test accuracy. In the main results file, GWO and grid search tie at 0.8936. In the wider comparison, Firefly and random search tie at 89.43%.

**4. What does "hybrid" mean here?**
Two optimizers in one run. PSO does the first half of the rounds. Its final positions become the starting wolves for GWO.

**5. Which settings did you tune?**
LSTM units, dropout rate and batch size.

### Design decisions

**6. Why TF-IDF and not word embeddings?**
Topic classification depends mostly on key words, and TF-IDF captures those cheaply. The cost is that word order and meaning are lost.

**7. Why an LSTM on TF-IDF? There is no sequence.**
You are right, and it is a real weakness. The input is one time step, so the LSTM acts as a gated dense layer. The good score comes from TF-IDF, not from memory. I would replace it with a simple dense network, or give the LSTM real word sequences.

**8. *Follow-up:* Then would logistic regression do as well?**
It may come close. I did not run it, so I will not claim a number. It is the first baseline I would add.

**9. Why did the CNN do badly?**
A CNN looks for patterns between neighbours. TF-IDF columns are alphabetical, so neighbours are unrelated. It scored about 30% on raw TF-IDF. On SVD features with all the data it reached 69.6%.

**10. Why use swarm algorithms for tuning?**
Validation accuracy has no usable gradient with respect to these settings. Swarms need only a score, and they can run candidates in parallel. It was also an optimization course, so building them was part of the learning.

**11. *Follow-up:* Would you use them at work?**
Not first. For three settings I would use random search or Bayesian optimization, for example with Optuna. My own results show random search doing as well with fewer trainings.

**12. How do continuous positions become whole numbers?**
`int()` cuts off the decimals just before training. So 70.9 becomes 70. This means many positions give the same model, and the swarm wastes some effort.

**13. How did you choose 2,000 SVD components?**
I set a target of 70% explained variance. 1,500 gave 65.35% and 2,000 gave 73.86%, so the loop stopped.

### Results and trade-offs

**14. Did swarm tuning really help?**
Not clearly. The tuned model is 0.9 points above the current baseline, but that baseline uses fewer features. On the same 5,000 features the gap is only about 0.2 to 0.4 points. The noise range is about ±0.7.

**15. *Follow-up:* How would you prove a real gain?**
Same features and same budget for every method. Repeat with at least five seeds. Report mean and standard deviation, and use a paired test such as McNemar's test on the predictions.

**16. Was the hybrid better than PSO or GWO alone?**
No. In the main results it had 0.8750 validation accuracy, below PSO (0.8796) and GWO (0.8800). Its test score, 0.8934, was between them. Five rounds are also too few for the switch to matter.

**17. *Follow-up:* Your hybrid's "best score" line goes down in the chart. How can a best score fall?**
The GWO phase starts its own alpha score from minus infinity. It gets PSO's positions but not PSO's best score. The chart joins both histories, so it can dip. The returned answer is still correct, because the code compares both phases at the end. The fix is to start alpha from PSO's best.

**18. ACO had the best feature-selection score. Why?**
Because it selected nothing. Its mask keeps all 5,000 features. The fair reading is that random-like halves of the features cost about 3.6 to 4.7 points.

**19. Why tune on 5% or 10% of the data?**
Each score is a full training, so small samples save time. The risk is that the best settings for 4,800 rows may not be best for 96,000 rows. A better way is successive halving: test many on little data, then promote the best to more data.

**20. Is there data leakage?**
TF-IDF and SVD are fitted on training data only, which is correct. There are two softer issues. The same validation set is used for early stopping and for the score. And if I pick a "best model" by test accuracy, that choice uses the test set. I should pick by validation.

### Failure cases

**21. BERT got 49%. BERT normally does very well on this kind of task. What went wrong?**
The BERT layers were never trained. The Hugging Face TensorFlow model is a `tf_keras` object, and I put it inside a Keras 3 model. Keras 3 did not track its weights. Only the small top layers trained, at a learning rate of 2e-5, which is too small for new layers. I fixed it by building the whole classifier with `tf_keras`. In a quick check, one epoch on 1,200 rows reached about 85% on 400 test rows. The full training still has to be repeated.

**22. *Follow-up:* How would you have caught that early?**
Print the number of trainable variables. It should be 203, and it was 4. Check that the saved file is hundreds of MB, not 52 KB. Reload the model and compare its score. Notebook 04 did reload, and 58% became 25%. I should have treated that as an alarm.

**23. What happens if a user types plain text into the demo?**
The demo cleans it the same way as training, then predicts. The first version did not, and accuracy fell from 89.4% to about 72%. That is training-serving skew. I fixed it with a `clean_text()` function and checked that it matches the training text on all 7,600 test rows. An even safer design is a scikit-learn `Pipeline` that stores cleaning and TF-IDF together.

**24. What if the text has no known words, or is not news?**
The vector is all zeros and the model still picks a class. In my check it chose Sci/Tech with 0.41 confidence. I would add a "not sure" answer for zero vectors and low confidence.

**25. Why did you run out of memory, and how do you fix it?**
Calling `.toarray()` stores 600 million numbers as 64-bit floats, about 4.8 GB. Training needs extra copies. Fixes: keep it sparse and convert batch by batch, use 32-bit floats, or use the SVD features.

**26. Why did feature selection crash on the second optimizer?**
A variable name was reused inside the loop. The lookup list of 4,630 items was replaced by PSO's 1,500 selected items. The next index, 3071, was out of range. I fixed it with a separate name. A quick test with two optimizers would have caught it. I also save results after each optimizer now, because the crash lost the finished work.

### Scaling

**27. How would you speed up the search?**
Candidates in one round do not depend on each other, so run them in parallel. Then stop weak candidates early, and cache scores for repeated settings.

**28. How would you serve this to many users?**
Put the cleaner, vectorizer and model behind an API such as FastAPI. Load them once at start. Batch requests. Run several copies behind a load balancer. The GWO model has about 1.4 million parameters, so a CPU should be enough. I would measure that before promising it.

**29. What if there were 100 million articles?**
Dense pickles would not work. I would use sparse or streamed data, a `HashingVectorizer` that needs no stored vocabulary, distributed preprocessing, and training from a data stream.

**30. How would you know when the model gets old?**
News words change. I would track the share of unknown words, the mix of predicted classes, and accuracy on a small labelled sample each week. Then retrain when they move.

### Security

**31. What are the security risks?**
Pickle is the main one, because loading a bad pickle can run code. `download_data.py` checks each zip against a SHA-256 value stored in the repo, so a changed download is rejected. If someone could change the repo itself, that check would not help.

**32. *Follow-up:* How would you make it safer?**
Store arrays as `.npz` with `allow_pickle=False`, use a safer model format such as `skops` or ONNX for the vectorizer, and sign releases. For an API, I would add input length limits, rate limits and login.

### Testing

**33. How is the project tested?**
There are no automated tests. The checks are metrics, a reload check in notebook 04, and a few `assert` lines in the feature-selection notebook. That is a clear gap.

**34. What tests would you write first?**
- Cleaning gives the same output in training and in the demo.
- Each optimizer finds the top of a simple function, such as `-(x - 40)²`. This runs in milliseconds with no neural network.
- Positions always stay inside the bounds.
- A saved model gives the same predictions after loading.
- BERT has the expected number of trainable variables.

**35. *Follow-up:* Your optimizers train a model inside `evaluate`. Is that easy to test?**
Not by default, because the search logic and the model are tied together. The fix is to pass the scoring function in as an argument. The feature-selection notebook does this with `custom_eval`, and `swarm_algorithms_v3.py` now supports it. With it I tested all seven swarm optimizers on a simple maths function in seconds.

### Improvement and hard follow-ups

**36. What would you improve first?**
Retrain BERT, because the saved result comes from code whose main layers never trained. I have fixed the code. Second, a fair comparison with several seeds. Third, automated tests. I also fixed the demo cleaning bug, which brought back about 17 points.

**37. Is your Firefly implementation correct?**
The formula is right, but the scale is wrong. Units range up to 256 and dropout up to 0.5. The squared distance is large, so `exp(-gamma * r)` is almost zero. Fireflies barely attract each other. Scaling every setting to 0-1 fixes it. This also means Firefly's good score was close to a random search result.

**38. Any problem in your PSO?**
Three. It draws only two random numbers per round and shares them across all particles and settings, while standard PSO draws new ones for each. The settings `c1=2.5, c2=1.5, w=0.9` are aggressive, so particles often hit the bounds. And its early stopping never fires, because no validation data is passed.

**39. Can someone reproduce your results?**
Partly. Versions are pinned, seeds are set, and the released LSTM models load and score about 89%. But paths are fixed to one computer, some result files have no code in the repo, and the result tables come from different runs. I would fix that with one script per experiment that saves its settings with its results.

**40. What did you learn?**
Simple baselines and fair comparison matter more than a clever optimizer. A result that looks strange, like 49% for BERT or a perfect-looking ACO, is usually a bug. And always test the same path that the user will use.

**Remember this:** Name the weakness before the interviewer does, then give the cause and the fix.

---

## 12. Quick revision sheet

**One line:** News topic classifier. TF-IDF plus LSTM, settings tuned by swarm algorithms, compared with grid and random search.

**Data:** AG News. 120,000 train, 7,600 test, 4 balanced classes. Description only.

**Pipeline:** clean → TF-IDF 5,000 → (SVD 2,000 for baselines) → search on a small sample → retrain on all → test once.

**Model:** `Reshape(1, 5000)` → LSTM → Dropout → Dense 32 → Dropout → Softmax 4.

**Tuned:** units, dropout, batch size. **Score:** validation accuracy.

| Model | Test accuracy |
|---|---|
| CNN | 69.6% |
| BERT (old broken code, needs retraining) | 49.3% |
| LSTM baseline, 2,000 SVD | 88.5% |
| LSTM baseline, 5,000 TF-IDF | 89.0% to 89.2% |
| PSO / hybrid PSO-GWO / GWO | 89.3% / 89.3% / 89.4% |
| Grid / random search | 89.4% / 89.1% |

**Optimizers in one line each**

| Name | Idea |
|---|---|
| PSO | Follow your own best and the group's best |
| GWO | Follow the top three wolves |
| Hybrid PSO-GWO | PSO first half, GWO second half |
| ACO | Popular choices get more pheromone |
| Firefly | Move towards brighter ones nearby |
| Hybrid PSO-FA | PSO move, then Firefly move, every round |
| Bee Swarm | Search near the best 20%, scout the rest |
| Grid | Try all 8 combinations |
| Random | Try 20 random points |

**Five honest weak points**

1. The demo once skipped cleaning (72.2%). Fixed now (89.4%), but there was no test to catch it.
2. The BERT result is from broken code. The code is fixed, but it needs a full retraining.
3. Tuning gains are inside the noise (±0.7 points).
4. ACO "won" feature selection by keeping every feature.
5. No automated tests.

**Fixes:** cleaning function (done), BERT code (done, retraining needed), feature-selection crash (done, rerun needed), fair test with several seeds, sparse or `float32` data, unit tests on a simple function.

**Files to know:** `src/models.py` builds. `src/swarm_algorithms_v2.py` searches. `notebooks/03a_other_optimization.ipynb` compares. `src/text_cleaning.py` cleans. `src/predict_text.py` predicts. `download_data.py` restores data.

**Best closing line:** "My most useful result is that random search matched the swarms. It taught me to prove a gain before I claim it."

**Remember this:** About 89.4%, one time step, small gains, honest evaluation.
