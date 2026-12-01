# How Much Text and How Much Data? Deep Learning Models for IMDB Sentiment Classification

ARTI 402 – Deep Learning course project.

We classify English movie reviews as **positive** or **negative** and compare deep models trained from scratch with a fine-tuned pretrained transformer:

1. How do a TextCNN and a BiLSTM trained from scratch compare with a fine-tuned BERT?
2. **How much text** does each model need? (first 20 / 50 / 100 words vs. the full review)
3. **How much training data** does each model need? (1,000 / 5,000 / 20,000 training reviews)

| Model | How it is trained |
|---|---|
| Frozen BERT + Logistic Regression | BERT frozen, only LogReg trained (reference baseline) |
| TextCNN | from scratch (PyTorch) |
| BiLSTM | from scratch (PyTorch) |
| BERT, head only | stage 1: only the classifier layer trained |
| BERT, fine-tuned | stage 2: all weights trained (`bert-base-uncased`) |

## Data (Kaggle)

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), file `IMDB Dataset.csv`
(50,000 reviews, 25,000 positive and 25,000 negative). A gzip-compressed copy, `IMDB Dataset.csv.gz` (26 MB instead of 66 MB), also works and uploads more reliably.

After cleaning (HTML removed, 5 very short reviews and 422 duplicates removed) the notebook draws a seeded, class-balanced split:
20,000 train, 5,000 dev and 10,000 test reviews.

## Run on Google Colab

1. Open `imdb_sentiment.ipynb` in Colab (or VS Code with the Colab extension).
2. **Runtime > Change runtime type > T4 GPU** (not TPU). The notebook stops with a message if there is no NVIDIA GPU.
3. Upload `IMDB Dataset.csv.gz` (or `IMDB Dataset.csv`) with the Files panel and **wait until the upload circle disappears**.
   If the data cell says the file could not be read, the upload was cut off: delete it and upload again.
4. *Run all*. Expected time on a T4: about 1.5–2 hours (estimate).
5. **Save the notebook when it finishes (Ctrl/Cmd+S).** The last cell prints every result table, so the saved notebook holds all results. It also writes `results.zip`.

## What the notebook produces (`results/`)

* `results.csv` – dev and test accuracy and macro-F1 per model (mean ± std over seeds)
* `length_results.csv` – test macro-F1 with the first 20 / 50 / 100 words and the full text
* `data_size_results.csv` – test macro-F1 with 1,000 / 5,000 / 20,000 training reviews
* `tuning.csv`, `all_runs.csv`, `history_*.csv`, `cleaning_log.csv`, `split_sizes.csv`, `test_predictions.csv`
* Figures: `model_comparison.png`, `text_length.png`, `data_size.png`, `confusion_matrices.png`, `training_curves.png`

## Method summary

* **Scratch models:** vocabulary from the training set only; AdamW, label smoothing 0.1, gradient clipping, `ReduceLROnPlateau`, early stopping on dev macro-F1; dropout chosen on dev; 3 seeds.
* **BERT:** mean-pooled `bert-base-uncased` + dropout + linear layer; stage 1 head only (lr 1e-3), stage 2 everything (lr 2e-5, warm-up, linear decay); mixed precision; best epoch chosen on dev; 1 seed by default (`BERT_SEEDS`).
* **Baseline:** frozen BERT mean-pooled embeddings + standardized logistic regression, `C` chosen on dev.
* **Data-size runs:** seed 42, balanced subsets of the training set, same dev and test sets, settings chosen in the main run.

## Run locally (optional)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
Put the data file in `data/`. Works on NVIDIA GPU, Apple Silicon (MPS, much slower) or CPU (very slow).

## Submission

`submission/` holds everything handed in for the course, all as PDF (plus the runnable notebook): the filled-in guidelines, the paper, the notebook, the output screenshots and the slides. See `submission/README.md`.

## Paper

`paper/paper.tex` is the IEEE conference paper (LaTeX, `IEEEtran.cls` and all figures in `paper/figures/` included), written from the results of the run saved in `imdb_sentiment.ipynb`.
Fill in the red `\tbd{...}` items (author names, IDs, GitHub link), then compile in Overleaf (upload the `paper/` folder) or with `pdflatex paper.tex` run twice.

## Previous project

The earlier Arabic news (SANAD) project, including its completed run and paper, is kept unchanged in `archive_sanad_project/`.

## References

* A. L. Maas, R. E. Daly, P. T. Pham, D. Huang, A. Y. Ng and C. Potts, "Learning Word Vectors for Sentiment Analysis," ACL 2011 (IMDB reviews).
* J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," NAACL 2019.
* Y. Kim, "Convolutional Neural Networks for Sentence Classification," EMNLP 2014.
