# Next Word Prediction using LSTM

A small language-modeling project that learns to predict the next token from a text corpus. It includes a built-in tiny demo corpus so the pipeline can be tested immediately; useful language modeling requires a larger, appropriately licensed corpus.

## Run
```bash
pip install -r requirements.txt
python -m src.train --epochs 100
python -m src.predict --seed "machine learning"
```
For your own corpus, create `data/corpus.txt` (plain text, UTF-8) and pass `--corpus data/corpus.txt`. Model quality depends strongly on corpus size and domain.
