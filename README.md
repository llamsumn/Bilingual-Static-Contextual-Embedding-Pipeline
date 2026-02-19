# EMBpipe — Word Embedding Pipeline

A lightweight NLP pipeline for generating, visualising, and comparing **static** (Word2Vec) and **contextual** (BERT) word embeddings.

---

## Overview

EMBpipe provides three core classes:

- **`static_pipe`** — Tokenises a dataset and trains a Word2Vec model to produce static word embeddings.
- **`contextual_pipe`** — Generates contextual embeddings using a pre-trained BERT model.
- **`EMBvisualiser`** — Compares and visualises static vs. contextual embeddings side by side.

---

## Requirements

Install dependencies via pip:

```bash
pip install spacy nltk pandas matplotlib tqdm gensim transformers scikit-learn
```

Download the required spaCy model:

```bash
python -m spacy download xx_ent_wiki_sm
```

NLTK stopwords are downloaded automatically on first run.

---

## Usage

### Static Embedding Pipeline

```python
import pandas as pd
from EMBpipe import static_pipe

df = pd.read_csv("your_dataset.csv")
pipe = static_pipe(dataset=df, size=2500, lan='en')

# Access tokenised sentences
print(pipe.token)

# Access embeddings
print(pipe.embeddings)
```

The `lan` parameter accepts `'en'` (English) or `'es'` (Spanish).

### Contextual Embedding Pipeline

```python
from EMBpipe import contextual_pipe

tokenised_sentences = [["the", "cat", "sat"], ["on", "the", "mat"]]
ctx = contextual_pipe(corpus=tokenised_sentences)

# Word-level embeddings
print(ctx.words_embeddings)

# Sentence-level embeddings
print(ctx.sent_embeddings)
```

### Visualiser

```python
from EMBpipe import EMBvisualiser

words = ["king", "queen", "man", "woman"]
vis = EMBvisualiser(words=words, tokenised=pipe.token, static_model=pipe.model)

# Plot Word2Vec embeddings in 2D (PCA)
vis.plot_embeddings()

# Get closest words to a given word
print(vis.get_closest_words("king", topn=3))

# Compare static vs contextual cosine similarities
print(vis.compare_similarity())
```

---

## Class Reference

### `static_pipe(dataset, size, lan)`
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset` | `pd.DataFrame` | `[]` | Input dataset |
| `size` | `int` | `2500` | Number of rows to use |
| `lan` | `str` | `'en'` | Language (`'en'` or `'es'`) |

### `contextual_pipe(corpus)`
| Parameter | Type | Description |
|-----------|------|-------------|
| `corpus` | `list` | List of tokenised sentences |

### `EMBvisualiser(words, tokenised, static_model)`
| Parameter | Type | Description |
|-----------|------|-------------|
| `words` | `list` | List of words to analyse |
| `tokenised` | `list` | Tokenised corpus from `static_pipe` |
| `static_model` | `Word2Vec` | Trained Word2Vec model |

---

## Models Used

- **Word2Vec** via [Gensim](https://radimrehurek.com/gensim/) — `vector_size=100`, `window=1`, CBOW (`sg=0`)
- **BERT** via [HuggingFace Transformers](https://huggingface.co/) — `bert-base-uncased`
- **spaCy** — `xx_ent_wiki_sm` (multilingual)

---

## Notes

- The `compare_similarity()` method assumes all provided words appear as a single sequence fed into BERT together, so contextual embeddings reflect inter-word context.
- For large datasets, BERT inference can be slow — GPU acceleration is recommended.
