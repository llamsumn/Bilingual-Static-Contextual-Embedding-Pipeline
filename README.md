# EMBpipe

EMBpipe is a comprehensive pipeline for NLP tasks involving word embeddings. It allows users to easily process text datasets, generate embeddings via Word2Vec (Static) and BERT (Contextual), and compare how word meanings differ across static and contextual models.

## 🚀 Features

- **Multi-language Support**: Pre-configured for English ('en') and Spanish ('es') text processing.
- **Static Embeddings**: Automated training of Word2Vec models using Gensim.
- **Contextual Embeddings**: Leverages pre-trained BERT models (`bert-base-uncased`) via Hugging Face Transformers.
- **Preprocessing**: Integrated tokenization and stopword removal using SpaCy and NLTK.
- **Visualization**: Built-in tools for 2D PCA decomposition and similarity comparison tables.

## 📦 Installation

To use EMBpipe, ensure you have the following dependencies installed:

```bash
pip install pandas spacy nltk matplotlib tqdm gensim transformers scikit-learn
