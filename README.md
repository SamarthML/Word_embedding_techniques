# 🧠 Word Embeddings with Keras — Word2Vec Style

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange?style=flat&logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Embedding%20Layer-red?style=flat&logo=keras)
![NLP](https://img.shields.io/badge/NLP-Word%20Embeddings-green?style=flat)

---

## 📌 Overview

This project demonstrates how to build **word embeddings** using the **Keras Embedding layer** — a foundational concept in Natural Language Processing (NLP) similar to the ideas behind Word2Vec.

Rather than using raw one-hot encoded vectors (which are sparse and high-dimensional), embeddings map each word to a dense, low-dimensional vector that can capture semantic meaning when trained.

---

## 🧩 Concepts Covered

| Concept | Description |
|---|---|
| **One-Hot Encoding** | Converts words into integer indices using `one_hot()` from Keras |
| **Sequence Padding** | Ensures uniform input length using `pad_sequences()` |
| **Embedding Layer** | Maps integer word indices to dense vectors of fixed size (`dim=10`) |
| **Sequential Model** | Lightweight Keras model used purely for embedding lookup |
| **Prediction / Inference** | Extracting embedding vectors for both training and new sentences |

---

## 🗂️ Project Structure

```
word-embeddings-keras/
│
├── word_embeddings.ipynb   # Main Jupyter notebook
└── README.md               # Project documentation
```

---

## ⚙️ How It Works

### 1. Define Sentences & Vocabulary
```python
sent = [
    'the glass of milk',
    'the glass of juice',
    'I am a good developer',
    ...
]
voc_size = 10000
```

### 2. One-Hot Encode & Pad
```python
onehot_repr = [one_hot(words, voc_size) for words in sent]
embedded_docs = pad_sequences(onehot_repr, padding='pre', maxlen=8)
```

### 3. Build the Embedding Model
```python
model = Sequential()
model.add(Input(shape=(sent_length,)))
model.add(Embedding(voc_size, dim))   # dim = 10
model.compile('adam', 'mse')
```

### 4. Generate Embeddings
```python
embeddings = model.predict(embedded_docs)
# Output shape: (num_sentences, sent_length, embedding_dim)
# e.g. (7, 8, 10)
```

---

## 📊 Model Summary

```
Layer (type)          Output Shape         Param #
================================================
embedding (Embedding) (None, 8, 10)        100,000
================================================
Total params: 100,000
Trainable params: 100,000
```

> **Vocabulary size:** 10,000 | **Embedding dimensions:** 10 | **Sequence length:** 8

---

## 🧪 Assignment — New Sentences

The model was also applied to a new set of sentences:

```python
sent = [
    "The world is a better place",
    "Marvel series is my favourite movie",
    "I like DC movies",
    "the cat is eating the food",
    "Tom and Jerry is my favourite movie",
    "Python is my favourite programming language"
]
```

Each sentence was one-hot encoded, padded, and passed through the trained embedding layer to produce 10-dimensional vectors per token.

---

## 🔍 Key Observations

- **Padding tokens (index 0)** all share the same embedding vector since they map to the same index.
- Words that **hash to the same index** (due to `one_hot` hashing collisions) will have identical vectors — a known limitation of hash-based encoding.
- The embeddings here are **randomly initialized** and not trained on a task; in practice, they improve significantly with downstream training (e.g., sentiment analysis, classification).

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install tensorflow numpy
```

### Run the Notebook
```bash
jupyter notebook word_embeddings.ipynb
```

---

## 📚 Further Reading

- [Keras Embedding Layer Docs](https://keras.io/api/layers/core_layers/embedding/)
- [Word2Vec — Original Paper (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781)
- [Understanding Word Embeddings](https://www.tensorflow.org/text/guide/word_embeddings)

---

## 👤 Author

**Samarth**
- GitHub: [@samarthml](https://github.com/samarthml)

---

> *Part of an ongoing ML portfolio covering supervised learning, NLP, and deep learning projects.*
