import torch
import numpy as np
import pandas as pd
import re
import string

#1. Loading the embedding from GloVe file
def load_glove_embedding(file):
    word2vec = {}
    embed_dim = None
    with open(file, encoding="utf8") as f:
        for line in f:
            values = line.strip().split()
            word = values[0]
            vector = np.array([float(v) for v in values[1:]], dtype=np.float32)
            word2vec[word] = vector
            if embed_dim is None:
                embed_dim = len(vector)
    print(f"Loaded {len(word2vec):,} words, dim = {embed_dim}")
    return word2vec, embed_dim

#2. Cleainig the text as per mentioned
def clean_text(text):
     #a. Remove user mentions like @username
    text = re.sub(r'@\w+', '', text)

    #b. Remove bracketed content like [link], [ad], [video]
    text = re.sub(r'\[.*?\]', '', text)

    #c Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    #d. Lowercase
    text = text.lower()

    #e. Remove extra whitespace left behind after cleaning
    text = re.sub(r'\s+', ' ', text).strip()
    return text

#3. Encode and decode label
LABEL2IDX = {'negative': 0, 'neutral': 1, 'positive': 2}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}

def encode_label(label):
    """String label -> integer index."""
    return LABEL2IDX[label.strip().lower()]
def decode_label(idx):
    """Integer index -> string label."""
    return IDX2LABEL[idx]

#4. vectorize
def vectorize(words, word2vec, embed_dim):
    vector = []
    for word in words:
        if word in word2vec:
            vector.append(word2vec[word])
        else: 
            vector.append(np.zeros(embed_dim, dtype=np.float32))
    return np.array(vector, dtype=np.float32) # (seq_len, embed_dim)

#5. Preprocessing the data
def preprocess(path, word2vec, embed_dim,is_train=True):
    df = pd.read_csv(path)
    #a. text cleaning
    df["text"] = df["text"].apply(lambda x: clean_text(str(x)).split())

    #b. Building vocabulary from df tokens
    vocab = set(df["text"].explode().unique())

    # c.Token to embedding
    X = df["text"].apply(lambda x: vectorize(x, word2vec, embed_dim)).to_list()

    y = None
    if is_train:
        y = df["sentiment"].apply(lambda x: encode_label(x)).tolist()
    
    tweet_id = df["tweet_id"].to_list()

    return tweet_id, X, y, vocab

#6. Batching with padding
def pad_batch(X):
    """Zero-padding at the END"""
    lengths = [e.shape[0] for e in X]
    max_len = max(lengths)
    embed_dim = X[0].shape[1]
    batch_size = len(X)

    X_padded = np.zeros((batch_size, max_len, embed_dim), dtype=np.float32)
    for i, emb in enumerate(X):
        X_padded[i, :lengths[i], :] = emb

    return X_padded, lengths

#7. Get batches
def get_batches(X, y, batch_size, shuffle=True):
    """Generator that yields (padded_batch, lengths, labels) tuples."""
    indices = list(range(len(X)))
    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start: start + batch_size]
        batch_X = [X[i] for i in batch_idx]
        batch_y = np.array([y[i] for i in batch_idx], dtype=np.int64) if y is not None else None

        padded_X, lengths = pad_batch(batch_X)

        # Convert to torch tensors here — just before RNN consumes them
        padded_X = torch.tensor(padded_X, dtype=torch.float32)   # (batch, seq_len, embed_dim)
        if batch_y is not None:
            batch_y = torch.tensor(batch_y, dtype=torch.long)

        yield padded_X, lengths, batch_y