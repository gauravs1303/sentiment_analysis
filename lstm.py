import torch
from preprocessing import decode_label, get_batches
from rnn_scratch import compute_f1
import pandas as pd
import numpy as np
import os


class LSTM():
    """
    LSTM from scratch
    Steps:
        - Full LSTM forward pass with 4 gates
        - Manual BPTT through time
        - Manual Adam optimizer
        - Dropout on hidden state
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = dropout

        #1. Weight and bias initialization]

        concat_dim = input_dim + hidden_dim

        #a. Weightse: W maps concat_dim to hidden_dim
        self.W_f = self.xavier_init(hidden_dim, concat_dim)  # forget gate
        self.W_i = self.xavier_init(hidden_dim, concat_dim)  # input gate
        self.W_g = self.xavier_init(hidden_dim, concat_dim)  # cell gate
        self.W_o = self.xavier_init(hidden_dim, concat_dim)  # output gate

        #b. Biases
        self.b_f = np.ones((hidden_dim,), dtype=np.float32) # For retaintion in the first step
        self.b_i = np.zeros((hidden_dim,), dtype=np.float32)
        self.b_g = np.zeros((hidden_dim,), dtype=np.float32)
        self.b_o = np.zeros((hidden_dim,), dtype=np.float32)

        #c. Output layer
        self.W_hy = self.xavier_init(output_dim, hidden_dim)
        self.b_y  = np.zeros((output_dim,), dtype=np.float32)

        #2. Adam
        self.params = ['W_f','W_i','W_g','W_o', 'b_f','b_i','b_g','b_o', 'W_hy','b_y']

        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    #3. Other normal functions
    def xavier_init(self, rows, cols):
        limit = np.sqrt(6.0 / (rows + cols))
        return np.random.uniform(-limit, limit, (rows, cols)).astype(np.float32)

    def sigmoid(self, x):
        return np.where(x >= 0, 1/(1 + np.exp(-x)), np.exp(x)/(1 + np.exp(x)))
    def sigmoid_grad(self, s):
        """Pass sigmoid OUTPUT not input"""
        return s * (1 - s)

    def tanh(self, x):
        return np.tanh(x)

    def tanh_grad(self, t):
        return 1 - t ** 2

    def softmax(self, x):
        x = x - np.max(x)
        e = np.exp(x)
        return e / e.sum()

    def cross_entropy(self, probs, label):
        return -np.log(probs[label] + 1e-9)

    def apply_dropout(self, h, training=True):
        if not training or self.dropout == 0:
            return h, None
        mask = (np.random.rand(*h.shape) > self.dropout).astype(np.float32)
        return h * mask / (1 - self.dropout), mask

    #4. Forward Pass
    def forward(self, X, label, training=True):
        """
        Args:
            X : np.ndarray (T, input_dim) — one tweet
            label : int — true class index
            training : bool — enables dropout

        Returns:
            probs, loss, cache
        """
        T = X.shape[0]

        #a. Storage for BPTT
        h = np.zeros((T + 1, self.hidden_dim), dtype=np.float32)
        c = np.zeros((T + 1, self.hidden_dim), dtype=np.float32)
        f = np.zeros((T, self.hidden_dim), dtype=np.float32)
        i = np.zeros((T, self.hidden_dim), dtype=np.float32)
        g = np.zeros((T, self.hidden_dim), dtype=np.float32)
        o = np.zeros((T, self.hidden_dim), dtype=np.float32)
        z = np.zeros((T, self.hidden_dim), dtype=np.float32)  # tanh(c_t)
        xh = np.zeros((T, self.input_dim + self.hidden_dim), dtype=np.float32)

        dropout_masks = []

        for t in range(T):
            #b. Concatenate input and previous hidden
            xh[t] = np.concatenate([X[t], h[t]])    # (input_dim + hidden_dim,)

            #c. Gates
            f[t] = self.sigmoid(self.W_f @ xh[t] + self.b_f)
            i[t] = self.sigmoid(self.W_i @ xh[t] + self.b_i)
            g[t] = self.tanh(self.W_g @ xh[t] + self.b_g)
            o[t] = self.sigmoid(self.W_o @ xh[t] + self.b_o)

            #d. Cell and hidden state update
            c[t+1] = f[t] * c[t] + i[t] * g[t]
            z[t] = self.tanh(c[t+1])

            h_new = o[t] * z[t]

            #d. Apply dropout to hidden state
            h_new, mask = self.apply_dropout(h_new, training)
            dropout_masks.append(mask)
            h[t+1] = h_new

        #e. Output — use last hidden state
        logits = self.W_hy @ h[T] + self.b_y
        probs  = self.softmax(torch.tensor(logits)).numpy() \
                 if False else self._softmax_np(logits)
        loss = self.cross_entropy(probs, label)

        cache  = {
            'X': X, 'T': T,
            'h': h, 'c': c,
            'f': f, 'i': i, 'g': g, 'o': o,
            'z': z, 'xh': xh,
            'probs': probs, 'label': label,
            'dropout_masks': dropout_masks
        }
        return probs, loss, cache

    def _softmax_np(self, x):
        x = x - np.max(x)
        e = np.exp(x)
        return e / e.sum()

    #5. BPTT
    def BPTT(self, cache):
        """
        Backprop through time for LSTM.

        Gate derivatives (all use stored activations not pre-activations):
            df_t = dC_t * c_{t-1} * sigmoid_grad(f_t)
            di_t = dC_t * g_t * sigmoid_grad(i_t)
            dg_t = dC_t * i_t * tanh_grad(g_t)
            do_t = dh_t * tanh(c_t) * sigmoid_grad(o_t)
        """
        X = cache['X']
        T = cache['T']
        h = cache['h']
        c = cache['c']
        f = cache['f']
        i_gate = cache['i']
        g = cache['g']
        o = cache['o']
        z = cache['z']
        xh = cache['xh']
        probs = cache['probs']
        label = cache['label']
        masks = cache['dropout_masks']

        #a. Init gradients
        dW_f = np.zeros_like(self.W_f)
        dW_i = np.zeros_like(self.W_i)
        dW_g = np.zeros_like(self.W_g)
        dW_o = np.zeros_like(self.W_o)
        db_f = np.zeros_like(self.b_f)
        db_i = np.zeros_like(self.b_i)
        db_g = np.zeros_like(self.b_g)
        db_o = np.zeros_like(self.b_o)

        #b. Output layer gradients
        d_logits = probs.copy()
        d_logits[label] -= 1    # (C,)

        dW_hy = np.outer(d_logits, h[T])    # (C, H)
        db_y = d_logits     # (C,)
        dh = self.W_hy.T @ d_logits     # (H,) — seed for BPTT
        dc = np.zeros(self.hidden_dim, dtype=np.float32)

        #c. Unroll backwards
        for t in reversed(range(T)):
            # Un-apply dropout
            mask = masks[t]
            if mask is not None and self.dropout > 0:
                dh = dh * mask / (1 - self.dropout)

            # dh -> do and dc
            # h[t+1] = o[t] * tanh(c[t+1])
            do_t = dh * z[t] * self.sigmoid_grad(o[t])      # (H,)

            # Gradient through tanh(c) into c
            dc  += dh * o[t] * self.tanh_grad(z[t])     # accumulate dc

            # dc -> df, di, dg
            df_t = dc * c[t] * self.sigmoid_grad(f[t])      # (H,)
            di_t = dc * g[t] * self.sigmoid_grad(i_gate[t]) # (H,)
            dg_t = dc * i_gate[t] * self.tanh_grad(g[t])    # (H,)

            # Accumulate weight gradients
            dW_f += np.outer(df_t, xh[t])
            dW_i += np.outer(di_t, xh[t])
            dW_g += np.outer(dg_t, xh[t])
            dW_o += np.outer(do_t, xh[t])
            db_f += df_t
            db_i += di_t
            db_g += dg_t
            db_o += do_t

            # Gradient w.r.t. xh[t] = [x_t, h_{t-1}]
            dxh = (self.W_f.T @ df_t +
                   self.W_i.T @ di_t +
                   self.W_g.T @ dg_t +
                   self.W_o.T @ do_t)   # (input_dim + hidden_dim,)

            # Split into dx (unused) and dh for previous timestep
            dh = dxh[self.input_dim:]   # (H,) — pass back in time

            # Cell state gradient for previous step
            dc = dc * f[t]  # (H,)

        #d. Gradient clipping
        grads = {'W_f':  dW_f, 'W_i':  dW_i,
                 'W_g':  dW_g, 'W_o':  dW_o,
                 'b_f':  db_f, 'b_i':  db_i,
                 'b_g':  db_g, 'b_o':  db_o,
                 'W_hy': dW_hy,'b_y':  db_y}
        clip = 5.0
        for g_val in grads.values():
            np.clip(g_val, -clip, clip, out=g_val)

        return grads

    #6. Adam Update
    def adam_update(self, grads, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for p in self.params:
            g_val  = grads[p]
            self.m[p] = beta1 * self.m[p] + (1 - beta1) * g_val
            self.v[p] = beta2 * self.v[p] + (1 - beta2) * g_val**2
            m_hat = self.m[p] / (1 - beta1 ** self.t)
            v_hat = self.v[p] / (1 - beta2 ** self.t)
            param = getattr(self, p)
            param -= lr * m_hat/(np.sqrt(v_hat) + eps)

    #7. Predict
    def predict(self, X):
        probs, _, _ = self.forward(X, label=0, training=False)
        return int(np.argmax(probs))

    #8. Train
    def train_model(self, X, y, batch_size, lr, epochs, model_save_path):
        losses, accuracy, metrics = [], [], []

        for epoch in range(epochs):
            total_loss, correct = 0.0, 0
            all_preds, all_labels = [], []

            for padded_X, lengths, y_batch in get_batches(X, y, batch_size=1, shuffle=True):
                # Convert torch tensor to numpy for scratch model
                x_single = padded_X[0].numpy()
                label = y_batch[0].item()

                probs, loss, cache = self.forward(x_single, label, training=True)
                grads = self.BPTT(cache)
                self.adam_update(grads, lr=lr)

                total_loss += loss
                correct += (np.argmax(probs) == label)
                all_preds.append(np.argmax(probs))
                all_labels.append(label)

            avg_loss = total_loss / len(X)
            acc = correct/len(X)
            losses.append(avg_loss)
            accuracy.append(acc)
            metr = compute_f1(all_preds, all_labels)
            metrics.append(metr)
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"loss: {avg_loss:.4f} | acc: {acc:.4f}| "
                  f"avg_f1: {metr['avg_f1']:.4f}")

        self.save(model_save_path)
        return losses, accuracy, metrics

    #9. Save / Load / Test
    def save(self, path):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        torch.save({
            'W_f': self.W_f, 'W_i': self.W_i,
            'W_g': self.W_g, 'W_o': self.W_o,
            'b_f': self.b_f, 'b_i': self.b_i,
            'b_g': self.b_g, 'b_o': self.b_o,
            'W_hy': self.W_hy, 'b_y': self.b_y,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, weights_only=False)
        self.W_f = ckpt['W_f']; self.W_i = ckpt['W_i']
        self.W_g = ckpt['W_g']; self.W_o = ckpt['W_o']
        self.b_f = ckpt['b_f']; self.b_i = ckpt['b_i']
        self.b_g = ckpt['b_g']; self.b_o = ckpt['b_o']
        self.W_hy = ckpt['W_hy']; self.b_y = ckpt['b_y']

    def test(self, X, tweet_ids, output_path, model_path):
        self.load(model_path)
        print(f"Loaded model from: {model_path}")
        predictions = []
        for padded_X, lengths, _ in get_batches(X, y=None, batch_size=1, shuffle=False):
            x_single = padded_X[0].numpy()
            predictions.append(decode_label(self.predict(x_single)))
        pd.DataFrame({'tweet_id': tweet_ids, 'sentiment': predictions}) \
          .to_csv(output_path, index=False)