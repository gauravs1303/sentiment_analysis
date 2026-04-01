import torch
import numpy as np
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from preprocessing import decode_label, get_batches
import pandas as pd
import os

#1. Compute F1 score
def compute_f1(predictions, labels, num_classes=3):
    """Compute Macro F1, Micro F1, and their average"""
    #1. Convert to numpy for easy indexing
    predictions = np.array(predictions)
    labels = np.array(labels)

    #2. Per-class TP, FP, FN
    TP = np.zeros(num_classes)
    FP = np.zeros(num_classes)
    FN = np.zeros(num_classes)

    for c in range(num_classes):
        TP[c] = ((predictions == c) & (labels == c)).sum()
        FP[c] = ((predictions == c) & (labels != c)).sum()
        FN[c] = ((predictions != c) & (labels == c)).sum()

    #3. Macro F1
    # Compute F1 per class, then average
    precision_per_class = np.zeros(num_classes)
    recall_per_class = np.zeros(num_classes)
    f1_per_class = np.zeros(num_classes)

    for c in range(num_classes):
        precision_per_class[c] = TP[c] / (TP[c] + FP[c] + 1e-9)
        recall_per_class[c] = TP[c] / (TP[c] + FN[c] + 1e-9)
        f1_per_class[c] = (2 * precision_per_class[c] * recall_per_class[c] /
                            (precision_per_class[c] + recall_per_class[c] + 1e-9))

    macro_f1 = f1_per_class.mean()

    #4. Micro F1
    # Aggregate TP/FP/FN across all classes, then compute F1 once
    micro_precision = TP.sum() / (TP.sum() + FP.sum() + 1e-9)
    micro_recall = TP.sum() / (TP.sum() + FN.sum() + 1e-9)
    micro_f1 = (2 * micro_precision * micro_recall /
                       (micro_precision + micro_recall + 1e-9))

    avg_f1 = (macro_f1 + micro_f1) / 2     # scores
    
    return {
        'macro_f1' : macro_f1,
        'micro_f1' : micro_f1,
        'avg_f1' : avg_f1,
        'f1_per_class': f1_per_class,
        'TP': TP, 'FP': FP, 'FN': FN
    }

# ────────────────────────────────────────────────────────────────────────────────────────────

#2. RNN from scratch implementation
class RNN_from_scratch():
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.input_dim = input_dim
        # Weight initialization
        self.W_xh = self.xavier_init(self.hidden_dim, self.input_dim)     # (H, D) where D is embedded size per token
        self.W_hh = self.xavier_init(self.hidden_dim, self.hidden_dim)    # (H, H)
        self.W_hy = self.xavier_init(self.output_dim, self.hidden_dim)    # (C, H) where C is number of classes

        # bias initialization
        self.b_h = torch.zeros(self.hidden_dim)  # (H,)
        self.b_y = torch.zeros(self.output_dim)  # (C,)

    #1. tanh activation function
    def tanh(self, x):
        return torch.tanh(x)
    #2. tanh grad
    def tanh_grad(self, h):
        return 1 - h**2
    #3. xavier initializtion for weigths and biases
    def xavier_init(self, n_in, n_out):
        limit = (6 / (n_in + n_out))**0.5
        W = torch.empty(n_in, n_out).uniform_(-limit, limit)
        return W
    #4. Softmax
    def softmax(self, x):
        # Numerical stability
        x = x - torch.max(x)
        exp_x = torch.exp(x)
        return exp_x / torch.sum(exp_x)
    #5. Cross Entropy loss
    def cross_entropy_loss(self, probs, label):
        return -torch.log(probs[label]+1e-9)

    #6. Forward Pass
    def forward(self, X, label):
        '''
        args:
            X : torch.tensor of shape (T, D) - one tweet, where T is no of token in tweet
            label : int -  index of true class label
        
        returns: loss, prob, cache fot BPTT
        '''
        # Step 1  : Storing the hidden state
        T = X.shape[0]      # N
        h = torch.zeros(T+1, self.hidden_dim)   # (N+1, H)
        z = torch.zeros(T, self.hidden_dim)     # (N, H)

        # Step 2 : Loop through time
        for t in range(T):
            z[t] = self.W_xh @ X[t] + self.W_hh @ h[t] + self.b_h      # (H,)
            h[t+1] = self.tanh(z[t])    # (H,)

        # Step 3 : saving the results
        logits = self.W_hy @ h[T] + self.b_y    # (C,)
        probs = self.softmax(logits)            # (C, )
        loss = self.cross_entropy_loss(probs, label)    # (C,)
        cache = {'X': X, 'h': h, 'z':z, 'probs': probs, 'label': label, 'T': T}

        return probs, loss, cache
    
    #7. Back prop through time
    def BPTT(self, cache):
        '''
        Compute the gradient of all the weights
        returns : dictionary of gradient
                    dW_xh, dW_hh, dW_hy, db_h, db_y
        '''
        X = cache['X']  # (N,)
        h = cache['h']  # (N+1, H)
        probs = cache['probs']  # (N, C)
        label = cache['label']  # (N, C)
        T = cache['T']  # (N)

        # Step 1 : Intialize the gradients to be zero
        dW_xh = torch.zeros_like(self.W_xh)
        dW_hh = torch.zeros_like(self.W_hh)
        dW_hy = torch.zeros_like(self.W_hy)
        db_h = torch.zeros_like(self.b_h)
        db_y = torch.zeros_like(self.b_y)

        # Step 2 : Starting from the output layer i.e. probs
        # combined softmax + cross ent gradient, d_logit = pi - y, for i = c and pi for rest
        d_logits = probs.clone()
        d_logits[label] -= 1        # (C,)

        # Output weight grad
        dW_hy = torch.outer(d_logits, h[T]) # (C, H)
        db_y = d_logits # (C,)

        # From output layer
        dh = self.W_hy.T @ d_logits # (H,)

        # Step 3 : Unrolling backwards through time
        for t in range(T - 1, -1, -1):
            dz = dh * self.tanh_grad(h[t+1])    # (H,)

            # Weight grad
            dW_xh += torch.outer(dz, X[t])      # (H, D)
            dW_hh += torch.outer(dz, h[t])      # (H, H)
            db_h += dz                          # (H,)

            # Pass gradient
            dh = self.W_hh.T @ dz   # (H,)

        # Step 4 : Gradient Clipping : Prevent exploading gradient
        clip = 5.0
        for grad in [dW_xh, dW_hh, dW_hy, db_h, db_y]:
            torch.clamp_(grad, -clip, clip)

        return {'dW_xh': dW_xh,
                'dW_hh': dW_hh,
                'dW_hy': dW_hy,
                'db_h': db_h,
                'db_y': db_y
                }
    
    #8. Weight update
    def update(self, grads, lr):
        self.W_xh -= lr * grads["dW_xh"]
        self.W_hh -= lr * grads["dW_hh"]
        self.W_hy -= lr * grads["dW_hy"]
        self.b_h -= lr * grads["db_h"]
        self.b_y -= lr * grads["db_y"]

    #9. Predict
    def predict(self, X):
        """Return Predicted class index"""
        probs, _, _ = self.forward(X, label=0)
        return torch.argmax(probs).item()
    
    #10. Save
    def save(self, path):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        torch.save({'W_xh': self.W_xh, 'W_hh': self.W_hh, 'W_hy': self.W_hy,
                    'b_h': self.b_h, 'b_y': self.b_y,
                    'hidden_dim': self.hidden_dim, 'output_dim': self.output_dim}, path)

    #11. Load while testing
    def load(self, path):
        model_loaded = torch.load(path, weights_only=True)
        self.W_xh = model_loaded['W_xh']
        self.W_hh = model_loaded['W_hh']
        self.W_hy = model_loaded['W_hy']
        self.b_h  = model_loaded['b_h']
        self.b_y  = model_loaded['b_y']

    #12. Train model
    def train_model(self, X, y, batch_size, lr, epochs, model_save_path):
        # Only support batch_size 1
        if batch_size != 1:
            print("Warning: RNN from scratch model only supports batch_size=1")
        accuracy = []
        losses = []
        metrics = []

        #a. Training epochs
        for epoch in range(epochs):
            total_loss  = 0.0
            correct     = 0

            all_preds = []
            all_labels = []

            #b. Batch iteration
            for padded_X, lengths, y_batch in get_batches(X, y, batch_size=1, shuffle=True):
                x_single = padded_X[0]
                label = y_batch[0].item()

                probs, loss, cache = self.forward(x_single, label)
                grads = self.BPTT(cache)
                self.update(grads, lr=lr)

                total_loss += loss.item()
                correct    += (torch.argmax(probs).item() == label)

                all_preds.append(self.predict(x_single))
                all_labels.append(y_batch[0].item())

            #c. Logs
            avg_loss = total_loss / len(X)
            acc = correct / len(X)
            losses.append(avg_loss)
            accuracy.append(acc)
            metr = compute_f1(all_preds, all_labels)
            metrics.append(metr)
            print(f"Epoch {epoch+1}/{epochs} | loss: {avg_loss:.4f} | train acc: {acc:.4f}\
                \n'macro_f1': {metr['macro_f1']} | 'micro_f1': {metr['micro_f1']} | 'avg_f1': {metr['avg_f1']}")

        #d. Save model
        self.save(model_save_path)
        print(f"\nModel saved to: {model_save_path}")

        return losses, accuracy, metrics

    #13. Inference
    def test(self, X, tweet_ids, output_path, model_path):
        #a. Load saved weights
        self.load(model_path)
        print(f"Loaded model from: {model_path}")

        #b. Run predictions
        predictions = []
        for padded_X, lengths, _ in get_batches(X, y=None, batch_size=1, shuffle=False):
            x_single  = padded_X[0]
            pred_idx  = self.predict(x_single)
            predictions.append(decode_label(pred_idx))

        # Save predictions CSV
        out_df = pd.DataFrame({'tweet_id': tweet_ids, 'sentiment': predictions})
        out_df.to_csv(output_path, index=False)