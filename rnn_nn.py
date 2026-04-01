import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from preprocessing import decode_label, get_batches
from rnn_scratch import compute_f1
import pandas as pd
import os

class RNN_nn(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.3):
        super(RNN_nn, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        #1. RNN layer
        self.rnn = nn.RNN(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            nonlinearity= 'tanh'
        )

        #2. Dropout
        self.dropout = nn.Dropout(dropout)
        #3. Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)

    
    #4. Forward pass
    def forward(self, X, lengths):
        '''
        Args:
            X : (batch, seq_len, embed_dim)
            lengths : list od real sequence lenghts per sample
        returns:
            logits : (batch, output_dim)
        '''
        #a. Pack Skip padding in RNN
        packed = pack_padded_sequence(X, lengths, batch_first=True, enforce_sorted=False)

        #b. RNN forward : (num_layers, batch, hidden_dim)
        _, hidden = self.rnn(packed)

        #c. Take last layer's hidden state : (batch, hidden_dim)
        last_hidden = hidden[-1]

        #d. Dropout before classifier
        out = self.dropout(last_hidden)

        #e. Project to class scores
        logits = self.fc(out)   # (batch, output_dim)
        return logits
    
    #5. Train
    def train_model(self, X, y, batch_size, lr, epochs, model_save_path):
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        losses   = []
        accuracy = []
        metrics = []

        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            correct    = 0

            all_preds = []
            all_labels = []

            for padded_X, lengths, y_batch in get_batches(X, y, batch_size, shuffle=True):
                optimizer.zero_grad()

                logits = self(padded_X, lengths)    # (batch, 3)
                loss = criterion(logits, y_batch)   # scalar

                loss.backward()     # automatically computes all gradients
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)  # same clipping
                optimizer.step()

                total_loss += loss.item() * len(y_batch)
                correct += (logits.argmax(dim=1) == y_batch).sum().item()

                all_preds.extend(logits.argmax(dim=1).tolist())
                all_labels.extend(y_batch.tolist())

            avg_loss = total_loss / len(X)
            acc = correct / len(X)
            losses.append(avg_loss)
            accuracy.append(acc)
            metr = compute_f1(all_preds, all_labels)
            metrics.append(metr)
            print(f"Epoch {epoch+1}/{epochs} | loss: {avg_loss:.4f} | train acc: {acc:.4f}\
                \n'macro_f1': {metr['macro_f1']} | 'micro_f1': {metr['micro_f1']} | 'avg_f1': {metr['avg_f1']}")

        self.save(model_save_path)

        return losses, accuracy, metrics
    
    #6. Save
    def save(self, path):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        torch.save(self.state_dict(), path)

    #7. Load
    def load(self, path):
        self.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
        return self
    #8. Predict
    def predict(self, X):
        self.eval()
        with torch.no_grad():
            logits = self(X.unsqueeze(0), [X.shape[0]])
            return logits.argmax(dim=1).item()

    #9. Inference
    def test(self, X, tweet_ids, output_path, model_path):
        self.load(model_path)
        self.eval()
        predictions = []
        with torch.no_grad():
            for padded_X, lengths, _ in get_batches(X, y=None, batch_size=32, shuffle=False):
                preds = self(padded_X, lengths).argmax(dim=1).tolist()
                predictions.extend([decode_label(p) for p in preds])
        pd.DataFrame({'tweet_id': tweet_ids, 'sentiment': predictions}).to_csv(output_path, index=False)
        print(f"Predictions saved to: {output_path}")
