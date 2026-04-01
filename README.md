# Sentiment Analysis — RNN & LSTM from Scratch

Three sentiment classifiers built from the ground up in PyTorch, classifying text into **negative**, **neutral**, and **positive** sentiment.

---

## Models

| Model | Description |
|-------|-------------|
| `rnn_scratch.pth` | RNN with manual BPTT — no nn module |
| `rnn.pth` | RNN using nn.RNN + autograd |
| `lstm.pth` | LSTM with manual gates + Adam |

---

## File Structure

```
├── main.py                  # Entry point
├── preprocessing.py         # Text cleaning, GloVe loading, vocab
├── rnn_scratch.py           # RNN forward + BPTT + SGD
├── rnn_nn.py                # nn.Module RNN
├── lstm.py                  # LSTM from scratch with manual Adam
├── Comparision_plots.py    # Plot training comparison
├── train.csv                # Training data
├── prediction.csv           # Sample predictions
├── models/                  # Saved checkpoints
│   ├── rnn_scratch.pth
│   ├── rnn.pth
│   └── lstm.pth
├── logs/
│   ├── rnn_scratch/
│   ├── rnn/
│   ├── rnn_comp/
├── glove/
    ├──glove.twitter.27B.100d.txt
├── plots/
# Graphs
    ├── overview_curves.png
    ├── f1_detail.png
    ├── final_bar.png
    └── per_class_f1.png
```

---

## Setup

```bash
pip install torch numpy pandas matplotlib scikit-learn
```

---

## Training

```bash
# RNN from scratch
python main.py --mode train --model rnn_scratch --dataset_path train.csv --glove_path glove/glove.twitter.27B.100d.txt --model_save_path models/rnn_scratch.pth --hidden_dim 128 --epochs 10 --lr 0.001

# nn.Module RNN
python main.py --mode train --model rnn --dataset_path train.csv --glove_path glove/glove.twitter.27B.100d.txt --model_save_path models/rnn.pth --hidden_dim 128 --batch_size 32 --epochs 10 --lr 0.001

# LSTM
python main.py --mode train --model rnn_comp --dataset_path train.csv --glove_path glove/glove.twitter.27B.100d.txt --model_save_path models/lstm.pth --hidden_dim 128 --epochs 10 --lr 0.001
```

---

## Inference

```bash
# RNN from scratch
python main.py --mode inference --model rnn_scratch --dataset_path train.csv --glove_path glove/glove.twitter.27B.100d.txt --model_path models/rnn_scratch.pth --output_path prediction.csv

# nn.Module RNN
python main.py --mode inference --model rnn --dataset_path train.csv --glove_path glove/glove.twitter.27B.100d.txt --model_path models/rnn.pth --output_path prediction.csv

# LSTM
python main.py --mode inference --model rnn_comp --dataset_path train.csv --glove_path glove/glove.twitter.27B.100d.txt --model_path models/lstm.pth --output_path prediction.csv
```

---

## Results

![Overview Curves](plots/overview_curves.png)

![F1 Detail](plots/f1_detail.png)

![Final Bar](plots/final_bar.png)

![Per-Class F1](plots/per_class_f1.png)

---

## How It Works

- **RNN from Scratch**: Manual forward with Elman recurrence, hand-coded BPTT, gradient clipping at ±5
- **nn.Module RNN**: Uses `nn.RNN` with `pack_padded_sequence` for efficient handling of variable-length sequences
- **LSTM**: Full manual gate implementation (forget, input, cell, output), manual Adam optimizer with bias correction, dropout on hidden states

Evaluation: Average of Macro-F1 and Micro-F1