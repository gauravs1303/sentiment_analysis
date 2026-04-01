import torch
import os

from preprocessing import preprocess, load_glove_embedding
from rnn_nn import RNN_nn
from rnn_scratch import RNN_from_scratch
from lstm import LSTM


import argparse


def main(mode, batch_size, lr, epochs, hidden_dim,
         dataset_path, model, glove_path, model_save_path=None, model_path=None, output_path=None):
    
    #1. Prerpocessing
    #a. GloVe import
    word2vec, embed_dim = load_glove_embedding(glove_path)
    #b. Preprocess
    tweet_ids, X, y, vocab = preprocess(dataset_path, word2vec,  embed_dim, is_train=(mode=="train"))
    #c. filtering
    word2vec = {w: v for w, v in word2vec.items() if w in vocab}
    print(f"Filtered vocab size : {len(word2vec)}")

    #2. Built model
    # pick model based on --model flag
    if model == "rnn_scratch":
        MODEL = RNN_from_scratch(embed_dim, hidden_dim, 3)
    elif model == "rnn":
        MODEL = RNN_nn(embed_dim, hidden_dim, 3)
    elif model == "rnn_comp":
        MODEL = LSTM(embed_dim, hidden_dim, 3)
    else:
        raise ValueError(f"Unknown model: {model}")
    
    # Train
    if mode == "train":
        print(f"\nTraining for {epochs} epochs, batch_size {batch_size}, and lr={lr}")
        losses, accuracy, metrics = MODEL.train_model(X, y, batch_size, lr, epochs, model_save_path)

        # Save logs
        log_dir = f"logs/{model}"
        os.makedirs(log_dir, exist_ok=True)
        torch.save({
        'losses':   losses,
        'accuracy': accuracy,
        'metrics': metrics
    }, f'{log_dir}/hd_{hidden_dim}_lr_{lr}_epochs_{epochs}.pt')

    # inference
    elif mode == "inference":
        MODEL.test(X, tweet_ids, output_path, model_path)
        print(f"Predictions saved to: {output_path}")
        


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Training/Testing the sentiment model')

    # Common hyperparameters
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Number of training epochs")
    # train mode
    parser.add_argument("--mode", type=str, choices=["train", "inference"], required=True, help="Run mode: train or inference")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to dataset CSV file")
    parser.add_argument("--model", type=str, choices=["rnn_scratch", "rnn", "rnn_comp"], required=True, help="Model architecture or checkpoint name without any extension")
    parser.add_argument("--glove_path", default="glove.twitter.27B.100d.txt",type=str, help="GloVe embedding file path")
    parser.add_argument("--model_save_path", type=str, help="Where to save trained model in train mode")
    # inference mode
    parser.add_argument("--model_path", type=str, help="Path to trained model file")
    parser.add_argument("--output_path", type=str, help="Where to save predictions")

    args = parser.parse_args()
    main(args.mode, args.batch_size, args.lr, args.epochs, args.hidden_dim,
         args.dataset_path, args.model, args.glove_path, args.model_save_path, args.model_path, args.output_path)
