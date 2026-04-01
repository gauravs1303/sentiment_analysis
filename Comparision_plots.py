"""
Command:
    python Observation_t1.py --input_dir  Task1/logs/ --output_dir   Task1/plots/
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
import os

#1. Load Logs
def load_log(path):
    """
    Expected keys: losses, accuracy, metrics
    """
    files = os.listdir(path)
    if len(files)>1:
        print(f"Multiple Logs in the folder {path}")
        return None
    if len(files) == 0:
        print(f"No file found at : {path}")
    
    file = os.path.join(path, files[0])
    log = torch.load(file, weights_only=False)
    print(f"Loaded: {files[0]} for ({len(log['losses'])} epochs)")
    return log

#2. Extract log dictionary
def extract_series(log):
    """
    Returns dict of lists, one value per epoch.
    """
    if log is None:
        return None

    metrics = log['metrics']

    return {
        'losses' : log['losses'],
        'accuracy' : [a * 100 for a in log['accuracy']],
        'macro_f1' : [m['macro_f1'] for m in metrics],
        'micro_f1' : [m['micro_f1'] for m in metrics],
        'avg_f1' : [m['avg_f1']   for m in metrics],
        'f1_neg' : [m['f1_per_class'][0] for m in metrics],
        'f1_neu' : [m['f1_per_class'][1] for m in metrics],
        'f1_pos' : [m['f1_per_class'][2] for m in metrics],
    }

#3. Helpers

# Colors and labels
MODEL_STYLES = {
    'RNN Scratch' : {'color': '#E05C5C', 'linestyle': '-',  'marker': 'o'},
    'RNN nn' : {'color': '#4C8BF5', 'linestyle': '-',  'marker': 's'},
    'RNN Comp : LSTM' : {'color': '#2ECC71', 'linestyle': '-',  'marker': '^'},
}

def plot_series(ax, series_dict, key, title, ylabel, pct=False):
    """Plot one metric across all available models on a given axes."""
    for name, series in series_dict.items():
        if series is None:
            continue
        epochs = list(range(1, len(series[key]) + 1))
        style  = MODEL_STYLES[name]
        ax.plot(epochs, series[key],
                label=name,
                color=style['color'],
                linestyle=style['linestyle'],
                marker=style['marker'],
                markersize=4,
                linewidth=2)

    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25, linestyle='--')


def add_final_table(ax, series_dict):
    """Add a text table of final epoch metrics to a given axes."""
    ax.axis('off')
    rows  = []
    cols  = ['Model', 'Loss', 'Acc %', 'Macro F1', 'Micro F1', 'Avg F1']

    for name, s in series_dict.items():
        if s is None:
            rows.append([name, '-', '-', '-', '-', '-'])
        else:
            rows.append([
                name,
                f"{s['losses'][-1]:.4f}",
                f"{s['accuracy'][-1]:.1f}",
                f"{s['macro_f1'][-1]:.4f}",
                f"{s['micro_f1'][-1]:.4f}",
                f"{s['avg_f1'][-1]:.4f}",
            ])

    table = ax.table(
        cellText=rows,
        colLabels=cols,
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.1, 1.8)

    # Style header row
    for j in range(len(cols)):
        table[0, j].set_facecolor('#2C3E50')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Style model rows with their colors
    model_names = list(series_dict.keys())
    for i, name in enumerate(model_names):
        color = MODEL_STYLES[name]['color']
        for j in range(len(cols)):
            table[i + 1, j].set_facecolor(color + '22')  # transparent tint

    ax.set_title('Final epoch results', fontsize=11, fontweight='bold', pad=12)

def plot_all(series_dict, output_dir):
    """
    Generate all comparison plots and save to output_dir.

    Plots:
        1. overview_curves.png — 2x2: loss, accuracy, avg F1, summary table
        2. f1_detail.pngm — 1x3: macro, micro, avg F1 per epoch
        3. per_class_f1.png — 1x3: neg / neu / pos F1 per model
        4. final_bar.png — bar chart of final Avg F1 per model
    """
    os.makedirs(output_dir, exist_ok=True)

    #1. Fig 1 : overview curves
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle('Model Comparison — Training Overview', fontsize=14, fontweight='bold', y=1.01)

    plot_series(axes[0, 0], series_dict, 'losses', 'Loss per epoch', 'Cross-Entropy Loss')
    plot_series(axes[0, 1], series_dict, 'accuracy', 'Accuracy per epoch', 'Accuracy (%)')
    plot_series(axes[1, 0], series_dict, 'avg_f1', 'Avg F1 per epoch', 'Avg F1 Score')
    add_final_table(axes[1, 1], series_dict)

    plt.tight_layout()
    p = os.path.join(output_dir, 'overview_curves.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # 2. Fig 2 : F1 Detail
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('F1 Score Detail per Epoch', fontsize=13, fontweight='bold')

    plot_series(axes[0], series_dict, 'macro_f1', 'Macro F1', 'F1 Score')
    plot_series(axes[1], series_dict, 'micro_f1', 'Micro F1', 'F1 Score')
    plot_series(axes[2], series_dict, 'avg_f1',   'Avg F1 (assignment score)', 'F1 Score')

    plt.tight_layout()
    p = os.path.join(output_dir, 'f1_detail.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    #3. Fig 3 : Per-class F1
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Per-Class F1 per Epoch', fontsize=13, fontweight='bold')

    plot_series(axes[0], series_dict, 'f1_neg', 'Negative class F1', 'F1 Score')
    plot_series(axes[1], series_dict, 'f1_neu', 'Neutral class F1',  'F1 Score')
    plot_series(axes[2], series_dict, 'f1_pos', 'Positive class F1', 'F1 Score')

    plt.tight_layout()
    p = os.path.join(output_dir, 'per_class_f1.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    #4. Fig 4 :  Final Avg F1 Bar Chart
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.suptitle('Final Avg F1 Score — Model Comparison', fontsize=13, fontweight='bold')

    names  = [n for n, s in series_dict.items() if s is not None]
    values = [series_dict[n]['avg_f1'][-1] for n in names]
    colors = [MODEL_STYLES[n]['color'] for n in names]

    bars = ax.bar(names, values, color=colors, width=0.5, edgecolor='white', linewidth=1.2)

    # Add value labels on top of bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{val:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('Avg F1 Score', fontsize=10)
    ax.set_ylim(0, min(1.0, max(values) * 1.15))
    ax.grid(True, axis='y', alpha=0.25, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    p = os.path.join(output_dir, 'final_bar.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")


def print_summary(series_dict):
    """Print a clean text summary table to terminal."""
    print("\n" + "=" * 65)
    print(f"  {'Model':<15} {'Loss':>8} {'Acc%':>8} {'MacroF1':>9} {'MicroF1':>9} {'AvgF1':>8}")
    print("=" * 65)
    for name, s in series_dict.items():
        if s is None:
            print(f"  {name:<15} {'N/A':>8}")
            continue
        print(f"  {name:<15}"
              f"  {s['losses'][-1]:>7.4f}"
              f"  {s['accuracy'][-1]:>7.1f}"
              f"  {s['macro_f1'][-1]:>8.4f}"
              f"  {s['micro_f1'][-1]:>8.4f}"
              f"  {s['avg_f1'][-1]:>7.4f}")
    print("=" * 65 + "\n")

# ─────────────────────── Main ───────────────────────

def main(input_dir, output_dir):

    rnn_scratch_data  = load_log(os.path.join(input_dir, "rnn_scratch"))
    rnn_nn_data = load_log(os.path.join(input_dir, "rnn"))
    rnn_comp_data = load_log(os.path.join(input_dir, "rnn_comp"))

    # Extract
    series_dict = {
        'RNN Scratch' : extract_series(rnn_scratch_data),
        'RNN nn' : extract_series(rnn_nn_data),
        'RNN Comp : LSTM' : extract_series(rnn_comp_data),
    }

    # Generating and saving all plots
    print("Generating plots...")
    plot_all(series_dict, output_dir)
    print(f"\nDone and saved to: {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare training logs from all 3 models')
    parser.add_argument('--input_dir',   type=str, default='Task1/logs/', help='Root directory, inside it there are folders : rnn_scratch, rnn, rnn_comp')
    parser.add_argument('--output_dir',   type=str, default='Task1/plots/', help='Directory to save comparison plots')
    args = parser.parse_args()

    main(args.input_dir, args.output_dir)
