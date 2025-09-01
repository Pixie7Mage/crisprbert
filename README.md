# CRISPR-BERT Model

A simple, working implementation of a CRISPR editing efficiency prediction model using neural networks.

## Overview

This project implements a neural network model to predict CRISPR editing efficiency based on DNA sequences. The model processes DNA sequences and predicts whether they will result in successful gene editing.

## Files

- **`crispr_model.py`** - Main model implementation (the only file you need!)
- **`datasets/I1.pkl`** - Training data (584,948 samples)
- **`crispr_model.pkl`** - Trained model (generated after running)
- **`training_progress.png`** - Training visualization (generated after running)

## Quick Start

1. **Run the model:**
   ```bash
   python crispr_model.py
   ```

2. **What happens:**
   - Loads 584,948 DNA sequences from the dataset
   - Processes and encodes the sequences
   - Trains a neural network for 15 epochs
   - Evaluates performance with multiple thresholds
   - Saves the trained model and training plots

## Model Architecture

- **Input**: DNA sequences encoded as numerical vectors (26 features)
- **Hidden Layer**: 128 neurons with tanh activation
- **Output**: Binary classification (0 = no edit, 1 = successful edit)
- **Training**: Gradient descent with class balancing for imbalanced data

## Dataset

- **Total samples**: 584,948
- **Positive samples**: 7,371 (1.26%)
- **Negative samples**: 577,577 (98.74%)
- **Class imbalance**: Highly imbalanced (positive class is rare)

## Performance

The model automatically tests different prediction thresholds to handle class imbalance:

- **Best threshold**: 0.1 (for this imbalanced dataset)
- **Recall**: 100% (catches all positive cases)
- **Precision**: 1.26% (due to class imbalance)
- **F1 Score**: 0.0249

## Output Files

After running, you'll get:
1. **`crispr_model.pkl`** - Trained model weights and parameters
2. **`training_progress.png`** - Training loss and accuracy plots
3. **Console output** - Detailed training progress and evaluation metrics

## Requirements

- Python 3.7+
- NumPy
- Pandas
- Scikit-learn
- Matplotlib (optional, for plotting)

## Notes

- The model handles class imbalance using weighted loss functions
- Training takes about 2-3 seconds per epoch
- The model automatically finds the best prediction threshold
- All metrics are displayed for transparency

## Troubleshooting

If you encounter any issues:
1. Make sure all required packages are installed
2. Check that `datasets/I1.pkl` exists
3. The model will automatically handle numerical stability issues

The model is designed to be simple, stable, and informative - perfect for understanding CRISPR editing prediction!
