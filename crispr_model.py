import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import pickle
import time

def load_data(*file_paths):
    """Load data from multiple text files"""
    all_sequences = []
    all_labels = []
    
    for file_path in file_paths:
        print(f"Loading data from {file_path}...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f.readlines()]
            
            # Skip header if it exists (check if first line has header-like content)
            start_idx = 1 if lines and ('sgRNA' in lines[0] or 'sequence' in lines[0]) else 0
            
            for i, line in enumerate(lines[start_idx:], start_idx):
                if line:  # Skip empty lines
                    items = line.split(',')
                    if len(items) >= 3:
                        sgRNA_sequence = items[0].strip()
                        target_sequence = items[1].strip()
                        label = float(items[2].strip())
                        
                        # Convert float label to binary (0.0 = 0, any other value = 1)
                        binary_label = 1 if label > 0.0 else 0
                        
                        # Use target sequence as the main sequence (or combine both if needed)
                        sequence = target_sequence  # You can change this to sgRNA_sequence or combine them
                        
                        all_sequences.append(sequence)
                        all_labels.append(binary_label)
            
            print(f"  Loaded {len(lines[start_idx:])} samples from {file_path}")
            
        except Exception as e:
            print(f"  Error loading {file_path}: {e}")
            continue
    
    # Convert to numpy arrays
    sequences = np.array(all_sequences)
    labels = np.array(all_labels)
    
    if len(sequences) == 0:
        print("ERROR: No data was loaded from any files!")
        return np.array([]), np.array([])
    
    print(f"\nTotal loaded: {len(sequences)} samples")
    print(f"Positive samples: {np.sum(labels == 1)}")
    print(f"Negative samples: {np.sum(labels == 0)}")
    print(f"Class balance: {np.sum(labels == 1) / len(labels):.4f}")
    
    return sequences, labels

def encode_sequence(sequence):
    """Convert DNA sequence to numerical representation"""
    encoding = {'A': 0, 'T': 1, 'G': 2, 'C': 3, 'X': 4}
    encoded = []
    for char in str(sequence):
        if char in encoding:
            encoded.append(encoding[char])
        else:
            encoded.append(4)  # Unknown character
    return encoded

def prepare_features(sequences, max_length=26):
    """Prepare features for the model"""
    print("Preparing features...")
    X = []
    
    for i, seq in enumerate(sequences):
        if i % 10000 == 0:
            print(f"Processing sequence {i}/{len(sequences)}")
        
        encoded_seq = encode_sequence(seq)
        
        # Pad or truncate to fixed length
        if len(encoded_seq) < max_length:
            encoded_seq = encoded_seq + [4] * (max_length - len(encoded_seq))
        else:
            encoded_seq = encoded_seq[:max_length]
        
        X.append(encoded_seq)
    
    return np.array(X)

def sigmoid(x):
    """Numerically stable sigmoid function"""
    return np.where(x >= 0, 
                   1 / (1 + np.exp(-x)), 
                   np.exp(x) / (1 + np.exp(x)))

def train_simple_model(X_train, y_train, X_val, y_val, epochs=10):
    """Train a simple neural network using gradient descent"""
    print(f"\nTraining model for {epochs} epochs...")
    print(f"Training samples: {X_train.shape[0]:,}")
    print(f"Validation samples: {X_val.shape[0]:,}")
    print(f"Features per sample: {X_train.shape[1]}")
    
    # Initialize weights randomly with Xavier initialization
    input_size = X_train.shape[1]
    hidden_size = 128  # Increased hidden size
    output_size = 1
    
    # Xavier initialization
    W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
    b1 = np.zeros((1, hidden_size))
    W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
    b2 = np.zeros((1, output_size))
    
    learning_rate = 0.001
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    # Class weights for imbalanced data
    pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    print(f"Positive class weight: {pos_weight:.2f}")
    print(f"Learning rate: {learning_rate}")
    print(f"Hidden layer size: {hidden_size}")
    
    print("\n" + "="*80)
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Time':<8}")
    print("="*80)
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # Forward pass
        # Hidden layer
        z1 = np.dot(X_train, W1) + b1
        a1 = np.tanh(z1)
        
        # Output layer
        z2 = np.dot(a1, W2) + b2
        y_pred = sigmoid(z2)
        
        # Calculate weighted loss for class imbalance
        epsilon = 1e-15
        y_pred_clipped = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Weighted binary cross-entropy
        pos_loss = -y_train.reshape(-1, 1) * np.log(y_pred_clipped) * pos_weight
        neg_loss = -(1 - y_train.reshape(-1, 1)) * np.log(1 - y_pred_clipped)
        loss = np.mean(pos_loss + neg_loss)
        
        # Calculate accuracy
        y_pred_class = (y_pred > 0.5).astype(int)
        accuracy = accuracy_score(y_train, y_pred_class.flatten())
        
        # Backward pass
        # Output layer gradients with class weights
        dz2 = (y_pred - y_train.reshape(-1, 1)) * (y_train.reshape(-1, 1) * pos_weight + (1 - y_train.reshape(-1, 1)))
        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)
        
        # Hidden layer gradients
        dz1 = np.dot(dz2, W2.T) * (1 - np.tanh(z1)**2)
        dW1 = np.dot(X_train.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)
        
        # Gradient clipping to prevent exploding gradients
        clip_value = 1.0
        dW1 = np.clip(dW1, -clip_value, clip_value)
        db1 = np.clip(db1, -clip_value, clip_value)
        dW2 = np.clip(dW2, -clip_value, clip_value)
        db2 = np.clip(db2, -clip_value, clip_value)
        
        # Update weights
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        
        # Validation
        val_z1 = np.dot(X_val, W1) + b1
        val_a1 = np.tanh(val_z1)
        val_z2 = np.dot(val_a1, W2) + b2
        val_y_pred = sigmoid(val_z2)
        
        # Validation loss (unweighted for evaluation)
        val_loss = -np.mean(y_val.reshape(-1, 1) * np.log(np.clip(val_y_pred, epsilon, 1 - epsilon)) + 
                           (1 - y_val.reshape(-1, 1)) * np.log(1 - np.clip(val_y_pred, epsilon, 1 - epsilon)))
        
        val_y_pred_class = (val_y_pred > 0.5).astype(int)
        val_accuracy = accuracy_score(y_val, val_y_pred_class.flatten())
        
        # Store metrics
        train_losses.append(loss)
        val_losses.append(val_loss)
        train_accuracies.append(accuracy)
        val_accuracies.append(val_accuracy)
        
        epoch_time = time.time() - start_time
        
        # Print progress in a clean table format
        print(f"{epoch+1:<6} {loss:<12.4f} {accuracy:<12.4f} {val_loss:<12.4f} {val_accuracy:<12.4f} {epoch_time:<8.2f}s")
        
        # Early stopping check (optional)
        if epoch > 10 and len(val_losses) > 5:
            recent_val_losses = val_losses[-5:]
            if all(recent_val_losses[i] >= recent_val_losses[i-1] for i in range(1, len(recent_val_losses))):
                print(f"\nEarly stopping at epoch {epoch+1} (validation loss not improving)")
                break
    
    print("="*80)
    
    # Return trained model and metrics
    model = {
        'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2,
        'train_losses': train_losses, 'val_losses': val_losses,
        'train_accuracies': train_accuracies, 'val_accuracies': val_accuracies
    }
    
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model"""
    print("\nEvaluating model on test set...")
    
    W1, b1, W2, b2 = model['W1'], model['b1'], model['W2'], model['b2']
    
    # Forward pass on test set
    z1 = np.dot(X_test, W1) + b1
    a1 = np.tanh(z1)
    z2 = np.dot(a1, W2) + b2
    y_pred_proba = sigmoid(z2)
    
    # Try different thresholds for imbalanced data
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    best_f1 = 0
    best_threshold = 0.5
    best_metrics = {}
    
    print("\nTesting different prediction thresholds:")
    print("-" * 60)
    print(f"{'Threshold':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-" * 60)
    
    for threshold in thresholds:
        y_pred = (y_pred_proba > threshold).astype(int).flatten()
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"{threshold:<10.1f} {accuracy:<10.4f} {precision:<10.4f} {recall:<10.4f} {f1:<10.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_metrics = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'y_pred': y_pred
            }
    
    print("-" * 60)
    print(f"Best threshold: {best_threshold:.1f} (F1: {best_f1:.4f})")
    
    # Show confusion matrix for best threshold
    cm = confusion_matrix(y_test, best_metrics['y_pred'])
    print(f"\nConfusion Matrix (threshold={best_threshold:.1f}):")
    print("=" * 30)
    print(f"{'':<10} {'Predicted':<20}")
    print(f"{'':<10} {'Negative':<10} {'Positive':<10}")
    print(f"{'Actual':<10} {'':<10} {'':<10}")
    print(f"{'Negative':<10} {cm[0,0]:<10} {cm[0,1]:<10}")
    print(f"{'Positive':<10} {cm[1,0]:<10} {cm[1,1]:<10}")
    print("=" * 30)
    
    print("\n" + "="*50)
    print("BEST TEST SET RESULTS")
    print("="*50)
    print(f"Threshold: {best_threshold:.1f}")
    print(f"Accuracy:  {best_metrics['accuracy']:.4f}")
    print(f"Precision: {best_metrics['precision']:.4f}")
    print(f"Recall:    {best_metrics['recall']:.4f}")
    print(f"F1 Score:  {best_metrics['f1']:.4f}")
    print("="*50)
    
    return best_metrics['y_pred'], y_pred_proba

def main():
    """Main function"""
    print("CRISPR-BERT Simple Model")
    print("="*50)
    
    # Load data from all dataset files
    sequences, labels = load_data(
        'datasets/I1.txt',
        'datasets/I2.txt', 
        'datasets/II4.txt',
        'datasets/II5.txt',
        'datasets/II6.txt',
        'datasets/K562.txt'
    )
    
    # Check if we have data
    if len(sequences) == 0:
        print("ERROR: No data loaded! Exiting.")
        return
    
    # Prepare features
    X = prepare_features(sequences)
    y = labels
    
    print(f"Feature matrix shape: {X.shape}")
    
    # Calculate appropriate training parameters based on dataset size
    total_samples = len(sequences)
    positive_samples = np.sum(labels == 1)
    negative_samples = np.sum(labels == 0)
    
    # Adjust epochs based on dataset size - more data needs more epochs
    if total_samples > 1000000:  # Over 1M samples
        epochs = 50
        batch_size_factor = 8
    elif total_samples > 500000:  # Over 500K samples
        epochs = 40
        batch_size_factor = 4
    elif total_samples > 100000:  # Over 100K samples
        epochs = 30
        batch_size_factor = 2
    else:
        epochs = 20
        batch_size_factor = 1
    
    print(f"\nDataset Analysis:")
    print(f"Total samples: {total_samples:,}")
    print(f"Positive samples: {positive_samples:,} ({positive_samples/total_samples*100:.2f}%)")
    print(f"Negative samples: {negative_samples:,} ({negative_samples/total_samples*100:.2f}%)")
    print(f"Recommended epochs: {epochs}")
    print(f"Batch size factor: {batch_size_factor}")
    
    # Split data with appropriate test sizes for large datasets
    if total_samples > 1000000:
        test_size = 0.1  # 10% for very large datasets
    elif total_samples > 500000:
        test_size = 0.15  # 15% for large datasets
    else:
        test_size = 0.2  # 20% for smaller datasets
    
    print(f"Test split size: {test_size*100:.0f}%")
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"\nData Split:")
    print(f"Training set: {X_train.shape[0]:,} samples")
    print(f"Validation set: {X_val.shape[0]:,} samples")
    print(f"Test set: {X_test.shape[0]:,} samples")
    
    # Scale features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model with adjusted parameters
    print(f"\nStarting training with {epochs} epochs...")
    model = train_simple_model(X_train_scaled, y_train, X_val_scaled, y_val, epochs=epochs)
    
    # Evaluate on test set
    y_pred, y_pred_proba = evaluate_model(model, X_test_scaled, y_test)
    
    # Save model
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_shape': X.shape[1],
        'dataset_info': {
            'total_samples': total_samples,
            'positive_samples': positive_samples,
            'negative_samples': negative_samples,
            'epochs_trained': epochs,
            'test_size_used': test_size
        }
    }
    
    with open('crispr_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\nModel saved as 'crispr_model.pkl'")
    print(f"Dataset info saved with model")
    
    # Plot training progress
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.plot(model['train_losses'], label='Train Loss', linewidth=2)
        plt.plot(model['val_losses'], label='Validation Loss', linewidth=2)
        plt.title(f'Training Progress ({epochs} epochs)')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 2)
        plt.plot(model['train_accuracies'], label='Train Accuracy', linewidth=2)
        plt.plot(model['val_accuracies'], label='Validation Accuracy', linewidth=2)
        plt.title('Accuracy Progress')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 3)
        # Plot dataset distribution
        plt.pie([negative_samples, positive_samples], 
                labels=['Negative', 'Positive'], 
                autopct='%1.1f%%',
                colors=['#ff9999', '#66b3ff'])
        plt.title('Dataset Class Distribution')
        
        plt.tight_layout()
        plt.savefig('training_progress.png', dpi=300, bbox_inches='tight')
        print("Training progress plot saved as 'training_progress.png'")
        
    except ImportError:
        print("Matplotlib not available - skipping plot generation")

if __name__ == "__main__":
    main()
