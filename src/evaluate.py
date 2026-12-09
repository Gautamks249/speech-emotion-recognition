import os
import numpy as np
from model import EmotionRecognizer
from train import load_tess_dataset
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def evaluate_model():
    # Load the trained model
    recognizer = EmotionRecognizer(model_path='models/emotion_model.keras')
    
    # Load test data
    print("Loading test samples from TESS dataset...")
    data_path = 'data/TESS'
    X, y = load_tess_dataset(data_path)
    
    # Use 20% of data for testing
    test_size = int(len(X) * 0.2)
    np.random.seed(42)  # for reproducibility
    indices = np.random.permutation(len(X))
    test_indices = indices[:test_size]
    
    X_test = X[test_indices]
    y_test = y[test_indices]
    
    # Convert labels to encoded form using the explicit mapping
    y_test_enc = np.array([recognizer.label_to_index[label] for label in y_test])
    
    # Get predictions
    print("Running predictions on test set...")
    y_pred_enc = recognizer.model.predict(X_test)
    y_pred = [recognizer.index_to_label[i] for i in np.argmax(y_pred_enc, axis=1)]
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=recognizer.emotions,
                yticklabels=recognizer.emotions)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    
    # Save the plot
    os.makedirs('models', exist_ok=True)
    plt.savefig('models/confusion_matrix.png')
    print("\nConfusion matrix has been saved to 'models/confusion_matrix.png'")
    
    # Calculate and print accuracy
    accuracy = np.mean(y_test == y_pred)
    print(f"\nOverall Accuracy: {accuracy:.4f}")
    
    return accuracy

if __name__ == '__main__':
    evaluate_model()