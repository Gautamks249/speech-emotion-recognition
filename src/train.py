import os
import numpy as np
from model import EmotionRecognizer, MAX_PAD_LEN
from sklearn.model_selection import train_test_split


def map_filename_to_emotion(filename, parent_dir=''):
    """Map a TESS filename or containing directory to one of the 7 emotions.

    This function handles variants found in TESS dataset folders such as
    'Pleasant_surprise', 'pleasant_surprised', 'OAF_angry', 'YAF_happy', etc.
    """
    fname = (filename or "").lower()
    parent = (parent_dir or "").lower()

    # Priority: check parent directory tokens first (folder names carry emotion)
    if 'angry' in parent or 'angry' in fname:
        return 'angry'
    if 'disgust' in parent or 'disgust' in fname:
        return 'disgust'
    if 'fear' in parent or 'fear' in fname:
        return 'fear'
    if 'happy' in parent or 'happy' in fname:
        return 'happy'
    # TESS uses 'pleasant' or 'ps' variants for surprise
    if 'pleasant' in parent or 'pleasant' in fname or 'surprise' in parent or 'surprise' in fname or 'ps' in fname:
        return 'pleasant_surprise'
    if 'sad' in parent or 'sad' in fname:
        return 'sad'
    if 'neutral' in parent or 'neutral' in fname:
        return 'neutral'
    return None


def load_tess_dataset(data_path):
    features = []
    labels = []
    recognizer = EmotionRecognizer()

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"TESS dataset not found at {data_path}. Please download and extract it there.")

    # Walk through the dataset directory
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if not file.lower().endswith('.wav'):
                continue
            file_path = os.path.join(root, file)
            emotion = map_filename_to_emotion(file, parent_dir=os.path.basename(root))
            if emotion is None:
                # Skip files that don't match expected patterns
                continue
            # extract feature (1, MAX_PAD_LEN, N_MFCC) -> take [0]
            try:
                feature = recognizer.extract_features(file_path)
                features.append(feature[0])
                labels.append(emotion)
            except Exception as e:
                print(f"Warning: failed to process {file_path}: {e}")

    if len(features) == 0:
        raise RuntimeError("No audio files were processed. Check the dataset path and filenames.")

    return np.array(features), np.array(labels)


def main():
    data_path = 'data/TESS'
    print("Loading and processing TESS dataset...")
    X, y = load_tess_dataset(data_path)

    # Shuffle & split into train/test (stratified)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Further split train into train/val for stable validation
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

    print("Class distribution (train):")
    unique, counts = np.unique(y_tr, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  {u}: {c}")

    # Create recognizer and prepare encoded labels
    recognizer = EmotionRecognizer(model_path='models/emotion_model.keras')
    y_tr_enc = np.array([recognizer.label_to_index[label] for label in y_tr])
    y_val_enc = np.array([recognizer.label_to_index[label] for label in y_val])
    y_test_enc = np.array([recognizer.label_to_index[label] for label in y_test])

    X_tr = np.array(X_tr, dtype=np.float32)
    X_val = np.array(X_val, dtype=np.float32)
    X_test = np.array(X_test, dtype=np.float32)

    # Compute class weights to mitigate imbalance
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_tr)
    class_weights_values = compute_class_weight('balanced', classes=classes, y=y_tr)
    class_weight = {recognizer.label_to_index[c]: w for c, w in zip(classes, class_weights_values)}
    print(f"Using class_weight: {class_weight}")

    # Callbacks
    from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
    os.makedirs('models', exist_ok=True)
    checkpoint_cb = ModelCheckpoint('models/best_model.keras', monitor='val_loss', save_best_only=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
    early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)

    print(f"Training on {len(X_tr)} samples, validating on {len(X_val)} samples...")
    history = recognizer.model.fit(
        X_tr, y_tr_enc,
        epochs=40,
        batch_size=32,
        validation_data=(X_val, y_val_enc),
        class_weight=class_weight,
        callbacks=[checkpoint_cb, reduce_lr, early_stop]
    )

    # Final evaluation on test set
    loss, acc = recognizer.model.evaluate(X_test, y_test_enc, verbose=1)
    print(f"Test loss: {loss:.4f}, Test accuracy: {acc:.4f}")

    # Save final model and label mapping
    recognizer.model.save('models/emotion_model.keras')
    import json
    os.makedirs('models', exist_ok=True)
    labels_path = os.path.join('models', 'labels.json')
    with open(labels_path, 'w') as f:
        json.dump(recognizer.emotions, f)

    print("Training complete! Model saved to models/emotion_model.keras and labels.json")


if __name__ == '__main__':
    main()