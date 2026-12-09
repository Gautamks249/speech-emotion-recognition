import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
# Note: we use an explicit label->index mapping instead of sklearn's LabelEncoder

# Fixed parameters for MFCC and padding
SR = 16000
N_MFCC = 40
# Pad or truncate MFCC to this many time-steps (frames)
MAX_PAD_LEN = 173


class EmotionRecognizer:
    """Handles MFCC extraction, model creation/loading, training and prediction.

    Model recognizes seven emotions from the TESS dataset by default.
    """

    def __init__(self, model_path='models/emotion_model.h5'):
        # Store model path early so we can locate the labels file
        self.model_path = model_path

        # Attempt to read the class ordering used during training from models/labels.json
        # This file should contain a JSON array of class names in the same order the
        # model was trained. If it is missing, fall back to a reasonable default.
        labels_file = os.path.join(os.path.dirname(self.model_path), 'labels.json')
        if os.path.exists(labels_file):
            try:
                import json
                with open(labels_file, 'r', encoding='utf-8') as fh:
                    loaded = json.load(fh)
                # Normalize common variations (e.g. 'surprise' -> 'pleasant_surprise')
                self.emotions = [
                    'pleasant_surprise' if e == 'surprise' else e
                    for e in loaded
                ]
            except Exception:
                # If labels.json is malformed, fall back to default ordering below
                self.emotions = ['angry', 'disgust', 'fear', 'happy', 'pleasant_surprise', 'sad', 'neutral']
        else:
            # Default ordering (keeps backward compatibility)
            self.emotions = ['angry', 'disgust', 'fear', 'happy', 'pleasant_surprise', 'sad', 'neutral']

        # Friendly display names for UI (keys must match entries in self.emotions)
        self.display_names = {
            'angry': 'Angry',
            'disgust': 'Disgust',
            'fear': 'Fear',
            'happy': 'Happy',
            'pleasant_surprise': 'Pleasant Surprise',
            'sad': 'Sad',
            'neutral': 'Neutral'
        }
        # Create explicit index mapping that preserves the class order used during training
        # (LabelEncoder sorts labels alphabetically, so we implement our own mapping)
        self.label_to_index = {label: idx for idx, label in enumerate(self.emotions)}
        self.index_to_label = list(self.emotions)

        # Load or create the model
        self.model = self._load_or_create_model()

    def _load_or_create_model(self):
        if os.path.exists(self.model_path):
            try:
                return load_model(self.model_path)
            except Exception:
                # If loading fails, create a fresh model
                return self._create_model()
        else:
            return self._create_model()

    def _create_model(self):
        # Use an explicit Input layer to avoid Keras input-shape warnings
        model = Sequential([
            tf.keras.layers.Input(shape=(MAX_PAD_LEN, N_MFCC)),
            LSTM(128, return_sequences=True),
            Dropout(0.2),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(len(self.emotions), activation='softmax')
        ])
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        return model

    def _pad_truncate(self, mfcc):
        """Pad or truncate MFCC (time_steps x n_mfcc) to MAX_PAD_LEN frames."""
        if mfcc.shape[0] < MAX_PAD_LEN:
            pad_width = MAX_PAD_LEN - mfcc.shape[0]
            mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)), mode='constant')
        else:
            mfcc = mfcc[:MAX_PAD_LEN, :]
        return mfcc

    def extract_features(self, file_path, duration=5):
        """Load audio and return MFCC features shaped (1, MAX_PAD_LEN, N_MFCC)."""
        y, sr = librosa.load(file_path, duration=duration, sr=SR)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        mfcc = mfcc.T  # time x n_mfcc
        mfcc = self._pad_truncate(mfcc)
        # Per-sample (per-file) normalization: mean/std over time for each MFCC coefficient
        eps = 1e-9
        mean = np.mean(mfcc, axis=0, keepdims=True)
        std = np.std(mfcc, axis=0, keepdims=True)
        mfcc = (mfcc - mean) / (std + eps)
        mfcc = np.expand_dims(mfcc, axis=0).astype(np.float32)
        return mfcc

    def train(self, X, y, epochs=50, batch_size=32, validation_split=0.2):
        # Encode labels to integers using the preserved ordering
        y_encoded = np.array([self.label_to_index[label] for label in y], dtype=np.int32)

        # Ensure X is numpy array of correct dtype
        X = np.array(X, dtype=np.float32)

        history = self.model.fit(
            X, y_encoded,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split
        )

        # Save model
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.model.save(self.model_path)
        return history

    def predict(self, file_path):
        features = self.extract_features(file_path)
        prediction = self.model.predict(features)
        probabilities = prediction[0]
        predicted_class = int(np.argmax(probabilities))
        emotion = self.index_to_label[predicted_class]

        # Create a dictionary of emotion probabilities
        emotion_probs = {}
        for emotion_name, prob in zip(self.emotions, probabilities):
            display_name = self.display_names[emotion_name]
            emotion_probs[display_name] = float(prob)

        return self.display_names[emotion], emotion_probs