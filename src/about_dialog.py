from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QTabWidget, QWidget,
                           QLabel, QTextEdit, QScrollArea)
from PyQt5.QtCore import Qt
from PyQt5.QtChart import QChart, QChartView, QLineSeries, QValueAxis
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
import numpy as np
import json
import os

class AboutModelDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About this Model")
        self.setGeometry(100, 100, 800, 600)
        
        # Create tab widget
        self.tab_widget = QTabWidget()
        
        # Create tabs
        self.overview_tab = QWidget()
        self.performance_tab = QWidget()
        self.architecture_tab = QWidget()
        
        self.setup_overview_tab()
        self.setup_performance_tab()
        self.setup_architecture_tab()
        
        # Add tabs
        self.tab_widget.addTab(self.overview_tab, "Overview")
        self.tab_widget.addTab(self.performance_tab, "Performance")
        self.tab_widget.addTab(self.architecture_tab, "Architecture")
        
        # Set layout
        layout = QVBoxLayout()
        layout.addWidget(self.tab_widget)
        self.setLayout(layout)
    
    def setup_overview_tab(self):
        layout = QVBoxLayout()
        
        # Model description
        desc = """<h2>Speech Emotion Recognition Model</h2>
        <p>This model is designed to recognize emotions from speech audio using LSTM neural networks 
        and MFCC (Mel-frequency cepstral coefficients) features.</p>
        
        <h3>Features:</h3>
        <ul>
            <li>7 emotion classes: Angry, Disgust, Fear, Happy, Pleasant Surprise, Sad, Neutral</li>
            <li>MFCC-based audio feature extraction</li>
            <li>Real-time processing capability</li>
            <li>~99% accuracy on test set</li>
        </ul>
        
        <h3>Dataset:</h3>
        <p>Trained on the TESS (Toronto Emotional Speech Set) dataset, which contains:
        <ul>
            <li>2800 audio files</li>
            <li>2 actresses (young and old)</li>
            <li>7 emotions</li>
            <li>200 target words</li>
        </ul>
        </p>"""
        
        overview = QLabel(desc)
        overview.setWordWrap(True)
        overview.setOpenExternalLinks(True)
        layout.addWidget(overview)
        layout.addStretch()
        self.overview_tab.setLayout(layout)
    
    def setup_performance_tab(self):
        layout = QVBoxLayout()
        
        # Load confusion matrix and training history if available
        cm_canvas = self.load_confusion_matrix()
        if cm_canvas:
            layout.addWidget(QLabel("<h3>Confusion Matrix</h3>"))
            layout.addWidget(cm_canvas)
        
        # Add training history plot if available
        history_canvas = self.load_training_history()
        if history_canvas:
            layout.addWidget(QLabel("<h3>Classification Report</h3>"))
            layout.addWidget(history_canvas)
        
        layout.addStretch()
        
        # Put everything in a scroll area
        scroll = QScrollArea()
        container = QWidget()
        container.setLayout(layout)
        scroll.setWidget(container)
        scroll.setWidgetResizable(True)
        
        # Main layout
        main_layout = QVBoxLayout()
        main_layout.addWidget(scroll)
        self.performance_tab.setLayout(main_layout)
    
    def setup_architecture_tab(self):
        layout = QVBoxLayout()
        
        # Model architecture description
        arch_text = """<h3>Model Architecture</h3>
        <pre>
Input Layer
    Shape: (173, 40) - 173 time steps, 40 MFCC features
    
LSTM Layer 1
    Units: 128
    Return Sequences: True
    
Dropout Layer 1
    Rate: 0.2
    
LSTM Layer 2
    Units: 64
    Return Sequences: False
    
Dropout Layer 2
    Rate: 0.2
    
Dense Layer 1
    Units: 32
    Activation: ReLU
    
Output Layer
    Units: 7 (one per emotion)
    Activation: Softmax
        </pre>
        
        <h3>Training Parameters</h3>
        <ul>
            <li>Optimizer: Adam</li>
            <li>Loss: Sparse Categorical Crossentropy</li>
            <li>Batch Size: 32</li>
            <li>Epochs: 40</li>
            <li>Early Stopping: Yes (patience=8)</li>
            <li>Learning Rate Reduction: Yes (factor=0.5, patience=3)</li>
        </ul>
        
        <h3>Feature Extraction</h3>
        <ul>
            <li>Sample Rate: 16kHz</li>
            <li>MFCC Features: 40</li>
            <li>Fixed Length: 173 frames</li>
            <li>Normalization: Per-sample mean/std</li>
        </ul>"""
        
        arch_label = QLabel(arch_text)
        arch_label.setTextFormat(Qt.RichText)
        
        # Put in scroll area
        scroll = QScrollArea()
        scroll.setWidget(arch_label)
        scroll.setWidgetResizable(True)
        
        layout.addWidget(scroll)
        self.architecture_tab.setLayout(layout)
    
    def load_confusion_matrix(self):
        if os.path.exists('models/confusion_matrix.png'):
            fig = plt.figure(figsize=(8, 6))
            img = plt.imread('models/confusion_matrix.png')
            plt.imshow(img)
            plt.axis('off')
            canvas = FigureCanvasQTAgg(fig)
            return canvas
        return None
    
    def load_training_history(self):
        if os.path.exists('models/training_history.png'):
            fig = plt.figure(figsize=(8, 6))
            img = plt.imread('models/training_history.png')
            plt.imshow(img)
            plt.axis('off')
            canvas = FigureCanvasQTAgg(fig)
            return canvas
        return None
    
    