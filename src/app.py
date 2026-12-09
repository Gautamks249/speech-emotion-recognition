import sys
import os
import numpy as np
import traceback
import time
import glob

# Import the model first (it imports TensorFlow). TensorFlow can fail to load if other
# libraries (Qt, sounddevice) have already loaded conflicting native DLLs. Importing
# the model early reduces the chance of a DLL-load conflict.
MODEL_IMPORT_ERROR = None
EmotionRecognizer = None
try:
    from model import EmotionRecognizer
except Exception as _e:
    MODEL_IMPORT_ERROR = _e

from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QLabel, 
                           QVBoxLayout, QHBoxLayout, QWidget, QFileDialog,
                           QProgressBar, QMessageBox, QMenuBar, QMenu, QFrame,
                           QScrollArea)
from PyQt5.QtCore import Qt, QTimer, pyqtSlot, QUrl
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
from PyQt5.QtChart import QChart, QChartView, QBarSet, QBarSeries, QValueAxis, QBarCategoryAxis
from PyQt5.QtGui import QPainter
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
import librosa
import librosa.display
import sounddevice as sd
import wavio
from about_dialog import AboutModelDialog

class EmotionRecognitionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Speech Emotion Recognition")
        self.setGeometry(100, 100, 1000, 800)
        
        # Initialize the emotion recognizer (if import succeeded)
        if MODEL_IMPORT_ERROR is not None:
            # Keep recognizer None and show the error to the user in the UI
            self.emotion_recognizer = None
            self.model_error = MODEL_IMPORT_ERROR
        else:
            self.emotion_recognizer = EmotionRecognizer(model_path='models/emotion_model.keras')
            self.model_error = None
        
        # Recording parameters
        self.sample_rate = 16000  # Same as used in training
        self.recording_duration = 5  # seconds
        self.recording = []

        # Track temporary recording files so we can clean them up
        self._temp_files = []
        
        # Audio playback
        self.media_player = QMediaPlayer()
        self.current_audio = None
        
        # Connect media player signals
        self.media_player.stateChanged.connect(self.on_media_state_changed)
        self.media_player.error.connect(self.on_media_error)
        self.media_player.mediaStatusChanged.connect(self.on_media_status_changed)
        
        # Create menu bar
        self.create_menu_bar()
        
        self.init_ui()
    
    def create_menu_bar(self):
        menubar = self.menuBar()
        
        # Help menu
        help_menu = menubar.addMenu('Help')
        about_action = help_menu.addAction('About this Model')
        about_action.triggered.connect(self.show_about_dialog)
    
    def show_about_dialog(self):
        dialog = AboutModelDialog(self)
        dialog.exec_()
    
    def update_audio_controls(self, enable=True):
        """Update the state of audio control buttons."""
        self.play_btn.setEnabled(enable)
        if not enable:
            self.play_btn.setText("Play")
        # If disabled, make sure playback is stopped
        if not enable and self.media_player.state() == QMediaPlayer.PlayingState:
            self.media_player.stop()

    def on_media_state_changed(self, state):
        """Handle media player state changes."""
        if state == QMediaPlayer.PlayingState:
            self.play_btn.setText("Pause")
        else:
            self.play_btn.setText("Play")

    def on_media_error(self, error):
        """Handle media player errors."""
        if error != QMediaPlayer.NoError:
            self.status_label.setText(f"Playback error: {self.media_player.errorString()}")
            self.update_audio_controls(False)

    def on_media_status_changed(self, status):
        """Handle media status changes."""
        if status == QMediaPlayer.EndOfMedia:
            self.media_player.stop()
            self.play_btn.setText("Play")
    
    def create_confidence_chart(self, probabilities):
        # Create chart
        chart = QChart()
        chart.setTitle("Emotion Confidence Scores")
        chart.setAnimationOptions(QChart.SeriesAnimations)
        
        # Create bar set and series
        bar_set = QBarSet("Confidence")
        series = QBarSeries()
        
        # Add values and create categories
        emotions = []
        for emotion, prob in probabilities.items():
            bar_set.append(prob * 100)  # Convert to percentage
            emotions.append(emotion)
        
        series.append(bar_set)
        chart.addSeries(series)
        
        # Create axes
        axis_y = QValueAxis()
        axis_y.setRange(0, 100)
        axis_y.setTitleText("Confidence (%)")
        chart.addAxis(axis_y, Qt.AlignLeft)
        series.attachAxis(axis_y)
        
        axis_x = QBarCategoryAxis()
        axis_x.append(emotions)
        chart.addAxis(axis_x, Qt.AlignBottom)
        series.attachAxis(axis_x)
        
        # Create chart view
        chart_view = QChartView(chart)
        chart_view.setRenderHint(QPainter.Antialiasing)
        chart_view.setMinimumHeight(300)  # Set a minimum height for better visibility
        
        return chart_view
    
    def create_audio_visualizations(self, audio_path):
        # Create figure with subplots and more vertical space between plots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), height_ratios=[1, 1.2])
        plt.subplots_adjust(hspace=0.4)  # Increase space between plots
        
        # Load audio
        y, sr = librosa.load(audio_path)
        
        # Plot waveform
        librosa.display.waveshow(y, sr=sr, ax=ax1)
        ax1.set_title('Waveform')
        
        # Plot spectrogram
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        img = librosa.display.specshow(D, y_axis='linear', x_axis='time', ax=ax2)
        ax2.set_title('Spectrogram')
        plt.colorbar(img, ax=ax2, format="%+2.f dB")
        
        # Ensure proper layout
        fig.set_tight_layout(True)
        
        # Convert to Qt widget and set minimum size
        canvas = FigureCanvasQTAgg(fig)
        canvas.setMinimumHeight(400)  # Set minimum height to prevent overlap
        return canvas
    
    def toggle_playback(self):
        if not self.current_audio:
            return
            
        if self.media_player.state() == QMediaPlayer.PlayingState:
            self.media_player.pause()
        else:
            self.media_player.play()
    
    def init_ui(self):
        # Create central widget and scroll area
        central_widget = QWidget()
        scroll = QScrollArea()
        scroll.setWidget(central_widget)
        scroll.setWidgetResizable(True)
        self.setCentralWidget(scroll)
        
        # Main layout
        layout = QVBoxLayout(central_widget)
        layout.setAlignment(Qt.AlignCenter)

        # Title
        title = QLabel("Speech Emotion Recognition")
        title.setStyleSheet("font-size: 24px; font-weight: bold; margin: 20px;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # Status label
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("font-size: 16px; margin: 10px;")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)

        # Progress bar for recording
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(100)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        # Button container
        button_layout = QHBoxLayout()

        # Record button
        self.record_btn = QPushButton("Record (5s)")
        self.record_btn.setStyleSheet("""
            QPushButton {
                padding: 10px;
                font-size: 16px;
                min-width: 150px;
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        self.record_btn.clicked.connect(self.start_recording)
        button_layout.addWidget(self.record_btn)

        # Upload button
        upload_btn = QPushButton("Upload Audio")
        upload_btn.setStyleSheet("""
            QPushButton {
                padding: 10px;
                font-size: 16px;
                min-width: 150px;
                background-color: #008CBA;
                color: white;
                border: none;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #007399;
            }
        """)
        upload_btn.clicked.connect(self.upload_audio)
        button_layout.addWidget(upload_btn)
        # Keep a reference for enabling/disabling when model import fails
        self.upload_btn = upload_btn

        layout.addLayout(button_layout)

        # Result container - keep a reference to modify later
        self.result_layout = QVBoxLayout()

        # Emotion result label
        self.emotion_label = QLabel("")
        self.emotion_label.setStyleSheet("""
            QLabel {
                font-size: 32px;
                font-weight: bold;
                color: #333;
                margin: 20px;
                padding: 20px;
                background-color: #f0f0f0;
                border-radius: 10px;
            }
        """)
        self.emotion_label.setAlignment(Qt.AlignCenter)
        self.result_layout.addWidget(self.emotion_label)

        # Initialize audio controls
        self.play_btn = QPushButton("Play Audio")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self.toggle_playback)
        self.play_btn.setStyleSheet("""
            QPushButton {
                padding: 8px 16px;
                font-size: 14px;
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
                max-width: 120px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)

        # Audio name label
        self.audio_name_label = QLabel("")
        self.audio_name_label.setStyleSheet("""
            QLabel {
                font-size: 14px;
                color: #666;
                padding: 8px;
            }
        """)

        # Create audio controls container
        audio_controls = QWidget()
        audio_controls_layout = QHBoxLayout()
        audio_controls_layout.addWidget(self.play_btn)
        audio_controls_layout.addWidget(self.audio_name_label)
        audio_controls_layout.addStretch()  # Push controls to the left
        audio_controls.setLayout(audio_controls_layout)
        
        # Add to result layout
        self.result_layout.addWidget(audio_controls)
        
        layout.addLayout(self.result_layout)

        # Add some padding at the bottom
        layout.addStretch()

        # If model failed to import, disable controls and show helpful message
        if self.emotion_recognizer is None:
            self.record_btn.setEnabled(False)
            self.upload_btn.setEnabled(False)
            # Show a concise message in the status label
            err_msg = "Model failed to load. Check terminal for details."
            self.status_label.setText(err_msg)
            # Print full import error to console for debugging
            print("TensorFlow/model import error:")
            traceback.print_exception(type(self.model_error), self.model_error, self.model_error.__traceback__)
    
    def start_recording(self):
        self.status_label.setText("Recording...")
        self.record_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.recording = []
        # Remove old temporary recordings to avoid confusion
        try:
            for f in glob.glob('temp_recording_*.wav'):
                try:
                    os.remove(f)
                except Exception:
                    pass
            # Also remove any tracked temp files
            for f in list(self._temp_files):
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except Exception:
                        pass
            self._temp_files = []
        except Exception:
            pass
        
        # Start recording
        def audio_callback(indata, frames, time, status):
            if status:
                print('Error:', status)
            self.recording.append(indata.copy())
        
        # Start the recording stream
        self.stream = sd.InputStream(samplerate=self.sample_rate, channels=1,
                                   callback=audio_callback)
        self.stream.start()
        
        # Update progress bar
        self.progress_timer = QTimer()
        self.progress_timer.timeout.connect(self.update_progress)
        self.progress_value = 0
        self.progress_timer.start(50)  # Update every 50ms
        
        # Stop recording after duration
        QTimer.singleShot(self.recording_duration * 1000, self.stop_recording)
    
    def update_progress(self):
        self.progress_value += (100 / (self.recording_duration * 1000 / 50))
        self.progress_bar.setValue(int(self.progress_value))
    
    def stop_recording(self):
        self.stream.stop()
        self.stream.close()
        self.progress_timer.stop()
        self.progress_bar.hide()
        self.record_btn.setEnabled(True)
        
        # Save recording
        if self.recording:
            recording_data = np.concatenate(self.recording, axis=0)
            # Use a unique filename for each recording to avoid caching issues
            temp_file = f"temp_recording_{int(time.time() * 1000)}.wav"
            wavio.write(temp_file, recording_data, self.sample_rate, sampwidth=2)

            # Track temp file for later cleanup
            self._temp_files.append(temp_file)

            # Process the recording
            self.process_audio(temp_file)
    
    def upload_audio(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open Audio File", "", "Audio Files (*.wav);;All Files (*.*)"
        )
        
        if file_name:
            self.process_audio(file_name)
    
    def process_audio(self, file_path):
        self.status_label.setText("Processing audio...")
        self.emotion_label.setText("")
        QApplication.processEvents()
        
        # If the model wasn't loaded, show the import error and bail
        if self.emotion_recognizer is None:
            msg = (
                "The model (TensorFlow) failed to load.\n"
                "Common fixes: install the Visual C++ Redistributable, reboot, or use a Python version supported by your TensorFlow wheel.\n"
                "See the console for the full import traceback."
            )
            QMessageBox.critical(self, "Model load error", msg)
            if self.model_error is not None:
                traceback.print_exception(type(self.model_error), self.model_error, self.model_error.__traceback__)
            self.status_label.setText("Ready")
            return

        try:
            # Store current audio path for playback
            self.current_audio = file_path
            
            # Create visualizations
            visualizations = self.create_audio_visualizations(file_path)
            
            # Update audio player
            self.media_player.stop()  # Stop any current playback
            abs_path = os.path.abspath(file_path)
            self.media_player.setMedia(QMediaContent(QUrl.fromLocalFile(abs_path)))
            self.update_audio_controls(True)
            
            # Clear existing visualizations
            for i in reversed(range(self.result_layout.count())): 
                widget = self.result_layout.itemAt(i).widget()
                if isinstance(widget, (FigureCanvasQTAgg, QLabel)) and widget != self.emotion_label:
                    widget.deleteLater()
            
            # Predict emotion and get probabilities
            emotion, _ = self.emotion_recognizer.predict(file_path)
            
            # Show emotion
            self.emotion_label.setText(f"Detected: {emotion}")
            
            # Show visualizations
            self.result_layout.addWidget(visualizations)
            
            # Update audio filename label
            display_name = os.path.basename(file_path)
            if display_name.startswith('temp_recording_'):
                display_name = 'Recorded Audio'
            self.audio_name_label.setText(display_name)
            
            self.status_label.setText("Ready")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error processing audio: {str(e)}")
            self.status_label.setText("Ready")
            self.emotion_label.setText("")

def main():
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    window = EmotionRecognitionApp()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()