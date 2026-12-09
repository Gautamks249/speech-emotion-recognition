# Speech Emotion Recognition

A desktop application for recognizing emotion in speech. It extracts MFCC audio
features with Librosa and classifies them with a TensorFlow LSTM model. Audio can
be recorded from a microphone or loaded from a WAV file.

## Preview

<p align="center">
  <img src="assets/screenshots/app-ready.png" width="49%" alt="Speech Emotion Recognition app ready for audio input">
  <img src="assets/screenshots/app-result.png" width="49%" alt="App showing a detected emotion with waveform and spectrogram">
</p>

## Features

- Record five seconds of audio from a microphone
- Load and analyze a WAV audio file
- Display a predicted emotion and model information
- Train and evaluate the model using the TESS speech dataset

The model predicts seven classes: angry, disgust, fear, happy, neutral, sad, and
surprise.

## Audio input and supported formats

- **Recording:** Record five seconds from a microphone; the app then analyzes
  the recording.
- **Upload:** WAV files are the supported, reliable format for audio uploads.
- **Other formats:** The file picker also allows selecting other files, but MP3,
  AAC, and other compressed formats are not guaranteed to decode. Support depends
  on the installed audio decoder and playback codecs; the app does not explicitly
  convert these formats. Use WAV for reliable results.

## Requirements

- Python 3.14
- A working microphone and audio input device for recording
- The TESS dataset for training or evaluation

## Setup

From the project root, create and activate a virtual environment.

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies and start the application from the activated
environment:

```bash
python -m pip install -r requirements.txt
python src/app.py
```

Run commands from the project root because model and dataset paths are relative
to that directory.

## Dataset

The TESS audio files are not included in this repository. Obtain the dataset from
a source you are authorized to use, and follow its terms. Extract it so the
emotion folders are under `data/TESS`, for example:

```text
data/
└── TESS/
    ├── OAF_angry/
    ├── OAF_happy/
    └── ...
```

## Training and evaluation

With the dataset in place, run:

```bash
python src/train.py
python src/evaluate.py
```

Training saves the model and label mapping under `models/`. Evaluation reports
metrics and writes a confusion matrix there.

## Project layout

```text
src/           Application, model, training, and evaluation code
models/        Trained model, labels, and evaluation plots
data/TESS/     Locally supplied TESS dataset (not tracked by Git)
requirements.txt
```

Microphone capture and WAV writing use `sounddevice` and `wavio`. FFmpeg is not
needed for recording or WAV input, but may be needed by an audio decoder for
some compressed formats.
