# VoiceSense AI · Speech Expression Recognition

**Ganesh Yadav — CodeAlpha Machine Learning Internship**

An educational browser application using the original CNN-LSTM model trained on acted RAVDESS speech. It classifies audio into eight dataset expression categories. The original Keras model and training notebook are unchanged.

## Features

- Microphone capture in the browser, up to ten seconds, with PCM WAV encoding
- WAV, FLAC or Ogg file upload, audio playback and waveform preview where the browser supports decoding
- Original MFCC feature extraction, model classification and eight score bars
- Clear input validation, model limitations and responsive workspace
- No external inference API or API key; input stays within the local application and is not saved to disk

## Run locally

Use Python 3.11 or 3.12. From the repository root:
```bash
python -m venv .venv
```
Activate: Windows PowerShell `.venv\Scripts\Activate.ps1`; Windows CMD `.venv\Scripts\activate.bat`; macOS/Linux `source .venv/bin/activate`.

```bash
python -m pip install -r requirements-app.txt
python app.py
```
Open **http://127.0.0.1:8003** and allow microphone access when prompted. Microphone access requires localhost or HTTPS. Recording is optional; upload a WAV file instead. Choose a clear clip around four seconds long. Only use recordings of yourself or consenting speakers.

## Reproducible inference schema

- Dataset: RAVDESS speech, 1,440 recordings, 24 actors.
- Read 3 seconds after a 0.5-second offset. Convert to mono and resample to 22,050 Hz.
- Extract 40 MFCCs, pad/truncate to 130 time frames and transpose to input shape (1,130,40).
- Original CNN-LSTM output labels are ordered by scikit-learn LabelEncoder: angry, calm, disgust, fearful, happy, neutral, sad, surprised.
- Original README listed 66.32% test accuracy (loss 1.0907); the saved notebook output instead reports 71.53% (loss 0.9786). These historical results disagree, and neither has been independently reproduced against the saved model here. The notebook also uses the test split during validation.
- Acted RAVDESS speech is not the same as ordinary, spontaneous speech. This model cannot infer someone's true emotions, mental state or intent. Do not use it in employment, education, healthcare or consequential decisions. Scores are model category scores only.

## Project files

- `app.py`: Flask endpoints and original feature extraction, model inference.
- `templates/`, `static/`: recording, upload, playback, waveform and result UI.
- `emotion_recognition_model.keras`: original trained model.
- `Emotion_Recognition_from_Speech.ipynb`: original project notebook.
- `requirements-app.txt`: TensorFlow 2.20, librosa 0.11 and audio dependencies.
- `tests/test_app.py`: MFCC shape, silence rejection, actual model inference with a synthetic waveform (pipeline test, not emotion accuracy).

Run tests:
```bash
python -m unittest discover -s tests -v
```

Future research: split by actor rather than clip, use a separate validation set and evaluate on consented independent data. Do not present speech expression recognition as psychological assessment.

Original project: Ganesh Yadav | CodeAlpha Machine Learning Internship.
