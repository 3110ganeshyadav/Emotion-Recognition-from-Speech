"""VoiceSense AI — an educational audio classification demo."""
from functools import lru_cache
from pathlib import Path
from io import BytesIO
import numpy as np
import soundfile as sf
import librosa
from flask import Flask, render_template, jsonify, request

ROOT=Path(__file__).resolve().parent
app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=10*1024*1024
# LabelEncoder sorts the original RAVDESS label names alphabetically.
LABELS=["angry","calm","disgust","fearful","happy","neutral","sad","surprised"]

@lru_cache(maxsize=1)
def get_model():
    from tensorflow import keras
    model=keras.models.load_model(ROOT/"emotion_recognition_model.keras",compile=False)
    if tuple(model.input_shape[1:])!=(130,40) or model.output_shape[-1]!=len(LABELS):
        raise RuntimeError("Unexpected model schema")
    return model

def extract_mfcc(source):
    with sf.SoundFile(source) as f:
        if f.format not in ("WAV","WAVEX","FLAC","OGG"):
            raise ValueError("Choose a WAV, FLAC or Ogg audio file.")
        if f.samplerate<8000 or f.samplerate>96000 or f.channels>2 or len(f)/f.samplerate<1.0:
            raise ValueError("Use mono/stereo speech audio at least one second long (8–96 kHz).")
        # Match notebook: 0.5 s offset, 3 s duration, mono, resample to 22,050 Hz.
        f.seek(int(f.samplerate*0.5))
        audio=f.read(int(f.samplerate*3),dtype="float32",always_2d=True).mean(axis=1)
        sr=f.samplerate
    if not audio.size or not np.all(np.isfinite(audio)) or np.sqrt(np.mean(audio**2))<1e-4:
        raise ValueError("No audible speech detected in the analyzed segment.")
    if sr!=22050:
        audio=librosa.resample(audio,orig_sr=sr,target_sr=22050)
    mfcc=librosa.feature.mfcc(y=audio,sr=22050,n_mfcc=40)
    mfcc=np.pad(mfcc,((0,0),(0,max(0,130-mfcc.shape[1]))))[:,:130]
    return mfcc.T.astype(np.float32)[None,...]

@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="The uploaded request is too large."), 413

@app.get("/")
def index():
    return render_template("index.html", name="VoiceSense AI", theme="speech", symbol="≋", category="Audio intelligence / RAVDESS", heading="Explore patterns in vocal expression", description="Record or upload a short speech clip to see which of eight acted-expression categories the experimental model prefers.", architecture="CNN + LSTM", dataset="RAVDESS · 40 MFCCs", notice="This is a demonstration of acted-speech classification, not a reliable measure of a person's feelings, mental state or intent. Only record yourself or consenting speakers.", input_title="Speech recording", input_subtitle="Record in your browser or upload a short audio file.", result_title="Expression classification", result_subtitle="Eight model scores; do not interpret these as actual emotions.", empty_text="Choose a speech clip, then analyze it.", model_summary="MFCC extraction and original CNN-LSTM architecture with the original label ordering.", metrics=[("8","Expression classes"),("40","MFCC coefficients"),("130","Time frames")], model_note="The repository README reports 66.32% test accuracy; the saved notebook output reports 71.53%. Neither figure has been independently reproduced against the saved model here. Evaluation also reused the test split for validation. Real-world speech, languages and microphones may behave differently.")

@app.post("/predict")
def predict():
    f=request.files.get("audio")
    if not f:return jsonify(error="Record or upload audio first."),400
    try:
        features=extract_mfcc(f.stream)
    except (ValueError, OSError, RuntimeError) as exc:
        return jsonify(error=str(exc) if isinstance(exc, ValueError) else "Unable to read this audio file. Try PCM WAV."),400
    try:
        probs=np.asarray(get_model().predict(features,verbose=0))[0]
        return jsonify(label=LABELS[int(np.argmax(probs))], scores=[{"label":label,"value":float(score)} for label,score in zip(LABELS,probs)])
    except Exception:
        app.logger.exception("Model inference failed")
        return jsonify(error="Model unavailable. Check the original Keras file and dependencies."),503

if __name__=="__main__":
    app.run(host="127.0.0.1",port=8003,debug=False)
