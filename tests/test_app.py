import unittest
from io import BytesIO
import numpy as np
import soundfile as sf
from app import app, extract_mfcc, LABELS

def clip(silent=False):
    t=np.arange(4*22050)/22050
    waveform=np.zeros_like(t) if silent else .2*np.sin(2*np.pi*220*t)
    b=BytesIO();sf.write(b,waveform,22050,format="WAV");b.seek(0);return b

class TestVoice(unittest.TestCase):
    def setUp(self):self.client=app.test_client()
    def test_page(self):self.assertEqual(self.client.get("/").status_code,200)
    def test_feature_shape(self):self.assertEqual(extract_mfcc(clip()).shape,(1,130,40))
    def test_original_model_pipeline(self):
        # Synthetic tone verifies signal processing and actual saved-model inference;
        # not an emotion-recognition accuracy test.
        r=self.client.post("/predict",data={"audio":(clip(),"signal.wav")})
        self.assertEqual(r.status_code,200,r.json)
        self.assertEqual([x["label"] for x in r.json["scores"]],LABELS)
        self.assertAlmostEqual(sum(s["value"] for s in r.json["scores"]),1.0,places=5)
    def test_silence(self):
        r=self.client.post("/predict",data={"audio":(clip(True),"silence.wav")})
        self.assertEqual(r.status_code,400)
