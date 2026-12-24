import numpy as np
import onnxruntime as ort
from PIL import Image

CLASS_NAMES = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)

class Classifier:
    def __init__(self, model_path: str):
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def predict(self, img: Image.Image) -> np.ndarray:
        logits = self.sess.run(None, {"input": preprocess(img)})[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()