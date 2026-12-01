"""Skin-disease image classification with a Keras CNN.

Both the Keras model and the image preprocessor can be injected and are loaded
lazily, so importing this module (and testing the class) never needs TensorFlow.
"""

from __future__ import annotations

DEFAULT_MODEL_PATH = "skin_model.h5"
IMAGE_SIZE = (224, 224)


class SkinAnalyzer:
    """Predict the class index and confidence for a skin image."""

    def __init__(self, model=None, model_path: str = DEFAULT_MODEL_PATH, preprocessor=None):
        self._model = model
        self.model_path = model_path
        self._preprocessor = preprocessor

    def _load_model(self):
        if self._model is None:
            import tensorflow as tf

            self._model = tf.keras.models.load_model(self.model_path)
        return self._model

    def preprocess(self, img_path):
        """Return a normalised ``(1, 224, 224, 3)`` image array."""
        if self._preprocessor is not None:
            return self._preprocessor(img_path)

        import numpy as np
        from tensorflow.keras.preprocessing import image

        img = image.load_img(img_path, target_size=IMAGE_SIZE)
        x = image.img_to_array(img)
        return np.expand_dims(x, axis=0) / 255.0

    def predict(self, img_path):
        """Return ``(class_index, confidence)``."""
        x = self.preprocess(img_path)
        pred = self._load_model().predict(x)
        return int(pred.argmax()), float(pred.max())
