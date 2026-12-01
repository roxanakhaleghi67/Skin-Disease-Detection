"""Tests for :class:`skin_diagnosis_app.diagnose.SkinAnalyzer` (no TensorFlow)."""

from skin_diagnosis_app.diagnose import SkinAnalyzer


class FakeArray:
    def __init__(self, values):
        self.values = values

    def argmax(self):
        return max(range(len(self.values)), key=self.values.__getitem__)

    def max(self):
        return max(self.values)


class FakeModel:
    def __init__(self, values):
        self.values = values
        self.seen = None

    def predict(self, x):
        self.seen = x
        return FakeArray(self.values)


def test_predict_returns_class_and_confidence():
    model = FakeModel([0.05, 0.9, 0.05])
    analyzer = SkinAnalyzer(model=model, preprocessor=lambda path: "image-array")
    index, confidence = analyzer.predict("lesion.jpg")
    assert index == 1
    assert round(confidence, 2) == 0.9
    assert model.seen == "image-array"


def test_preprocess_uses_injected_preprocessor():
    analyzer = SkinAnalyzer(model=FakeModel([1.0]), preprocessor=lambda path: path.upper())
    assert analyzer.preprocess("lesion.jpg") == "LESION.JPG"


def test_model_and_preprocessor_are_lazy():
    analyzer = SkinAnalyzer()
    assert analyzer._model is None
    assert analyzer._preprocessor is None
