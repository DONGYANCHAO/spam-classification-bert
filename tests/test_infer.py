import pytest

from src.infer import SpamInference


@pytest.fixture
def inferencer():
    return SpamInference()


def test_inference_init():
    infer = SpamInference()
    assert infer.model is not None
    assert infer.tokenizer is not None


def test_predict_single(inferencer):
    text = "This is a normal email message"
    result = inferencer.predict(text)

    assert "text" in result
    assert "prediction" in result
    assert "prediction_label" in result
    assert result["prediction"] in ["spam", "not_spam"]
    assert result["prediction_label"] in [0, 1]


def test_predict_with_proba(inferencer):
    text = "Free money! Click here now!"
    result = inferencer.predict(text, return_proba=True)

    assert "probabilities" in result
    assert "not_spam" in result["probabilities"]
    assert "spam" in result["probabilities"]
    assert 0 <= result["probabilities"]["spam"] <= 1
    assert 0 <= result["probabilities"]["not_spam"] <= 1


def test_predict_batch(inferencer):
    texts = [
        "This is a normal email",
        "Free money! Click here now!",
        "Meeting at 3pm tomorrow",
    ]
    results = inferencer.predict_batch(texts)

    assert len(results) == 3
    for result in results:
        assert "prediction" in result
