"""
Tests for prediction module.
"""
import json

import pandas as pd
import pytest

from src.predict import predict_batch, predict_from_file, predict_single


class TestPredictSingle:
    """Test single prediction function."""

    def test_predict_single_returns_dict(self, classifier):
        """Test that predict_single returns a dictionary."""
        text = "测试消息"
        result = predict_single(classifier, text)

        assert isinstance(result, dict)
        assert "text" in result
        assert "label" in result
        assert "label_id" in result
        assert "confidence" in result

    def test_predict_single_content(self, classifier):
        """Test predict_single result content."""
        text = "测试消息"
        result = predict_single(classifier, text)

        assert result["text"] == text
        assert result["label"] in ["ham", "spam"]
        assert result["label_id"] in [0, 1]
        assert isinstance(result["confidence"], float)
        assert 0 <= result["confidence"] <= 1


class TestPredictBatch:
    """Test batch prediction function."""

    def test_predict_batch_returns_list(self, classifier):
        """Test that predict_batch returns a list."""
        texts = ["消息1", "消息2"]
        results = predict_batch(classifier, texts)

        assert isinstance(results, list)
        assert len(results) == len(texts)

    def test_predict_batch_result_format(self, classifier):
        """Test predict_batch result format."""
        texts = ["消息1", "消息2", "消息3"]
        results = predict_batch(classifier, texts)

        for i, result in enumerate(results):
            assert result["text"] == texts[i]
            assert "label" in result
            assert "confidence" in result


class TestPredictFromFile:
    """Test prediction from file."""

    def test_predict_from_csv(self, classifier, temp_dir):
        """Test prediction from CSV file."""
        df = pd.DataFrame({
            "text": ["测试1", "测试2", "测试3"],
            "label": [0, 1, 0],
        })
        input_path = temp_dir / "input.csv"
        df.to_csv(input_path, index=False)

        results = predict_from_file(classifier, input_path)

        assert len(results) == 3
        assert all("label" in r for r in results)

    def test_predict_from_json(self, classifier, temp_dir):
        """Test prediction from JSON file."""
        data = [
            {"text": "测试1"},
            {"text": "测试2"},
        ]
        input_path = temp_dir / "input.json"
        with open(input_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

        results = predict_from_file(classifier, input_path)

        assert len(results) == 2

    def test_predict_from_file_with_output(self, classifier, temp_dir):
        """Test prediction with output file."""
        df = pd.DataFrame({
            "text": ["测试1", "测试2"],
            "label": [0, 1],
        })
        input_path = temp_dir / "input.csv"
        output_path = temp_dir / "output.csv"
        df.to_csv(input_path, index=False)

        predict_from_file(classifier, input_path, output_path)

        assert output_path.exists()
        output_df = pd.read_csv(output_path)
        assert len(output_df) == 2

    def test_predict_from_unsupported_format(self, classifier, temp_dir):
        """Test prediction from unsupported file format."""
        input_path = temp_dir / "input.txt"
        input_path.write_text("test")

        with pytest.raises(ValueError):
            predict_from_file(classifier, input_path)
