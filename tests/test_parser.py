"""CPU-only checks using a mocked vLLM backend; no real inference."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image


class FakeLLM:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
    def get_tokenizer(self):
        return self
    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return "prompt"
    def generate(self, inputs, params):
        self.inputs = inputs
        return [SimpleNamespace(outputs=[SimpleNamespace(text='Text\n\n<img src="images/bbox_0_0_500_500.jpg" />')]) for _ in inputs]


with patch.dict(sys.modules, {"vllm": SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kwargs: kwargs)}):
    from mu_ocr import MuOCRParser, save_renderable_markdown_with_visual_regions


class TestParser(unittest.TestCase):
    def test_defaults_and_filter(self):
        parser = MuOCRParser()
        self.assertEqual(parser.model.kwargs["model"], "AndyLiuys/Mu-OCR")
        self.assertEqual(parser.sampling_params, {"max_tokens": 16384, "temperature": 0.0})
        image = Image.new("RGB", (100, 100))
        self.assertEqual(parser.parse([image, image]), ["Text", "Text"])
        self.assertEqual(parser.model.inputs[0]["mm_processor_kwargs"]["images_kwargs"], {"min_pixels": 448**2, "max_pixels": 2880**2})
        text = parser.parse([image], filter_imgtags=False)[0]
        self.assertIn("bbox_0_0_500_500", text)
        with tempfile.TemporaryDirectory() as d:
            save_renderable_markdown_with_visual_regions(text, image, d)
            self.assertEqual((Path(d)/"output.md").read_text(), text)
            with Image.open(Path(d)/"images/bbox_0_0_500_500.jpg") as crop:
                self.assertEqual(crop.size, (50, 50))
    def test_repeat_cleaning(self):
        parser = MuOCRParser()
        self.assertEqual(parser._clean_truncated_repeats("short"), "short")
        self.assertEqual(parser._clean_truncated_repeats("ab" * 5000), "ab")

if __name__ == "__main__":
    unittest.main()
