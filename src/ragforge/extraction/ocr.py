"""Optional text recognition for scanned pages.

``RapidOcrEngine`` needs the extra ``ragforge[ocr]`` (RapidOCR, Apache-2.0). Its wheel
contains the ONNX models, so recognition works offline and nothing is downloaded.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any

from ragforge.extraction.lines import Line
from ragforge.extraction.model import ExtractionFailure

# Lines recognized with less confidence are noise more often than text.
MIN_CONFIDENCE = 0.5


class BaseOcrEngine(ABC):
    """Recognizes the lines of one page image."""

    @abstractmethod
    def recognize(self, image: Any, scale: float) -> tuple[list[Line], list[float]]:
        """Lines in page units (pixels divided by ``scale``) and their confidences."""


class RapidOcrEngine(BaseOcrEngine):
    def __init__(self, threads: int = 4) -> None:
        try:
            from rapidocr import RapidOCR
        except ImportError as exc:
            raise ExtractionFailure(
                "ocr_unavailable", "OCR is enabled but not installed (ragforge[ocr])."
            ) from exc
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        self._engine = RapidOCR(
            params={
                "Global.log_level": "error",
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )

    def recognize(self, image: Any, scale: float) -> tuple[list[Line], list[float]]:
        result: Any = self._engine(image)
        lines, confidences = [], []
        if result.boxes is None or result.txts is None or result.scores is None:
            return [], []
        for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
            if score < MIN_CONFIDENCE or not str(text).strip():
                continue
            xs = [float(point[0]) / scale for point in box]
            ys = [float(point[1]) / scale for point in box]
            height = max(ys) - min(ys)
            lines.append(
                Line(str(text), min(xs), max(xs), min(ys), max(ys), size=round(height * 0.75, 1))
            )
            confidences.append(float(score))
        return lines, confidences


__all__ = ["BaseOcrEngine", "RapidOcrEngine"]
