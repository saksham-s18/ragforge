"""Concrete reranking adapters implementing BaseReranker port.

``CrossEncoderReranker`` is imported from its module: loading ONNX Runtime takes seconds and
memory that a process without a cross-encoder should not spend.
"""

from ragforge.adapters.rerankers.deterministic import DeterministicReranker

__all__ = [
    "DeterministicReranker",
]
