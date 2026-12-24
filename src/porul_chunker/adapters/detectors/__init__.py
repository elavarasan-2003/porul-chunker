"""Boundary detector adapters."""

from __future__ import annotations

from porul_chunker.adapters.detectors.heuristic_detector import HeuristicBoundaryDetector
from porul_chunker.adapters.detectors.onnx_detector import OnnxBoundaryDetector

__all__ = ["HeuristicBoundaryDetector", "OnnxBoundaryDetector"]
