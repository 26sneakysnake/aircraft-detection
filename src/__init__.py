"""
Aircraft Detection System
=========================

A comprehensive aircraft detection system using YOLOv8 for real-time
object detection and classification.

Modules:
    - inference: Real-time aircraft detection and inference
    - train: Model training and fine-tuning utilities
"""

__version__ = "1.0.0"
__author__ = "Aircraft Detection Team"

from .inference import AircraftDetector

__all__ = ["AircraftDetector", "__version__"]
