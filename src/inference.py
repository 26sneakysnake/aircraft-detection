"""
Aircraft Detection Inference Module
====================================

This module provides the AircraftDetector class for performing
aircraft detection using YOLOv8 models.

Features:
    - Single image and batch inference
    - COCO pretrained model support (class 4 = airplane)
    - Custom trained model support
    - Configurable confidence thresholds
    - Annotated image output with bounding boxes

Example:
    >>> detector = AircraftDetector(use_coco=True)
    >>> results = detector.predict("path/to/image.jpg", conf=0.25)
    >>> annotated_img, detections = results
"""

import logging
from pathlib import Path
from typing import Optional, Union, List, Tuple, Any

import numpy as np
from PIL import Image

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AircraftDetector:
    """
    Aircraft detection using YOLOv8 models.
    
    This class provides a unified interface for detecting aircraft in images
    using either COCO pretrained models (filtering for airplane class) or
    custom trained models.
    
    Attributes:
        model: The loaded YOLO model instance
        use_coco (bool): Whether using COCO pretrained model
        weights_path (str): Path to the model weights
        device (str): Device for inference ('cuda' or 'cpu')
        
    Args:
        weights_path (str, optional): Path to custom model weights.
            If None and use_coco=True, uses yolov8n.pt
        use_coco (bool): If True, uses COCO pretrained model and filters
            for airplane class (class ID 4). Default: True
        device (str, optional): Device for inference. Auto-detected if None.
    """
    
    # COCO airplane class ID
    AIRPLANE_CLASS_ID = 4
    
    def __init__(
        self,
        weights_path: Optional[str] = None,
        use_coco: bool = True,
        device: Optional[str] = None
    ):
        """Initialize the AircraftDetector with specified configuration."""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics is required. Install with: pip install ultralytics"
            )
        
        self.use_coco = use_coco
        self.device = device
        
        # Determine weights path
        if weights_path:
            self.weights_path = weights_path
            if not Path(weights_path).exists():
                raise FileNotFoundError(f"Weights file not found: {weights_path}")
        else:
            # Default to yolov8n for COCO, or expect custom weights
            if use_coco:
                self.weights_path = "yolov8n.pt"  # Will download if not present
            else:
                raise ValueError(
                    "weights_path is required when use_coco=False"
                )
        
        # Load model
        logger.info(f"Loading model from: {self.weights_path}")
        self.model = YOLO(self.weights_path)
        
        # Set device if specified
        if device:
            self.model.to(device)
        
        logger.info(
            f"AircraftDetector initialized - "
            f"COCO mode: {use_coco}, Device: {device or 'auto'}"
        )
    
    def predict(
        self,
        image_path: str,
        conf: float = 0.25,
        save_path: Optional[str] = None,
        iou_threshold: float = 0.45,
        max_det: int = 100
    ) -> Tuple[np.ndarray, Any]:
        """
        Perform aircraft detection on a single image.
        
        Args:
            image_path (str): Path to the input image
            conf (float): Confidence threshold (0.0-1.0). Default: 0.25
            save_path (str, optional): Path to save annotated image.
                If None, image is not saved to disk.
            iou_threshold (float): IoU threshold for NMS. Default: 0.45
            max_det (int): Maximum detections per image. Default: 100
            
        Returns:
            Tuple[np.ndarray, Results]: A tuple containing:
                - annotated_image: RGB numpy array with bounding boxes
                - results: YOLO Results object with detection details
                
        Raises:
            FileNotFoundError: If image_path does not exist
            ValueError: If conf is not in valid range
            
        Example:
            >>> detector = AircraftDetector(use_coco=True)
            >>> img, results = detector.predict("plane.jpg", conf=0.3)
            >>> print(f"Detected {len(results.boxes)} aircraft")
        """
        # Validate inputs
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"Confidence must be 0.0-1.0, got {conf}")
        
        logger.info(f"Running inference on: {image_path}")
        
        # Run inference
        if self.use_coco:
            # Filter for airplane class only (class 4 in COCO)
            results = self.model.predict(
                source=image_path,
                conf=conf,
                iou=iou_threshold,
                max_det=max_det,
                classes=[self.AIRPLANE_CLASS_ID],
                verbose=False
            )
        else:
            # Use all classes for custom model
            results = self.model.predict(
                source=image_path,
                conf=conf,
                iou=iou_threshold,
                max_det=max_det,
                verbose=False
            )
        
        # Get the first result (single image)
        result = results[0]
        
        # Generate annotated image
        annotated_image = result.plot()
        
        # Convert BGR to RGB for proper display
        annotated_image = annotated_image[:, :, ::-1].copy()
        
        # Save if path provided
        if save_path:
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            
            Image.fromarray(annotated_image).save(save_path)
            logger.info(f"Saved annotated image to: {save_path}")
        
        num_detections = len(result.boxes) if result.boxes is not None else 0
        logger.info(f"Detected {num_detections} aircraft")
        
        return annotated_image, result
    
    def predict_batch(
        self,
        image_paths: List[str],
        conf: float = 0.25,
        save_dir: Optional[str] = None,
        iou_threshold: float = 0.45,
        max_det: int = 100
    ) -> List[Tuple[np.ndarray, Any]]:
        """
        Perform aircraft detection on multiple images.
        
        Args:
            image_paths (List[str]): List of paths to input images
            conf (float): Confidence threshold (0.0-1.0). Default: 0.25
            save_dir (str, optional): Directory to save annotated images.
                Images are saved with '_detected' suffix.
            iou_threshold (float): IoU threshold for NMS. Default: 0.45
            max_det (int): Maximum detections per image. Default: 100
            
        Returns:
            List[Tuple[np.ndarray, Results]]: List of tuples, each containing:
                - annotated_image: RGB numpy array with bounding boxes
                - results: YOLO Results object with detection details
                
        Example:
            >>> detector = AircraftDetector(use_coco=True)
            >>> images = ["plane1.jpg", "plane2.jpg", "plane3.jpg"]
            >>> results = detector.predict_batch(images, conf=0.3)
            >>> for img, res in results:
            ...     print(f"Found {len(res.boxes)} aircraft")
        """
        # Validate paths
        valid_paths = []
        for path in image_paths:
            if Path(path).exists():
                valid_paths.append(path)
            else:
                logger.warning(f"Skipping non-existent file: {path}")
        
        if not valid_paths:
            logger.error("No valid image paths provided")
            return []
        
        logger.info(f"Running batch inference on {len(valid_paths)} images")
        
        # Create save directory if needed
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Run batch inference
        if self.use_coco:
            results_list = self.model.predict(
                source=valid_paths,
                conf=conf,
                iou=iou_threshold,
                max_det=max_det,
                classes=[self.AIRPLANE_CLASS_ID],
                verbose=False
            )
        else:
            results_list = self.model.predict(
                source=valid_paths,
                conf=conf,
                iou=iou_threshold,
                max_det=max_det,
                verbose=False
            )
        
        # Process results
        output = []
        total_detections = 0
        
        for idx, result in enumerate(results_list):
            # Generate annotated image
            annotated_image = result.plot()
            annotated_image = annotated_image[:, :, ::-1].copy()  # BGR to RGB
            
            # Save if directory provided
            if save_dir:
                original_name = Path(valid_paths[idx]).stem
                save_path = Path(save_dir) / f"{original_name}_detected.jpg"
                Image.fromarray(annotated_image).save(save_path)
            
            num_detections = len(result.boxes) if result.boxes is not None else 0
            total_detections += num_detections
            
            output.append((annotated_image, result))
        
        logger.info(
            f"Batch inference complete - "
            f"{total_detections} total detections across {len(valid_paths)} images"
        )
        
        return output
    
    def get_detection_info(self, result: Any) -> List[dict]:
        """
        Extract detection information from YOLO results.
        
        Args:
            result: YOLO Results object from predict()
            
        Returns:
            List[dict]: List of detection dictionaries with keys:
                - class_id: Integer class ID
                - class_name: String class name
                - confidence: Float confidence score
                - bbox: List [x1, y1, x2, y2] bounding box coordinates
                - bbox_normalized: Normalized bounding box [x, y, w, h]
                
        Example:
            >>> _, result = detector.predict("plane.jpg")
            >>> detections = detector.get_detection_info(result)
            >>> for det in detections:
            ...     print(f"{det['class_name']}: {det['confidence']:.2%}")
        """
        detections = []
        
        if result.boxes is None or len(result.boxes) == 0:
            return detections
        
        boxes = result.boxes
        
        for i in range(len(boxes)):
            # Get bounding box coordinates
            bbox = boxes.xyxy[i].cpu().numpy().tolist()
            bbox_norm = boxes.xywhn[i].cpu().numpy().tolist()
            
            # Get class information
            class_id = int(boxes.cls[i].cpu().numpy())
            class_name = result.names.get(class_id, f"class_{class_id}")
            
            # Get confidence
            confidence = float(boxes.conf[i].cpu().numpy())
            
            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": bbox,
                "bbox_normalized": bbox_norm
            })
        
        return detections
    
    def __repr__(self) -> str:
        """String representation of the detector."""
        return (
            f"AircraftDetector("
            f"weights='{self.weights_path}', "
            f"use_coco={self.use_coco}, "
            f"device={self.device})"
        )


# Convenience function for quick inference
def detect_aircraft(
    image_path: str,
    conf: float = 0.25,
    weights_path: Optional[str] = None,
    use_coco: bool = True
) -> Tuple[np.ndarray, List[dict]]:
    """
    Convenience function for quick aircraft detection.
    
    Args:
        image_path (str): Path to the image
        conf (float): Confidence threshold. Default: 0.25
        weights_path (str, optional): Path to custom weights
        use_coco (bool): Use COCO pretrained model. Default: True
        
    Returns:
        Tuple[np.ndarray, List[dict]]: Annotated image and detection list
        
    Example:
        >>> img, detections = detect_aircraft("plane.jpg")
        >>> print(f"Found {len(detections)} aircraft")
    """
    detector = AircraftDetector(weights_path=weights_path, use_coco=use_coco)
    annotated_img, result = detector.predict(image_path, conf=conf)
    detections = detector.get_detection_info(result)
    
    return annotated_img, detections


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python inference.py <image_path> [confidence]")
        print("Example: python inference.py airplane.jpg 0.3")
        sys.exit(1)
    
    image_path = sys.argv[1]
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    
    print(f"\nRunning aircraft detection on: {image_path}")
    print(f"Confidence threshold: {conf}")
    print("-" * 50)
    
    # Create detector and run inference
    detector = AircraftDetector(use_coco=True)
    annotated_img, result = detector.predict(image_path, conf=conf)
    
    # Get detection details
    detections = detector.get_detection_info(result)
    
    print(f"\nDetected {len(detections)} aircraft:")
    for i, det in enumerate(detections, 1):
        print(f"  {i}. {det['class_name']} - Confidence: {det['confidence']:.2%}")
        print(f"     Bounding box: {det['bbox']}")
    
    # Save result
    output_path = Path(image_path).stem + "_detected.jpg"
    Image.fromarray(annotated_img).save(output_path)
    print(f"\nSaved annotated image to: {output_path}")
