"""
Aircraft Detection Training Module
====================================

This module provides utilities for training YOLOv8 models on aircraft
detection datasets, including data augmentation, model evaluation,
and export functionality.

Features:
    - Multi-size YOLOv8 model training (nano to xlarge)
    - Comprehensive data augmentation
    - Model evaluation and performance metrics
    - Export to multiple formats (ONNX, TensorRT, etc.)
    - Example training on VisDrone dataset

Example:
    >>> from train import train_aircraft_detector
    >>> model = train_aircraft_detector(
    ...     data_yaml="data/aircraft.yaml",
    ...     model_size="m",
    ...     epochs=100
    ... )
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any, Union, List
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Model size mapping
MODEL_SIZES = {
    "n": "yolov8n.pt",  # Nano - fastest
    "s": "yolov8s.pt",  # Small
    "m": "yolov8m.pt",  # Medium
    "l": "yolov8l.pt",  # Large
    "x": "yolov8x.pt",  # XLarge - most accurate
}


def train_aircraft_detector(
    data_yaml: str,
    model_size: str = "n",
    epochs: int = 100,
    batch: int = 16,
    device: Optional[str] = None,
    imgsz: int = 640,
    project: str = "runs/detect",
    name: Optional[str] = None,
    pretrained: bool = True,
    resume: bool = False,
    optimizer: str = "AdamW",
    lr0: float = 0.01,
    lrf: float = 0.01,
    momentum: float = 0.937,
    weight_decay: float = 0.0005,
    warmup_epochs: float = 3.0,
    warmup_momentum: float = 0.8,
    warmup_bias_lr: float = 0.1,
    patience: int = 50,
    save_period: int = -1,
    seed: int = 0,
    workers: int = 8,
    augmentation_config: Optional[Dict[str, Any]] = None,
    verbose: bool = True
) -> Any:
    """
    Train a YOLOv8 model for aircraft detection.
    
    This function provides a comprehensive training pipeline with
    configurable augmentation, learning rate scheduling, and optimization.
    
    Args:
        data_yaml (str): Path to the dataset YAML configuration file.
            Must contain train, val paths and class names.
        model_size (str): YOLOv8 model size. Options: 'n', 's', 'm', 'l', 'x'.
            Default: 'n' (nano - fastest)
        epochs (int): Number of training epochs. Default: 100
        batch (int): Batch size. Use -1 for auto-batch. Default: 16
        device (str, optional): Training device ('cuda:0', 'cpu', or None for auto)
        imgsz (int): Input image size. Default: 640
        project (str): Project directory for saving results. Default: 'runs/detect'
        name (str, optional): Experiment name. Auto-generated if None.
        pretrained (bool): Use pretrained weights. Default: True
        resume (bool): Resume training from last checkpoint. Default: False
        optimizer (str): Optimizer type. Options: 'SGD', 'Adam', 'AdamW'.
            Default: 'AdamW'
        lr0 (float): Initial learning rate. Default: 0.01
        lrf (float): Final learning rate factor. Default: 0.01
        momentum (float): Optimizer momentum. Default: 0.937
        weight_decay (float): Weight decay factor. Default: 0.0005
        warmup_epochs (float): Warmup epochs. Default: 3.0
        warmup_momentum (float): Initial warmup momentum. Default: 0.8
        warmup_bias_lr (float): Warmup bias learning rate. Default: 0.1
        patience (int): Early stopping patience. Default: 50
        save_period (int): Save checkpoint every N epochs. -1 for off.
        seed (int): Random seed for reproducibility. Default: 0
        workers (int): DataLoader workers. Default: 8
        augmentation_config (dict, optional): Custom augmentation settings
        verbose (bool): Verbose output. Default: True
        
    Returns:
        YOLO: The trained model object
        
    Raises:
        FileNotFoundError: If data_yaml doesn't exist
        ValueError: If model_size is invalid
        
    Example:
        >>> model = train_aircraft_detector(
        ...     data_yaml="data/aircraft.yaml",
        ...     model_size="m",
        ...     epochs=100,
        ...     batch=16,
        ...     device="cuda:0"
        ... )
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError(
            "ultralytics is required. Install with: pip install ultralytics"
        )
    
    # Validate inputs
    if not Path(data_yaml).exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")
    
    if model_size not in MODEL_SIZES:
        raise ValueError(
            f"Invalid model_size '{model_size}'. "
            f"Options: {list(MODEL_SIZES.keys())}"
        )
    
    # Generate experiment name if not provided
    if name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"aircraft_yolov8{model_size}_{timestamp}"
    
    logger.info(f"Starting training: {name}")
    logger.info(f"Model size: YOLOv8{model_size.upper()}")
    logger.info(f"Dataset: {data_yaml}")
    logger.info(f"Epochs: {epochs}, Batch: {batch}, Image size: {imgsz}")
    
    # Load pretrained model
    model_weights = MODEL_SIZES[model_size]
    model = YOLO(model_weights)
    
    # Default augmentation configuration
    default_augmentation = {
        # Geometric augmentations
        "degrees": 10.0,          # Rotation (+/- degrees)
        "translate": 0.1,         # Translation (+/- fraction)
        "scale": 0.5,             # Scale (+/- gain)
        "shear": 2.0,             # Shear (+/- degrees)
        "perspective": 0.0001,    # Perspective (+/- fraction)
        "flipud": 0.5,            # Vertical flip probability
        "fliplr": 0.5,            # Horizontal flip probability
        
        # Color augmentations
        "hsv_h": 0.015,           # HSV-Hue augmentation
        "hsv_s": 0.7,             # HSV-Saturation augmentation
        "hsv_v": 0.4,             # HSV-Value augmentation
        
        # Mosaic and mixup
        "mosaic": 1.0,            # Mosaic probability
        "mixup": 0.1,             # Mixup probability
        "copy_paste": 0.1,        # Copy-paste probability
    }
    
    # Merge custom augmentation config
    if augmentation_config:
        default_augmentation.update(augmentation_config)
    
    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        pretrained=pretrained,
        resume=resume,
        optimizer=optimizer,
        lr0=lr0,
        lrf=lrf,
        momentum=momentum,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        warmup_momentum=warmup_momentum,
        warmup_bias_lr=warmup_bias_lr,
        patience=patience,
        save_period=save_period,
        seed=seed,
        workers=workers,
        verbose=verbose,
        **default_augmentation
    )
    
    logger.info(f"Training complete! Results saved to: {project}/{name}")
    
    return model


def evaluate_model(
    model_path: str,
    data_yaml: str,
    split: str = "val",
    batch: int = 16,
    imgsz: int = 640,
    device: Optional[str] = None,
    save_json: bool = True,
    save_dir: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Evaluate a trained YOLOv8 model on a dataset.
    
    Args:
        model_path (str): Path to trained model weights (.pt file)
        data_yaml (str): Path to dataset YAML configuration
        split (str): Dataset split to evaluate ('train', 'val', 'test').
            Default: 'val'
        batch (int): Batch size for evaluation. Default: 16
        imgsz (int): Image size. Default: 640
        device (str, optional): Evaluation device
        save_json (bool): Save results in COCO JSON format. Default: True
        save_dir (str, optional): Directory to save evaluation results
        verbose (bool): Verbose output. Default: True
        
    Returns:
        dict: Evaluation metrics including:
            - mAP50: Mean Average Precision at IoU 0.50
            - mAP50-95: Mean Average Precision at IoU 0.50-0.95
            - precision: Precision score
            - recall: Recall score
            - per_class_metrics: Per-class performance
            
    Example:
        >>> metrics = evaluate_model(
        ...     model_path="runs/detect/best.pt",
        ...     data_yaml="data/aircraft.yaml"
        ... )
        >>> print(f"mAP@0.5: {metrics['mAP50']:.4f}")
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError(
            "ultralytics is required. Install with: pip install ultralytics"
        )
    
    # Validate inputs
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    if not Path(data_yaml).exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")
    
    logger.info(f"Evaluating model: {model_path}")
    logger.info(f"Dataset: {data_yaml}, Split: {split}")
    
    # Load model
    model = YOLO(model_path)
    
    # Run evaluation
    results = model.val(
        data=data_yaml,
        split=split,
        batch=batch,
        imgsz=imgsz,
        device=device,
        save_json=save_json,
        project=save_dir if save_dir else "runs/val",
        verbose=verbose
    )
    
    # Extract metrics
    metrics = {
        "mAP50": float(results.box.map50),
        "mAP50-95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "fitness": float(results.fitness),
        "speed": {
            "preprocess": results.speed.get("preprocess", 0),
            "inference": results.speed.get("inference", 0),
            "postprocess": results.speed.get("postprocess", 0),
        }
    }
    
    # Per-class metrics if available
    if hasattr(results.box, "ap50") and results.box.ap50 is not None:
        class_names = results.names if hasattr(results, 'names') else {}
        metrics["per_class_metrics"] = {}
        for i, ap50 in enumerate(results.box.ap50):
            class_name = class_names.get(i, f"class_{i}")
            metrics["per_class_metrics"][class_name] = {
                "AP50": float(ap50),
                "AP50-95": float(results.box.ap[i]) if hasattr(results.box, 'ap') else None
            }
    
    logger.info(f"Evaluation complete:")
    logger.info(f"  mAP@0.5: {metrics['mAP50']:.4f}")
    logger.info(f"  mAP@0.5-0.95: {metrics['mAP50-95']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall: {metrics['recall']:.4f}")
    
    return metrics


def export_model(
    model_path: str,
    format: str = "onnx",
    imgsz: Union[int, List[int]] = 640,
    half: bool = False,
    dynamic: bool = False,
    simplify: bool = True,
    opset: int = 12,
    workspace: int = 4,
    nms: bool = False,
    batch: int = 1,
    device: Optional[str] = None
) -> str:
    """
    Export a trained YOLOv8 model to various formats.
    
    Supported export formats:
        - 'onnx': ONNX format (CPU/GPU)
        - 'torchscript': TorchScript format
        - 'openvino': OpenVINO format (Intel)
        - 'engine': TensorRT format (NVIDIA)
        - 'coreml': CoreML format (Apple)
        - 'tflite': TensorFlow Lite
        - 'edgetpu': Edge TPU
        - 'saved_model': TensorFlow SavedModel
    
    Args:
        model_path (str): Path to trained model weights
        format (str): Export format. Default: 'onnx'
        imgsz (int or list): Image size. Default: 640
        half (bool): FP16 quantization. Default: False
        dynamic (bool): Dynamic axes for ONNX. Default: False
        simplify (bool): Simplify ONNX model. Default: True
        opset (int): ONNX opset version. Default: 12
        workspace (int): TensorRT workspace size (GB). Default: 4
        nms (bool): Include NMS in export. Default: False
        batch (int): Export batch size. Default: 1
        device (str, optional): Export device
        
    Returns:
        str: Path to exported model
        
    Example:
        >>> export_path = export_model(
        ...     model_path="runs/detect/best.pt",
        ...     format="onnx",
        ...     half=True
        ... )
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError(
            "ultralytics is required. Install with: pip install ultralytics"
        )
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    supported_formats = [
        "onnx", "torchscript", "openvino", "engine", 
        "coreml", "tflite", "edgetpu", "saved_model"
    ]
    
    if format not in supported_formats:
        raise ValueError(
            f"Unsupported format '{format}'. "
            f"Options: {supported_formats}"
        )
    
    logger.info(f"Exporting model: {model_path} -> {format}")
    
    # Load and export model
    model = YOLO(model_path)
    
    export_path = model.export(
        format=format,
        imgsz=imgsz,
        half=half,
        dynamic=dynamic,
        simplify=simplify,
        opset=opset,
        workspace=workspace,
        nms=nms,
        batch=batch,
        device=device
    )
    
    logger.info(f"Model exported to: {export_path}")
    
    return str(export_path)


def create_dataset_yaml(
    train_path: str,
    val_path: str,
    test_path: Optional[str] = None,
    class_names: List[str] = None,
    output_path: str = "data/aircraft.yaml"
) -> str:
    """
    Create a YOLO dataset configuration YAML file.
    
    Args:
        train_path (str): Path to training images
        val_path (str): Path to validation images
        test_path (str, optional): Path to test images
        class_names (list): List of class names. Default: ['aircraft']
        output_path (str): Output YAML file path
        
    Returns:
        str: Path to created YAML file
        
    Example:
        >>> yaml_path = create_dataset_yaml(
        ...     train_path="data/train/images",
        ...     val_path="data/val/images",
        ...     class_names=["fighter", "commercial", "helicopter"]
        ... )
    """
    import yaml
    
    if class_names is None:
        class_names = ["aircraft"]
    
    config = {
        "path": str(Path(output_path).parent.absolute()),
        "train": train_path,
        "val": val_path,
        "nc": len(class_names),
        "names": class_names
    }
    
    if test_path:
        config["test"] = test_path
    
    # Create output directory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Created dataset config: {output_path}")
    
    return output_path


# ============================================================================
# Example: Training on VisDrone Dataset
# ============================================================================

def example_visdrone_training():
    """
    Example training configuration for VisDrone-DET dataset.
    
    The VisDrone dataset contains drone-captured images with various
    object classes including airplanes.
    
    Note: You need to download and prepare the VisDrone dataset first.
    Dataset: https://github.com/VisDrone/VisDrone-Dataset
    """
    
    # VisDrone dataset configuration
    visdrone_yaml = """
# VisDrone-DET Dataset Configuration
# Download: https://github.com/VisDrone/VisDrone-Dataset

path: data/VisDrone  # Dataset root directory
train: VisDrone2019-DET-train/images
val: VisDrone2019-DET-val/images
test: VisDrone2019-DET-test-dev/images

# Classes (10 classes in VisDrone)
nc: 10
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
"""
    
    print("VisDrone Dataset Training Example")
    print("=" * 50)
    print("\n1. First, download the VisDrone dataset:")
    print("   https://github.com/VisDrone/VisDrone-Dataset")
    print("\n2. Create data/visdrone.yaml with the following content:")
    print(visdrone_yaml)
    print("\n3. Run training:")
    print("""
    from train import train_aircraft_detector
    
    model = train_aircraft_detector(
        data_yaml="data/visdrone.yaml",
        model_size="m",     # Medium model
        epochs=100,
        batch=16,
        device="cuda:0",
        imgsz=640,
        name="visdrone_aircraft"
    )
    """)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Aircraft Detection Training Utilities"
    )
    parser.add_argument(
        "--mode", 
        choices=["train", "eval", "export", "example"],
        default="example",
        help="Operation mode"
    )
    parser.add_argument("--data", help="Path to dataset YAML")
    parser.add_argument("--model", help="Path to model weights")
    parser.add_argument("--size", default="n", help="Model size (n/s/m/l/x)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default=None, help="Training device")
    parser.add_argument("--format", default="onnx", help="Export format")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        if not args.data:
            print("Error: --data is required for training")
            exit(1)
        
        model = train_aircraft_detector(
            data_yaml=args.data,
            model_size=args.size,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device
        )
        
    elif args.mode == "eval":
        if not args.model or not args.data:
            print("Error: --model and --data are required for evaluation")
            exit(1)
        
        metrics = evaluate_model(
            model_path=args.model,
            data_yaml=args.data,
            device=args.device
        )
        
        print("\nEvaluation Results:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
                
    elif args.mode == "export":
        if not args.model:
            print("Error: --model is required for export")
            exit(1)
        
        export_path = export_model(
            model_path=args.model,
            format=args.format
        )
        print(f"Model exported to: {export_path}")
        
    else:
        example_visdrone_training()
