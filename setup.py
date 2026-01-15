#!/usr/bin/env python3
"""
Aircraft Detection System - Automated Setup Script
===================================================

This script automates the setup process for the aircraft detection system:
1. Creates necessary directories
2. Checks and installs dependencies
3. Downloads YOLOv8n pretrained weights
4. Runs a test inference to verify installation

Usage:
    python setup.py

Options:
    --skip-download     Skip downloading model weights
    --skip-test         Skip test inference
    --no-gpu           Force CPU-only installation
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import urllib.request
import shutil


# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.absolute()

# Directories to create
DIRECTORIES = [
    "data",
    "data/train",
    "data/train/images",
    "data/train/labels",
    "data/val",
    "data/val/images",
    "data/val/labels",
    "models",
    "results",
    "runs",
]

# Model download URL
YOLOV8N_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
YOLOV8N_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"

# Required packages
REQUIRED_PACKAGES = [
    "torch",
    "torchvision", 
    "ultralytics",
    "opencv-python",
    "Pillow",
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "seaborn",
    "streamlit",
    "tqdm",
    "pyyaml",
    "requests",
]


# ============================================================================
# Utility Functions
# ============================================================================

def print_header(text: str):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def print_success(text: str):
    """Print success message in green."""
    print(f"✓ {text}")


def print_warning(text: str):
    """Print warning message in yellow."""
    print(f"⚠ {text}")


def print_error(text: str):
    """Print error message in red."""
    print(f"✗ {text}")


def print_info(text: str):
    """Print info message."""
    print(f"  {text}")


# ============================================================================
# Setup Functions
# ============================================================================

def create_directories():
    """Create necessary project directories."""
    print_header("Creating Directories")
    
    for dir_path in DIRECTORIES:
        full_path = PROJECT_ROOT / dir_path
        if not full_path.exists():
            full_path.mkdir(parents=True, exist_ok=True)
            print_success(f"Created: {dir_path}/")
        else:
            print_info(f"Exists: {dir_path}/")
    
    # Create .gitkeep files in empty directories
    for dir_path in ["models", "results", "data"]:
        gitkeep = PROJECT_ROOT / dir_path / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()
    
    print_success("All directories created")


def check_python_version():
    """Check Python version compatibility."""
    print_header("Checking Python Version")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    print_info(f"Python version: {version_str}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print_error("Python 3.9+ is required")
        print_info("Please upgrade Python and try again")
        return False
    
    print_success("Python version is compatible")
    return True


def check_gpu_availability():
    """Check if GPU/CUDA is available."""
    print_header("Checking GPU Availability")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            cuda_version = torch.version.cuda
            print_success(f"CUDA is available: {device_name}")
            print_info(f"CUDA version: {cuda_version}")
            return True
        else:
            print_warning("CUDA is not available - will use CPU")
            print_info("Install CUDA toolkit for GPU acceleration")
            return False
            
    except ImportError:
        print_warning("PyTorch not installed - cannot check GPU")
        return False


def check_dependencies():
    """Check and install required dependencies."""
    print_header("Checking Dependencies")
    
    missing = []
    
    for package in REQUIRED_PACKAGES:
        try:
            __import__(package.replace("-", "_"))
            print_success(f"Found: {package}")
        except ImportError:
            print_warning(f"Missing: {package}")
            missing.append(package)
    
    if missing:
        print_info(f"\nInstalling {len(missing)} missing packages...")
        
        # Install from requirements.txt if it exists
        req_file = PROJECT_ROOT / "requirements.txt"
        if req_file.exists():
            try:
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", 
                    "-r", str(req_file), "-q"
                ])
                print_success("All dependencies installed from requirements.txt")
            except subprocess.CalledProcessError as e:
                print_error(f"Failed to install dependencies: {e}")
                return False
        else:
            # Install missing packages individually
            for package in missing:
                try:
                    subprocess.check_call([
                        sys.executable, "-m", "pip", "install",
                        package, "-q"
                    ])
                    print_success(f"Installed: {package}")
                except subprocess.CalledProcessError:
                    print_error(f"Failed to install: {package}")
                    return False
    else:
        print_success("All dependencies are installed")
    
    return True


def download_model_weights(force: bool = False):
    """Download YOLOv8n pretrained weights."""
    print_header("Downloading Model Weights")
    
    if YOLOV8N_PATH.exists() and not force:
        size_mb = YOLOV8N_PATH.stat().st_size / (1024 * 1024)
        print_info(f"Model already exists: {YOLOV8N_PATH}")
        print_info(f"Size: {size_mb:.1f} MB")
        print_success("Skipping download")
        return True
    
    print_info(f"Downloading YOLOv8n from: {YOLOV8N_URL}")
    print_info(f"Saving to: {YOLOV8N_PATH}")
    
    try:
        # Create models directory if it doesn't exist
        YOLOV8N_PATH.parent.mkdir(parents=True, exist_ok=True)
        
        # Download with progress
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, downloaded * 100 // total_size)
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"\r  Progress: {percent}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="")
        
        urllib.request.urlretrieve(YOLOV8N_URL, YOLOV8N_PATH, show_progress)
        print()  # New line after progress
        
        # Verify download
        if YOLOV8N_PATH.exists():
            size_mb = YOLOV8N_PATH.stat().st_size / (1024 * 1024)
            print_success(f"Download complete: {size_mb:.1f} MB")
            return True
        else:
            print_error("Download failed - file not found")
            return False
            
    except Exception as e:
        print_error(f"Download failed: {e}")
        return False


def run_test_inference():
    """Run a test inference to verify installation."""
    print_header("Running Test Inference")
    
    try:
        # Import detector
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.inference import AircraftDetector
        
        print_info("Creating detector instance...")
        detector = AircraftDetector(use_coco=True)
        print_success("Detector created successfully")
        
        print_info(f"Model loaded: {detector.weights_path}")
        print_info(f"Device: {detector.device or 'auto'}")
        print_info(f"COCO mode: {detector.use_coco}")
        
        # Create a simple test image
        print_info("\nCreating test image...")
        
        import numpy as np
        from PIL import Image
        
        # Create a simple gradient test image
        test_image = np.zeros((640, 640, 3), dtype=np.uint8)
        test_image[:, :, 0] = np.linspace(0, 255, 640).astype(np.uint8)  # Red gradient
        test_image[:, :, 1] = np.linspace(0, 255, 640).astype(np.uint8)[:, np.newaxis]  # Green gradient
        test_image[:, :, 2] = 128  # Blue constant
        
        test_path = PROJECT_ROOT / "temp_test_image.jpg"
        Image.fromarray(test_image).save(test_path)
        
        print_info("Running inference on test image...")
        annotated_img, result = detector.predict(str(test_path), conf=0.25)
        
        # Clean up test image
        test_path.unlink(missing_ok=True)
        
        detections = detector.get_detection_info(result)
        print_success(f"Inference successful - {len(detections)} detections")
        print_info("(0 detections expected on synthetic test image)")
        
        return True
        
    except Exception as e:
        print_error(f"Test inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def print_summary(results: dict):
    """Print setup summary."""
    print_header("Setup Summary")
    
    all_success = True
    
    for step, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {step}")
        if not success:
            all_success = False
    
    print()
    
    if all_success:
        print("=" * 60)
        print("  🎉 Setup completed successfully!")
        print("=" * 60)
        print()
        print("  Next steps:")
        print("  1. Launch the web interface:")
        print("     streamlit run app/streamlit_app.py")
        print()
        print("  2. Or use the Python API:")
        print("     from src.inference import AircraftDetector")
        print("     detector = AircraftDetector(use_coco=True)")
        print()
        print("  3. For training, see README.md")
        print()
    else:
        print("=" * 60)
        print("  ⚠ Setup completed with warnings")
        print("=" * 60)
        print()
        print("  Some steps failed. Please check the errors above.")
        print("  You may need to install missing dependencies manually.")
        print()


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main setup entry point."""
    parser = argparse.ArgumentParser(
        description="Aircraft Detection System - Setup Script"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading model weights"
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Skip test inference"
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Force CPU-only installation"
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("  ✈️  Aircraft Detection System - Setup")
    print("=" * 60)
    print(f"\n  Project root: {PROJECT_ROOT}")
    
    results = {}
    
    # Step 1: Check Python version
    results["Python Version Check"] = check_python_version()
    if not results["Python Version Check"]:
        print_summary(results)
        return 1
    
    # Step 2: Create directories
    create_directories()
    results["Directory Creation"] = True
    
    # Step 3: Check/install dependencies
    results["Dependency Installation"] = check_dependencies()
    
    # Step 4: Check GPU availability
    if not args.no_gpu:
        check_gpu_availability()
    
    # Step 5: Download model weights
    if not args.skip_download:
        results["Model Download"] = download_model_weights()
    else:
        print_header("Skipping Model Download")
        results["Model Download"] = True
    
    # Step 6: Run test inference
    if not args.skip_test and results.get("Dependency Installation", False):
        results["Test Inference"] = run_test_inference()
    else:
        if args.skip_test:
            print_header("Skipping Test Inference")
        results["Test Inference"] = True
    
    # Print summary
    print_summary(results)
    
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
