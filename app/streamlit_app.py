"""
Aircraft Detection - Streamlit Web Application
===============================================

A professional web interface for aircraft detection using YOLOv8.

Features:
    - Single image upload and detection
    - Batch processing for multiple images
    - COCO pretrained or custom model selection
    - Adjustable confidence threshold
    - Side-by-side image comparison
    - Detection metrics and details

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path
from typing import Optional, List, Tuple
import io

import streamlit as st
import numpy as np
from PIL import Image

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference import AircraftDetector


# ============================================================================
# Page Configuration
# ============================================================================

st.set_page_config(
    page_title="Aircraft Detection System",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================================
# Custom CSS
# ============================================================================

def apply_custom_css():
    """Apply custom CSS styling for a professional UI."""
    st.markdown("""
    <style>
        /* Main container styling */
        .main {
            padding: 1rem 2rem;
        }
        
        /* Header styling */
        .main-header {
            text-align: center;
            padding: 1.5rem 0;
            background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
            border-radius: 10px;
            margin-bottom: 2rem;
            color: white;
        }
        
        .main-header h1 {
            margin: 0;
            font-size: 2.2rem;
            font-weight: 700;
        }
        
        .main-header p {
            margin: 0.5rem 0 0 0;
            opacity: 0.9;
            font-size: 1.1rem;
        }
        
        /* Metric cards */
        .metric-card {
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            border-radius: 10px;
            padding: 1.2rem;
            text-align: center;
            border: 1px solid #dee2e6;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }
        
        .metric-card h3 {
            margin: 0;
            color: #1e3a5f;
            font-size: 2rem;
            font-weight: 700;
        }
        
        .metric-card p {
            margin: 0.3rem 0 0 0;
            color: #6c757d;
            font-size: 0.9rem;
        }
        
        /* Detection box styling */
        .detection-box {
            background: #f8f9fa;
            border-left: 4px solid #2d5a87;
            padding: 0.8rem 1rem;
            margin: 0.5rem 0;
            border-radius: 0 8px 8px 0;
        }
        
        .detection-box strong {
            color: #1e3a5f;
        }
        
        /* Image container */
        .image-container {
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
        }
        
        section[data-testid="stSidebar"] h1 {
            color: #1e3a5f;
        }
        
        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        
        .stTabs [data-baseweb="tab"] {
            background-color: #f8f9fa;
            border-radius: 8px 8px 0 0;
            padding: 10px 20px;
            font-weight: 500;
        }
        
        .stTabs [aria-selected="true"] {
            background-color: #1e3a5f;
            color: white;
        }
        
        /* Success/Error messages */
        .success-msg {
            background: #d4edda;
            border: 1px solid #c3e6cb;
            color: #155724;
            padding: 1rem;
            border-radius: 8px;
            margin: 1rem 0;
        }
        
        .error-msg {
            background: #f8d7da;
            border: 1px solid #f5c6cb;
            color: #721c24;
            padding: 1rem;
            border-radius: 8px;
            margin: 1rem 0;
        }
        
        /* Footer */
        .footer {
            text-align: center;
            padding: 2rem 0;
            color: #6c757d;
            font-size: 0.9rem;
            border-top: 1px solid #dee2e6;
            margin-top: 3rem;
        }
        
        /* Hide Streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)


# ============================================================================
# Model Loading with Caching
# ============================================================================

@st.cache_resource
def load_detector(model_type: str, weights_path: Optional[str] = None) -> AircraftDetector:
    """
    Load and cache the aircraft detector model.
    
    Args:
        model_type: 'coco', 'hrplanes', or 'custom'
        weights_path: Path to custom/hrplanes weights
        
    Returns:
        AircraftDetector instance
    """
    try:
        if model_type == "coco":
            return AircraftDetector(use_coco=True)
        elif model_type == "hrplanes":
            # HRPlanes model - specialized for satellite imagery
            return AircraftDetector(weights_path=weights_path, use_coco=False)
        else:
            # Custom model
            return AircraftDetector(weights_path=weights_path, use_coco=False)
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


# ============================================================================
# Helper Functions
# ============================================================================

def process_uploaded_image(uploaded_file) -> Tuple[np.ndarray, Image.Image]:
    """
    Process an uploaded image file.
    
    Handles RGB/P mode conversion for proper display.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        
    Returns:
        Tuple of (numpy array, PIL Image)
    """
    image = Image.open(uploaded_file)
    
    # Convert palette or other modes to RGB
    if image.mode in ('P', 'RGBA', 'LA', 'L'):
        image = image.convert('RGB')
    
    return np.array(image), image


def display_metrics(detections: List[dict], image_size: Tuple[int, int]):
    """Display detection metrics in styled cards."""
    cols = st.columns(3)
    
    # Aircraft count
    with cols[0]:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{len(detections)}</h3>
            <p>Aircraft Detected</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Average confidence
    with cols[1]:
        avg_conf = (
            sum(d['confidence'] for d in detections) / len(detections) * 100
            if detections else 0
        )
        st.markdown(f"""
        <div class="metric-card">
            <h3>{avg_conf:.1f}%</h3>
            <p>Avg Confidence</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Image size
    with cols[2]:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{image_size[0]}×{image_size[1]}</h3>
            <p>Image Size</p>
        </div>
        """, unsafe_allow_html=True)


def display_detection_details(detections: List[dict]):
    """Display detailed detection information in an expandable section."""
    with st.expander("📋 Detection Details", expanded=True):
        if not detections:
            st.info("No aircraft detected in this image.")
            return
        
        for i, det in enumerate(detections, 1):
            bbox = det['bbox']
            st.markdown(f"""
            <div class="detection-box">
                <strong>Detection {i}:</strong> {det['class_name']}<br>
                <strong>Confidence:</strong> {det['confidence']:.2%}<br>
                <strong>Bounding Box:</strong> 
                x1={bbox[0]:.0f}, y1={bbox[1]:.0f}, 
                x2={bbox[2]:.0f}, y2={bbox[3]:.0f}
            </div>
            """, unsafe_allow_html=True)


# ============================================================================
# Sidebar Configuration
# ============================================================================

def render_sidebar() -> Tuple[str, float, Optional[str]]:
    """
    Render the sidebar with model configuration options.
    
    Returns:
        Tuple of (model_type, confidence_threshold, custom_weights_path)
    """
    st.sidebar.markdown("""
    <h1 style="text-align: center;">⚙️ Settings</h1>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    
    # Model selection
    st.sidebar.subheader("🎯 Model Selection")
    model_type = st.sidebar.radio(
        "Choose model type:",
        options=["coco", "hrplanes", "custom"],
        format_func=lambda x: {
            "coco": "🌐 COCO Pretrained (General)",
            "hrplanes": "🛰️ HRPlanes (Satellite Imagery)",
            "custom": "📁 Custom Trained"
        }[x],
        help="COCO for general photos, HRPlanes for satellite/aerial imagery, Custom for your trained weights."
    )
    
    custom_weights_path = None
    if model_type == "custom":
        custom_weights_path = st.sidebar.text_input(
            "Custom weights path:",
            placeholder="models/best.pt",
            help="Path to your custom YOLOv8 model weights (.pt file)"
        )
        if not custom_weights_path:
            st.sidebar.warning("⚠️ Please provide a path to custom weights")
    elif model_type == "hrplanes":
        # Check if HRPlanes model exists
        hrplanes_path = Path(__file__).parent.parent / "models" / "hrplanes_yolov8x_best.pt"
        if not hrplanes_path.exists():
            st.sidebar.error("⚠️ HRPlanes model not found! Run setup to download it.")
        custom_weights_path = str(hrplanes_path)
    
    st.sidebar.markdown("---")
    
    # Confidence threshold
    st.sidebar.subheader("🎚️ Detection Settings")
    confidence = st.sidebar.slider(
        "Confidence Threshold:",
        min_value=0.1,
        max_value=1.0,
        value=0.25,
        step=0.05,
        help="Minimum confidence score for detections. Lower values detect more objects but may include false positives."
    )
    
    st.sidebar.markdown("---")
    
    # Model info
    st.sidebar.subheader("ℹ️ Model Info")
    if model_type == "coco":
        st.sidebar.info(
            "**COCO Model (YOLOv8n)**\n\n"
            "Pre-trained on COCO dataset. Best for:\n"
            "- Ground-level photos\n"
            "- Side views of aircraft\n"
            "- General purpose detection"
        )
    elif model_type == "hrplanes":
        st.sidebar.success(
            "**HRPlanes Model (YOLOv8x)**\n\n"
            "Trained on 18,477 aircraft from satellite imagery. Best for:\n"
            "- 🛰️ Satellite/aerial views\n"
            "- Top-down perspectives\n"
            "- Airport detection\n\n"
            "**mAP@0.5-0.95: 89.8%**"
        )
    else:
        st.sidebar.info(
            "**Custom Model**\n\n"
            "Uses your trained YOLOv8 weights for detection."
        )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<p style='text-align:center; color:#6c757d; font-size:0.8rem;'>"
        "Aircraft Detection v1.1<br>Powered by YOLOv8"
        "</p>",
        unsafe_allow_html=True
    )
    
    return model_type, confidence, custom_weights_path


# ============================================================================
# Tab: Single Image Detection
# ============================================================================

def render_single_image_tab(detector: AircraftDetector, confidence: float):
    """Render the single image detection interface."""
    st.markdown("### 📤 Upload an Image")
    st.markdown("Upload an image to detect aircraft. Supported formats: JPG, JPEG, PNG")
    
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['jpg', 'jpeg', 'png'],
        key="single_upload",
        help="Upload an image containing aircraft for detection"
    )
    
    if uploaded_file is not None:
        try:
            # Process image
            image_array, pil_image = process_uploaded_image(uploaded_file)
            image_size = pil_image.size
            
            # Save temporary file for YOLO processing
            temp_path = Path("temp_upload.jpg")
            pil_image.save(temp_path)
            
            # Run detection
            with st.spinner("🔍 Detecting aircraft..."):
                annotated_img, result = detector.predict(
                    str(temp_path),
                    conf=confidence
                )
                detections = detector.get_detection_info(result)
            
            # Clean up temp file
            temp_path.unlink(missing_ok=True)
            
            # Display metrics
            st.markdown("### 📊 Detection Results")
            display_metrics(detections, image_size)
            
            st.markdown("---")
            
            # Side-by-side image comparison
            st.markdown("### 🖼️ Image Comparison")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Original Image**")
                st.image(pil_image, use_container_width=True)
            
            with col2:
                st.markdown("**Detection Result**")
                st.image(annotated_img, use_container_width=True)
            
            st.markdown("---")
            
            # Detection details
            display_detection_details(detections)
            
            # Download button for annotated image
            st.markdown("### 💾 Download Result")
            annotated_pil = Image.fromarray(annotated_img)
            buf = io.BytesIO()
            annotated_pil.save(buf, format='PNG')
            
            st.download_button(
                label="📥 Download Annotated Image",
                data=buf.getvalue(),
                file_name=f"detected_{uploaded_file.name}",
                mime="image/png"
            )
            
        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")
            st.exception(e)


# ============================================================================
# Tab: Batch Processing
# ============================================================================

def render_batch_processing_tab(detector: AircraftDetector, confidence: float):
    """Render the batch processing interface."""
    st.markdown("### 📤 Upload Multiple Images")
    st.markdown("Upload multiple images for batch aircraft detection.")
    
    uploaded_files = st.file_uploader(
        "Choose images...",
        type=['jpg', 'jpeg', 'png'],
        accept_multiple_files=True,
        key="batch_upload",
        help="Upload multiple images for batch detection"
    )
    
    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} images uploaded**")
        
        if st.button("🚀 Run Batch Detection", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            all_results = []
            total_detections = 0
            
            for idx, uploaded_file in enumerate(uploaded_files):
                try:
                    status_text.text(f"Processing {idx + 1}/{len(uploaded_files)}: {uploaded_file.name}")
                    
                    # Process image
                    image_array, pil_image = process_uploaded_image(uploaded_file)
                    
                    # Save temp file
                    temp_path = Path(f"temp_batch_{idx}.jpg")
                    pil_image.save(temp_path)
                    
                    # Run detection
                    annotated_img, result = detector.predict(
                        str(temp_path),
                        conf=confidence
                    )
                    detections = detector.get_detection_info(result)
                    
                    # Clean up
                    temp_path.unlink(missing_ok=True)
                    
                    all_results.append({
                        "filename": uploaded_file.name,
                        "original": pil_image,
                        "annotated": annotated_img,
                        "detections": detections,
                        "count": len(detections)
                    })
                    
                    total_detections += len(detections)
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                    
                except Exception as e:
                    st.warning(f"⚠️ Error processing {uploaded_file.name}: {str(e)}")
            
            status_text.text("✅ Batch processing complete!")
            
            # Summary
            st.markdown("### 📊 Batch Summary")
            cols = st.columns(3)
            with cols[0]:
                st.metric("Images Processed", len(all_results))
            with cols[1]:
                st.metric("Total Detections", total_detections)
            with cols[2]:
                avg = total_detections / len(all_results) if all_results else 0
                st.metric("Avg per Image", f"{avg:.1f}")
            
            st.markdown("---")
            
            # Display results
            st.markdown("### 🖼️ Results")
            for result in all_results:
                with st.expander(
                    f"📄 {result['filename']} - {result['count']} detections",
                    expanded=False
                ):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(result['original'], caption="Original", use_container_width=True)
                    with col2:
                        st.image(result['annotated'], caption="Detected", use_container_width=True)
                    
                    if result['detections']:
                        for det in result['detections']:
                            st.markdown(
                                f"- **{det['class_name']}**: {det['confidence']:.2%}"
                            )


# ============================================================================
# Tab: About
# ============================================================================

def render_about_tab():
    """Render the about/information tab."""
    st.markdown("""
    ### 🛫 About Aircraft Detection System
    
    This application uses **YOLOv8** (You Only Look Once v8) for real-time 
    aircraft detection in images. YOLOv8 is the latest iteration of the 
    YOLO family, known for its speed and accuracy in object detection tasks.
    
    ---
    
    ### 🎯 Features
    
    - **Single Image Detection**: Upload and analyze individual images
    - **Batch Processing**: Process multiple images simultaneously
    - **COCO Pretrained Model**: Uses pre-trained weights filtered for airplanes
    - **Custom Model Support**: Use your own trained YOLOv8 models
    - **Adjustable Confidence**: Fine-tune detection sensitivity
    - **Download Results**: Save annotated images with bounding boxes
    
    ---
    
    ### 📊 Model Information
    
    | Model | Parameters | mAP@0.5 | Speed (ms) |
    |-------|------------|---------|------------|
    | YOLOv8n | 3.2M | 37.3 | 1.2 |
    | YOLOv8s | 11.2M | 44.9 | 2.0 |
    | YOLOv8m | 25.9M | 50.2 | 4.5 |
    | YOLOv8l | 43.7M | 52.9 | 6.8 |
    | YOLOv8x | 68.2M | 53.9 | 11.5 |
    
    ---
    
    ### 🔧 Technical Details
    
    - **Framework**: PyTorch with Ultralytics YOLO
    - **Input Support**: JPG, JPEG, PNG images
    - **COCO Class**: Airplane (Class ID: 4)
    - **Post-processing**: Non-Maximum Suppression (NMS)
    
    ---
    
    ### 📚 Resources
    
    - [YOLOv8 Documentation](https://docs.ultralytics.com/)
    - [COCO Dataset](https://cocodataset.org/)
    - [Project Repository](https://github.com/your-repo/aircraft-detection)
    
    ---
    
    ### 👨‍💻 Usage Tips
    
    1. **Confidence Threshold**: Start with 0.25 and adjust based on results
    2. **Image Quality**: Higher resolution images yield better detections
    3. **Custom Models**: Train on domain-specific data for best results
    4. **Batch Processing**: Use for large-scale detection tasks
    """)


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application entry point."""
    # Apply custom styling
    apply_custom_css()
    
    # Render header
    st.markdown("""
    <div class="main-header">
        <h1>✈️ Aircraft Detection System</h1>
        <p>Real-time aircraft detection powered by YOLOv8</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Render sidebar and get configuration
    model_type, confidence, custom_weights_path = render_sidebar()
    
    # Load detector
    if model_type == "custom" and not custom_weights_path:
        st.warning("⚠️ Please provide custom model weights path in the sidebar.")
        return
    
    detector = load_detector(model_type, custom_weights_path)
    
    if detector is None:
        st.error("❌ Failed to load model. Please check your configuration.")
        return
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs([
        "📷 Single Image",
        "📁 Batch Processing", 
        "ℹ️ About"
    ])
    
    with tab1:
        render_single_image_tab(detector, confidence)
    
    with tab2:
        render_batch_processing_tab(detector, confidence)
    
    with tab3:
        render_about_tab()
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>Aircraft Detection System v1.0 | Powered by YOLOv8 & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
