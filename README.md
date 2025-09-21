# DroneVideoAnaylzer

Python tool for object detection (YOLOv5,v8,v10) and environmental analysis (SegFormer/KMeans) in aerial videos. Real-time visualization and segmentation via Streamlit UI. Ideal for drone surveillance and geospatial analysis.

## Features
- **Object Detection**: Uses YOLO models (v5, v8, v10, v11) for real-time detection with customizable confidence thresholds.
- **Environmental Analysis**: Segments frames into vegetation, buildings, water, sky, etc., using SegFormer or KMeans (HSV).
- **Interactive UI**: Streamlit-based interface for video uploads, real-time metrics, and visualizations.
- **Summary Mode**: Analyzes key frames with exportable CSV results.
- **Applications**: Drone surveillance, urban planning, geospatial research.

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/dawidjask/DroneVideoAnaylzer.git
   cd AerialObjectSegmenter
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Ensure you have Python 3.8+ and required libraries (see `requirements.txt`).

## Usage
1. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
2. Open the browser at `http://localhost:8501`.
3. Upload an aerial video (MP4, AVI, MOV).
4. Select mode:
   - **Detection**: Choose YOLO model and confidence threshold for object detection.
   - **Environmental Analysis**: Choose KMeans or SegFormer for segmentation.
5. View real-time results or download CSV summaries.

## Requirements
- Python 3.8+
- Dependencies: `torch`, `ultralytics`, `transformers`, `streamlit`, `opencv-python`, `numpy`, `matplotlib`, `scikit-learn`, `pandas`, `pillow`
- Install via:
  ```bash
  pip install -r requirements.txt
  ```

## Example
Upload a drone video to detect vehicles and segment landscapes. Results include annotated frames, percentage breakdowns, and detection charts.

## Contributing
Contributions are welcome! Please:
1. Fork the repository.
2. Create a feature branch (`git checkout -b feature-name`).
3. Commit changes (`git commit -m "Add feature"`).
4. Push to the branch (`git push origin feature-name`).
5. Open a pull request.

## License
[MIT License](LICENSE)
