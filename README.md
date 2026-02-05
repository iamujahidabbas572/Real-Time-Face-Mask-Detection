# Real-Time Face Mask Detection

This repository contains a real-time face mask detection application. The project utilizes a pre-trained MobileNetV2 model for image classification and OpenCV for face detection. It features a lightweight web interface built with Flask that streams video from your local webcam and processes it frame-by-frame to determine whether individuals are wearing face masks correctly.

## Features

- **Real-Time Detection:** Captures webcam feed and processes it on the fly.
- **Three Classifications:** Can classify faces into three categories:
  - `with_mask`
  - `without_mask`
  - `mask_weared_incorrect`
- **Web Interface:** Streams the processed video feed with bounding boxes and labels to a browser using Flask.

## Project Structure

- `app.py`: The main Flask application that handles video streaming and model inference.
- `FaceMaskDetection.ipynb`: Jupyter Notebook likely containing the model training or exploratory data analysis process.
- `mobilenetv2_final_model.h5`: The trained MobileNetV2 model used for inference.
- `face mask detection.mp4`: A sample video for demonstration purposes.

## Installation

1. Clone this repository (or download the files).
2. Ensure you have Python installed.
3. Install the required dependencies:
   ```bash
   pip install Flask opencv-python numpy tensorflow
   ```

## Usage

1. Run the Flask application:
   ```bash
   python app.py
   ```
2. Open your web browser and navigate to `http://localhost:5000` (or `http://127.0.0.0:5000`).
3. Allow the browser to access your webcam. You should see the live video feed with face mask detection overlays.
