# app.py

from flask import Flask, render_template_string, Response
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load the trained model
model = load_model('mobilenetv2_final_model.h5')
class_labels = ['mask_weared_incorrect', 'with_mask', 'without_mask']

# Initialize Flask app
app = Flask(__name__)

# HTML template as a string
HTML_PAGE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Face Mask Detection</title>
</head>
<body>
    <h1>Real-time Face Mask Detection</h1>
    <img src="{{ url_for('video_feed') }}" width="720" height="540">
</body>
</html>
'''

# Function to preprocess face
def preprocess_face(face):
    face = cv2.resize(face, (224, 224))
    face = face.astype("float") / 255.0
    face = img_to_array(face)
    face = np.expand_dims(face, axis=0)
    return face

# Generator function to stream frames from webcam
def generate_frames():
    cap = cv2.VideoCapture(0)  # Use default webcam
    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            preprocessed = preprocess_face(face)
            pred = model.predict(preprocessed)[0]
            class_id = np.argmax(pred)
            label = class_labels[class_id]

            color = (0, 255, 0) if label == 'with_mask' else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

# Flask routes
@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# Run the app locally
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
