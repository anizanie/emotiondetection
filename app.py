from flask import Flask, render_template, jsonify, request
import cv2
import numpy as np
import os
import logging
import traceback
import base64
import io
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd

matplotlib.use('Agg')  # Prevent Tkinter error
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Simple logging setup
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

print("Current Working Directory:", os.getcwd())

# Global variables
emotion_model = None
gender_model = None
face_cascade = None

# Emotion categories from fer2013 dataset
emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
malay_emotions = ['Marah', 'Jijik', 'Takut', 'Gembira', 'Neutral', 'Sedih', 'Terkejut']

# Statistics counters
emotion_counts = {emotion: 0 for emotion in emotions}
gender_counts = {'male': 0, 'female': 0}


def load_all_models():
    """Load all models from the local models/ folder (relative paths)."""
    global emotion_model, gender_model, face_cascade

    print("Loading models...")

    # Load emotion model
    emotion_file = os.path.join('models', 'best_emotion_model.h5')
    try:
        emotion_model = load_model(emotion_file, compile=False)
        print("Emotion model loaded - Input:", emotion_model.input_shape)
    except Exception as e:
        print("Error loading emotion model:", e)
        return False

    # Load gender model (optional)
    gender_file = os.path.join('models', 'Gender_model.h5')
    if os.path.exists(gender_file):
        print("Gender model file found:", gender_file)
        try:
            gender_model = load_model(gender_file, compile=False)
            print("Gender model loaded - Input:", gender_model.input_shape)
        except Exception as e:
            print("Error loading gender model:", e)
    else:
        print("Gender model file NOT found:", gender_file)

    # Load face detector
    cascade_file = os.path.join('models', 'haarcascade_frontalface_default.xml')
    try:
        face_cascade = cv2.CascadeClassifier(cascade_file)
        if face_cascade.empty():
            print("Error: Face detector failed to load")
            return False
        print("Face detector loaded")
    except Exception as e:
        print("Error loading face detector:", e)
        return False

    return True


def detect_emotion_simple(face_image):
    """Simple emotion detection function with corrected preprocessing."""
    try:
        gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY) if len(face_image.shape) == 3 else face_image
        resized_face = cv2.resize(gray_face, (48, 48))
        resized_face = cv2.GaussianBlur(resized_face, (3, 3), 0)

        face_array = np.expand_dims(resized_face, axis=-1)
        face_array = np.expand_dims(face_array, axis=0)
        face_array = face_array / 255.0

        prediction = emotion_model.predict(face_array, verbose=0)
        emotion_index = np.argmax(prediction[0])
        confidence = float(prediction[0][emotion_index] * 100)

        emotion_name = emotions[emotion_index]
        emotion_malay = malay_emotions[emotion_index]
        emotion_probs = {emotion: float(prediction[0][i] * 100) for i, emotion in enumerate(emotions)}

        print(f"Detected: {emotion_name} ({confidence:.1f}%)")

        return emotion_name, emotion_malay, confidence, emotion_probs

    except Exception as e:
        print("Error in emotion detection:", e)
        return "unknown", "Tidak Diketahui", 0.0, {}


def detect_gender_simple(face_image):
    """Simple gender detection function."""
    if gender_model is None:
        return "unknown", "Tidak Diketahui"

    try:
        resized_face = cv2.resize(face_image, (256, 256))
        rgb_face = cv2.cvtColor(resized_face, cv2.COLOR_BGR2RGB) if len(resized_face.shape) == 3 else cv2.cvtColor(resized_face, cv2.COLOR_GRAY2RGB)

        face_array = img_to_array(rgb_face)
        face_array = np.expand_dims(face_array, axis=0)
        face_array = face_array / 255.0

        prediction = gender_model.predict(face_array, verbose=0)
        gender_value = np.argmax(prediction[0])

        return ("male", "Lelaki") if gender_value == 1 else ("female", "Perempuan")

    except Exception as e:
        print("Error in gender detection:", e)
        return "unknown", "Tidak Diketahui"


# Flask routes
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/demo')
def demo():
    return render_template('demo.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/gender_analysis')
def gender_analysis():
    emotion = request.args.get('emotion', 'surprise').lower()
    gender = request.args.get('gender', 'female').lower()

    emotion_map = {
        'angry': 'Marah',
        'disgust': 'Jijik',
        'fear': 'Takut',
        'happy': 'Gembira',
        'neutral': 'Neutral',
        'sad': 'Sedih',
        'surprise': 'Terkejut'
    }

    emotion_malay = emotion_map.get(emotion, 'Terkejut')
    gender_malay = 'Lelaki' if gender == 'male' else 'Perempuan'

    return render_template(
        'gender_analysis.html',
        emotion=emotion,
        emotion_malay=emotion_malay,
        gender=gender,
        gender_malay=gender_malay
    )


@app.route('/process_frame', methods=['POST'])
def process_frame():
    """Process camera frame."""
    print("Processing frame...")

    try:
        if not request.json or 'image_data' not in request.json:
            return jsonify({'error': 'No image data'}), 400

        image_data = request.json['image_data'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Cannot decode image'}), 400

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

        print(f"Found {len(faces)} faces")

        results = {'faces': [], 'has_face': False}

        for (x, y, w, h) in faces:
            if w < 100 or h < 100:
                continue  # Skip small faces

            face_roi = frame[y:y + h, x:x + w]

            emotion, emotion_malay, confidence, emotion_probs = detect_emotion_simple(face_roi)
            gender, gender_malay = detect_gender_simple(face_roi)

            if emotion in emotion_counts:
                emotion_counts[emotion] += 1
            if gender in gender_counts:
                gender_counts[gender] += 1

            face_result = {
                'x': int(x),
                'y': int(y),
                'width': int(w),
                'height': int(h),
                'emotion': str(emotion),
                'emotion_malay': str(emotion_malay),
                'emotion_probability': float(confidence),
                'emotion_probabilities': emotion_probs,
                'gender': str(gender),
                'gender_label': str(gender_malay)
            }

            results['faces'].append(face_result)
            results['has_face'] = True

            print(f"Result: {emotion} ({confidence:.1f}%), {gender}")

        return jsonify(results)

    except Exception as e:
        print("Error processing frame:", e)
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/stats')
def get_stats():
    """Get statistics."""
    return jsonify({
        'emotion_stats': emotion_counts,
        'gender_stats': gender_counts
    })


@app.route('/reset_stats')
def reset_stats():
    """Reset all statistics."""
    global emotion_counts, gender_counts
    emotion_counts = {emotion: 0 for emotion in emotions}
    gender_counts = {'male': 0, 'female': 0}
    return jsonify({'status': 'reset'})


@app.route('/generate_charts', methods=['POST'])
def generate_charts():
    print("generate_charts() called")
    emotion_map_malay = {
        'angry': 'Marah',
        'disgust': 'Jijik',
        'fear': 'Takut',
        'happy': 'Gembira',
        'neutral': 'Neutral',
        'sad': 'Sedih',
        'surprise': 'Terkejut'
    }

    data = request.json
    emotions_in = data['emotions']
    genders = data['genders']

    gender_ints = []
    for g in genders:
        if isinstance(g, int):
            gender_ints.append(g)
        elif isinstance(g, str):
            if g.lower() in ['male', '0']:
                gender_ints.append(0)
            elif g.lower() in ['female', '1']:
                gender_ints.append(1)

    emotions_in = [str(e) for e in emotions_in]
    emotions_malay = [emotion_map_malay.get(e.lower(), e) for e in emotions_in]

    df = pd.DataFrame({'frame': range(len(emotions_malay)), 'emotion': emotions_malay})
    df['emotion_code'] = df['emotion'].astype('category').cat.codes
    emotion_labels = df['emotion'].astype('category').cat.categories

    fig1, ax1 = plt.subplots()
    ax1.plot(df['frame'], df['emotion_code'], marker='o', linewidth=1.5)
    ax1.set_yticks(range(len(emotion_labels)))
    ax1.set_yticklabels(emotion_labels)
    ax1.set_title('Emotion Trend')
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Emotion')
    ax1.grid(True)
    buf1 = io.BytesIO()
    plt.savefig(buf1, format='png')
    buf1.seek(0)
    img_base64_1 = base64.b64encode(buf1.read()).decode('utf-8')
    plt.close(fig1)

    gender_labels = ['Lelaki' if g == 0 else 'Perempuan' for g in gender_ints]
    emotion_malay = [emotion_map_malay.get(e.lower(), e) for e in emotions_in]

    df_gender = pd.DataFrame({'gender': gender_labels, 'emotion': emotion_malay})
    gender_emotion_df = df_gender.value_counts().reset_index(name='count')

    pivot = gender_emotion_df.pivot(index='emotion', columns='gender', values='count').fillna(0)
    normalized = pivot.div(pivot.sum(axis=0), axis=1)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    normalized.plot(kind='bar', ax=ax2, color=['blue', 'pink'])
    ax2.set_title('Taburan Keamatan Tindak Balas Emosi Mengikut Jantina')
    ax2.set_ylabel('Kebarangkalian')
    ax2.set_xlabel('Emosi')
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45)
    ax2.legend(title='Jantina')
    plt.tight_layout()

    buf2 = io.BytesIO()
    plt.savefig(buf2, format='png')
    buf2.seek(0)
    img_base64_2 = base64.b64encode(buf2.read()).decode('utf-8')
    plt.close(fig2)

    return jsonify({
        'emotrend_base64': f"data:image/png;base64,{img_base64_1}",
        'gender_base64': f"data:image/png;base64,{img_base64_2}"
    })


@app.route('/test')
def test_models():
    """Test if models are working."""
    results = {}

    if emotion_model:
        try:
            test_input = np.random.random((1, 48, 48, 1))
            pred = emotion_model.predict(test_input, verbose=0)
            results['emotion_model'] = 'Working'
            results['emotion_output'] = str(pred.shape)
        except Exception as e:
            results['emotion_model'] = f'Error: {e}'
    else:
        results['emotion_model'] = 'Not loaded'

    if gender_model:
        try:
            test_input = np.random.random((1, 256, 256, 3))
            pred = gender_model.predict(test_input, verbose=0)
            results['gender_model'] = 'Working'
            results['gender_output'] = str(pred.shape)
        except Exception as e:
            results['gender_model'] = f'Error: {e}'
    else:
        results['gender_model'] = 'Not loaded'

    if face_cascade:
        results['face_detector'] = 'Working'
    else:
        results['face_detector'] = 'Not loaded'

    return jsonify(results)


if __name__ == '__main__':
    print("Starting EmotionIQ...")

    if not load_all_models():
        print("Failed to load models!")
        exit(1)

    if not os.path.exists('templates'):
        os.makedirs('templates')
        print("Created templates folder")

    print("All models loaded successfully!")
    print("Starting server on http://127.0.0.1:5000")
    print("Demo page: http://127.0.0.1:5000/demo")
    print("Test page: http://127.0.0.1:5000/test")

    app.run(debug=True, host='127.0.0.1', port=5000)
