"""
Debug / sanity-check tool for the emotion model.
Run standalone (not part of the Flask app) to test preprocessing methods
and verify the model responds correctly to webcam input.

Usage:
    python scripts/debug_emotion.py
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import os

# Load model relative to project root
MODEL_PATH = os.path.join('models', 'best_emotion_model.h5')

try:
    model = load_model(MODEL_PATH)
    print("✓ Model loaded successfully")
    print(f"Model input shape: {model.input_shape}")
    print(f"Model output shape: {model.output_shape}")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit(1)


def test_preprocessing_methods(face_image):
    """Test different preprocessing approaches."""
    results = {}

    print("\n=== Testing Current App Method ===")
    try:
        if len(face_image.shape) == 3:
            face_gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_image

        face_resized = cv2.resize(face_gray, (48, 48))
        face_array = face_resized[np.newaxis, :, :, np.newaxis]
        face_array = face_array.astype(np.float32) / 255.0

        print(f"Preprocessed shape: {face_array.shape}")
        print(f"Data range: {face_array.min()} to {face_array.max()}")

        pred = model.predict(face_array, verbose=0)
        results['current_method'] = pred[0]
        print(f"Raw prediction: {pred[0]}")
        print(f"Argmax: {np.argmax(pred[0])}")

    except Exception as e:
        print(f"Error in current method: {e}")

    print("\n=== Testing Reference Code Style ===")
    try:
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image

        roi = cv2.resize(gray, (48, 48))
        input_array = roi[np.newaxis, :, :, np.newaxis].astype(np.float32)

        print(f"Before normalization - shape: {input_array.shape}, range: {input_array.min()} to {input_array.max()}")

        normalized_array = input_array / 255.0
        pred_normalized = model.predict(normalized_array, verbose=0)
        results['reference_normalized'] = pred_normalized[0]
        print(f"Normalized prediction: {pred_normalized[0]}")
        print(f"Normalized argmax: {np.argmax(pred_normalized[0])}")

        pred_raw = model.predict(input_array, verbose=0)
        results['reference_raw'] = pred_raw[0]
        print(f"Raw (0-255) prediction: {pred_raw[0]}")
        print(f"Raw argmax: {np.argmax(pred_raw[0])}")

    except Exception as e:
        print(f"Error in reference method: {e}")

    print("\n=== Testing Different Normalizations ===")
    try:
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY) if len(face_image.shape) == 3 else face_image
        roi = cv2.resize(gray, (48, 48))
        input_array = roi[np.newaxis, :, :, np.newaxis].astype(np.float32)

        normalizations = {
            'divide_by_255': input_array / 255.0,
            'subtract_mean': (input_array - 127.5) / 127.5,
            'standardize': (input_array - np.mean(input_array)) / np.std(input_array),
            'no_normalization': input_array
        }

        for norm_name, norm_array in normalizations.items():
            try:
                pred = model.predict(norm_array, verbose=0)
                results[norm_name] = pred[0]
                print(f"{norm_name}: argmax={np.argmax(pred[0])}, max_prob={np.max(pred[0]):.3f}")
            except Exception as e:
                print(f"Error with {norm_name}: {e}")

    except Exception as e:
        print(f"Error in normalization tests: {e}")

    return results


def analyze_model_predictions():
    """Analyze what the model is actually learning."""
    emotion_categories = ['Angry', 'Disgusted', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    print("\n=== Model Analysis ===")

    test_inputs = {
        'zeros': np.zeros((1, 48, 48, 1), dtype=np.float32),
        'ones': np.ones((1, 48, 48, 1), dtype=np.float32),
        'random_0_1': np.random.random((1, 48, 48, 1)).astype(np.float32),
        'random_0_255': np.random.randint(0, 256, (1, 48, 48, 1)).astype(np.float32),
        'middle_gray': np.full((1, 48, 48, 1), 0.5, dtype=np.float32)
    }

    for test_name, test_input in test_inputs.items():
        try:
            pred = model.predict(test_input, verbose=0)
            predicted_emotion = emotion_categories[np.argmax(pred[0])]
            confidence = np.max(pred[0]) * 100

            print(f"{test_name:15}: {predicted_emotion:10} ({confidence:.1f}%)")
            print(f"                Raw: {pred[0]}")

        except Exception as e:
            print(f"Error testing {test_name}: {e}")


def test_with_webcam():
    """Test with real webcam input."""
    print("\n=== Testing with Webcam ===")

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    emotion_categories = ['Angry', 'Disgusted', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    print("Press 's' to capture and analyze a frame, 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, f"Face {len(faces)}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        cv2.imshow('Webcam Test', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and len(faces) > 0:
            x, y, w, h = faces[0]
            face_roi = frame[y:y + h, x:x + w]

            print(f"\n--- Analyzing captured face ({w}x{h}) ---")
            results = test_preprocessing_methods(face_roi)

            best_method = None
            best_confidence = 0
            best_emotion_idx = 4  # Default to sad

            for method_name, prediction in results.items():
                emotion_idx = np.argmax(prediction)
                confidence = np.max(prediction)
                emotion = emotion_categories[emotion_idx]

                print(f"{method_name:20}: {emotion:10} ({confidence*100:.1f}%)")

                if emotion_idx != 4 and confidence > best_confidence:
                    best_method = method_name
                    best_confidence = confidence
                    best_emotion_idx = emotion_idx

            if best_method:
                print(f"\nBest non-sad prediction: {emotion_categories[best_emotion_idx]} from {best_method}")
            else:
                print(f"\nAll methods predict sad. This suggests model bias or input preprocessing issue.")

    cap.release()
    cv2.destroyAllWindows()


def main():
    print("🔍 Emotion Detection Debugging Tool")
    print("=" * 50)

    analyze_model_predictions()

    choice = input("\nDo you want to test with webcam? (y/n): ")
    if choice.lower() == 'y':
        test_with_webcam()

    print("\n📝 Recommendations:")
    print("1. Check if your model was trained with normalized inputs (0-1) or raw pixels (0-255)")
    print("2. Verify the emotion label order matches your training")
    print("3. Test with different facial expressions to see if model responds")
    print("4. Consider retraining with more balanced dataset if bias persists")


if __name__ == "__main__":
    main()
