# Emotion Detection using CNN

A Flask web app that detects facial emotion (and gender) in real time from a
webcam feed, using a CNN trained on the FER2013 dataset.

## Features
- Real-time face detection (OpenCV Haar cascade)
- Emotion classification: angry, disgust, fear, happy, neutral, sad, surprise
- Optional gender classification
- Emotion/gender trend charts (via `/generate_charts`)
- Malay-language labels alongside English

## Project structure
```
emotion-detection/
├── app.py                   # Flask app (main entry point)
├── requirements.txt
├── models/
│   ├── best_emotion_model.h5
│   ├── Gender_model.h5
│   └── haarcascade_frontalface_default.xml
├── templates/
│   ├── index.html
│   ├── demo.html
│   ├── about.html
│   └── gender_analysis.html
├── notebooks/
│   └── emotion_detection.ipynb   # model training notebook
└── scripts/
    └── debug_emotion.py          # standalone tool for testing model predictions
```

## Setup

1. Clone the repo:
   ```bash
   git clone https://github.com/HazimDeveloper/emotiondetection.git
   cd emotiondetection
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate     # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Run the app:
   ```bash
   python app.py
   ```
   Then open http://127.0.0.1:5000 in your browser.
   - Demo page: http://127.0.0.1:5000/demo
   - Model test page: http://127.0.0.1:5000/test

## Training your own model

The `notebooks/emotion_detection.ipynb` notebook contains the training
pipeline. To retrain:

1. Download the FER2013 dataset from Kaggle:
   https://www.kaggle.com/datasets/msambare/fer2013
2. Place it in a `fer2013/` folder at the project root (this folder is
   git-ignored and not included in the repo due to its size — tens of
   thousands of image files).
3. Run the notebook and export the trained model to `models/best_emotion_model.h5`.

## Debugging model predictions

If the app seems to always predict the same emotion, use the standalone
debug script to test different preprocessing/normalization approaches:
```bash
python scripts/debug_emotion.py
```

## Notes
- `app.py` uses **relative paths** for all models, so it will run correctly
  on any machine as long as you run it from the project root.
- The `models/` folder here is already under GitHub's 100MB file-size limit,
  so no Git LFS is needed for this project.
