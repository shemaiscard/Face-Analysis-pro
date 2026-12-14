# Face Analysis Pro

A Streamlit app that estimates age, gender, emotion and race for each face in a photo or a live webcam feed. It draws the results on the image, keeps a history of past analyses, and lets you download the annotated picture.

> **Privacy:** everything runs on your machine with DeepFace. No image or video frame is sent to an outside server.

## Features

- **Photo analysis:** upload a JPG or PNG and get age, gender, emotion and race for every face found
- **Webcam mode:** live analysis from your camera through OpenCV (`cv2.VideoCapture`), when the app runs locally
- **Annotated output:** boxes and labels drawn on the image, downloadable as PNG
- **History:** earlier results stay listed during the session

## Tech stack

| Part | Technology |
| --- | --- |
| Language | Python 3.12 or 3.13 (TensorFlow 2.22) |
| UI | Streamlit, streamlit-option-menu |
| Face analysis | DeepFace with its default OpenCV face detector |
| Models | TensorFlow / Keras |
| Image and video | OpenCV, Pillow, NumPy |

`faces.ipynb` is the notebook used to try DeepFace before the app was built.

## Run locally

```bash
git clone https://github.com/shemaiscard/Face-Analysis-pro.git
cd Face-Analysis-pro
pip install -r requirements.txt
streamlit run app.py
```

DeepFace downloads its model weights on the first run, which can take a few minutes.

## How to use

1. Upload an image, or turn on the webcam.
2. Wait for the models to load (first run only).
3. Read the predictions on the image and in the results panel.
4. Download the annotated image if you want to keep it.

## License

MIT License
