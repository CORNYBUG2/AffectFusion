import threading
import urllib.request
import cv2
import numpy as np
import sounddevice as sd
import torch
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# --- Config ---
AUDIO_MODEL_ID = "Dpngtm/wav2vec2-emotion-recognition"
SAMPLE_RATE = 16000
WINDOW_SECONDS = 3
AUDIO_RMS_THRESHOLD = 0.015
FUSION_WEIGHTS = (0.65, 0.35)  # (video, audio)
CLASSES = ["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]
# Reorder wav2vec2 [angry, calm, disgust, fearful, happy, sad, surprised] -> CLASSES
AUDIO_TO_VIDEO_IDX = [0, 2, 3, 4, 1, 5, 6]

# --- Load Models ---
fer = HSEmotionRecognizer(model_name="enet_b2_7")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

fe = AutoFeatureExtractor.from_pretrained(AUDIO_MODEL_ID)
audio_model = AutoModelForAudioClassification.from_pretrained(AUDIO_MODEL_ID)
audio_model.eval()

# --- Non-blocking Audio Ring Buffer ---
buf_len = SAMPLE_RATE * WINDOW_SECONDS
audio_buf = np.zeros(buf_len, dtype=np.float32)
buf_lock = threading.Lock()
latest_aud_probs = np.zeros(7, dtype=np.float32)
audio_active = False
running = True


def audio_callback(indata, frames, time_info, status):
    global audio_buf
    mono = indata[:, 0]
    with buf_lock:
        shift = len(mono)
        audio_buf = np.roll(audio_buf, -shift)
        audio_buf[-shift:] = mono


def audio_worker():
    global latest_aud_probs, audio_active
    while running:
        sd.sleep(500)
        with buf_lock:
            wave = audio_buf.copy()

        rms = float(np.sqrt(np.mean(wave ** 2)))
        if rms < AUDIO_RMS_THRESHOLD:
            audio_active = False
            continue

        inputs = fe(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = audio_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].numpy()

        latest_aud_probs = probs[AUDIO_TO_VIDEO_IDX]
        audio_active = True


stream = sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32",
    callback=audio_callback,
)
stream.start()
worker = threading.Thread(target=audio_worker, daemon=True)
worker.start()

# --- Video Loop ---
cap = cv2.VideoCapture(0)
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            rgb_crop = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
            _, vid_probs = fer.predict_emotions(rgb_crop, logits=False)

            if audio_active:
                fused = (
                    FUSION_WEIGHTS[0] * vid_probs
                    + FUSION_WEIGHTS[1] * latest_aud_probs
                )
                mode = "V+A"
            else:
                fused = vid_probs
                mode = "V"

            idx = int(np.argmax(fused))
            label = f"{CLASSES[idx]} {fused[idx]*100:.1f}% [{mode}]"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Multimodal Emotion (HSEmotion + wav2vec2)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    running = False
    worker.join(timeout=1.0)
    stream.stop()
    stream.close()
    cap.release()
    cv2.destroyAllWindows()