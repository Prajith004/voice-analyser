import streamlit as st
import whisper
from transformers import pipeline
from streamlit_mic_recorder import mic_recorder
import numpy as np
import os
import subprocess
import librosa

# -------------------------------
# CONFIG
# -------------------------------
RAW_AUDIO_PATH = "./recording.webm"
TEMP_AUDIO_FILE_PATH = "./output.wav"
MIN_WAV_SIZE_BYTES = 30000  # ~0.3 sec minimum safeguard

st.set_page_config(page_title="Speech Emotion Analyzer", page_icon="🎤", layout="centered")
st.title("🎤 Speech → Emotion + Stress Analyzer")
st.caption("Transcribes your speech and predicts emotions + stress based on both **words** and **voice tone**.")

# -------------------------------
# MODEL LOADING (Cached)
# -------------------------------
@st.cache_resource
def load_whisper_model():
    return whisper.load_model("small")

@st.cache_resource
def load_emotion_pipeline():
    return pipeline(
        "text-classification",
        model="SamLowe/roberta-base-go_emotions",
        framework="pt",
        top_k=None
    )

model = load_whisper_model()
emotion_pipe = load_emotion_pipeline()
st.success(" Models Loaded: Whisper (small) + GoEmotions")

# -------------------------------
# EMOJI MAP
# -------------------------------
def get_sentiment_emoji(sentiment):
    emoji_mapping = {
        "disappointment": "😞",
        "sadness": "😢",
        "annoyance": "😠",
        "neutral": "😐",
        "disapproval": "👎",
        "realization": "😮",
        "nervousness": "😬",
        "approval": "👍",
        "joy": "😄",
        "anger": "😡",
        "embarrassment": "😳",
        "caring": "🤗",
        "remorse": "😔",
        "disgust": "🤢",
        "grief": "😥",
        "confusion": "😕",
        "relief": "😌",
        "desire": "😍",
        "admiration": "👏",
        "optimism": "😊",
        "fear": "😨",
        "love": "❤️",
        "excitement": "🎉",
        "curiosity": "🤔",
        "amusement": "😂",
        "surprise": "😲",
        "gratitude": "🙏",
        "pride": "🦁",
    }
    return emoji_mapping.get(sentiment, "🧠")

# -------------------------------
# AUDIO: SAVE + CONVERT (Improved)
# -------------------------------
def save_raw_audio(audio_dict, raw_path=RAW_AUDIO_PATH):
    """Save mic_recorder bytes exactly as received (usually webm/opus)."""
    with open(raw_path, "wb") as f:
        f.write(audio_dict["bytes"])
    return raw_path

def convert_to_wav(input_path, output_wav=TEMP_AUDIO_FILE_PATH, boost=False):
    """
    Convert browser audio (webm/ogg/opus) -> WAV (mono, 16kHz)
    Adds audio cleaning filters to improve clarity:
    - highpass: remove low rumble
    - lowpass: remove harsh hiss
    - loudnorm: normalize speech loudness

    boost=True will increase volume further.
    """
    if boost:
        audio_filter = "volume=3,highpass=f=80,lowpass=f=8000,loudnorm"
    else:
        audio_filter = "highpass=f=80,lowpass=f=8000,loudnorm"

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-af", audio_filter,
        "-ar", "16000",
        "-ac", "1",
        output_wav
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0, result.stderr

def ffmpeg_exists():
    """Check if ffmpeg is installed."""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        return True
    except Exception:
        return False

# -------------------------------
# WHISPER TRANSCRIPTION
# -------------------------------
def transcribe_audio(filepath):
    result = model.transcribe(filepath, fp16=False)
    text = result.get("text", "").strip()
    lang = result.get("language", "unknown")
    return text, lang

# -------------------------------
# TEXT EMOTION TOP-K
# -------------------------------
def analyze_emotions_topk(text, top_k=5):
    if not text or len(text.strip()) == 0:
        return []

    results = emotion_pipe(text)

    if isinstance(results, list) and len(results) > 0 and isinstance(results[0], list):
        results = results[0]

    results = sorted(results, key=lambda x: x["score"], reverse=True)
    return results[:top_k]

# -------------------------------
# VOICE STRESS FEATURES
# -------------------------------
def extract_stress_features(wav_path):
    y, sr = librosa.load(wav_path, sr=None)

    if y is None or len(y) < sr * 0.25:
        return {"rms": 0.0, "pitch_mean": 0.0, "pitch_std": 0.0, "tempo": 0.0}

    rms = float(np.mean(librosa.feature.rms(y=y)))

    f0 = librosa.yin(y, fmin=50, fmax=400, sr=sr)
    f0 = f0[np.isfinite(f0)]
    pitch_mean = float(np.mean(f0)) if len(f0) > 0 else 0.0
    pitch_std = float(np.std(f0)) if len(f0) > 0 else 0.0

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = float(librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0])

    return {"rms": rms, "pitch_mean": pitch_mean, "pitch_std": pitch_std, "tempo": tempo}

def stress_score_from_audio(features):
    rms = features["rms"]
    pitch_mean = features["pitch_mean"]
    pitch_std = features["pitch_std"]
    tempo = features["tempo"]

    rms_n = min(max((rms - 0.02) / 0.08, 0), 1)
    pitch_n = min(max((pitch_mean - 100) / 150, 0), 1)
    var_n = min(max(pitch_std / 50, 0), 1)
    tempo_n = min(max((tempo - 80) / 80, 0), 1)

    stress = 0.35 * rms_n + 0.25 * pitch_n + 0.20 * var_n + 0.20 * tempo_n
    return float(min(max(stress, 0), 1))

# -------------------------------
# FUSION LOGIC
# -------------------------------
def final_feeling_label(top_emotions, stress_score):
    if not top_emotions:
        return "High stress / nervousness 😬" if stress_score > 0.65 else "Neutral 😐"

    top_label = top_emotions[0]["label"]
    top_score = float(top_emotions[0]["score"])
    emoji = get_sentiment_emoji(top_label)

    if stress_score > 0.75:
        return "High stress / nervousness 😬"
    elif stress_score > 0.50 and top_label in ["neutral", "realization", "approval", "curiosity"]:
        return "Mild stress 😬"
    else:
        return f"{top_label} {emoji} (text confidence {top_score:.2f})"

def explain_prediction(top_emotions, stress):
    if stress > 0.75:
        return "Your voice sounded tense (higher intensity / pitch variation)."
    if top_emotions and float(top_emotions[0]["score"]) > 0.70:
        return "Your words strongly match this emotion."
    if top_emotions:
        return "Your speech has mixed signals, so the prediction is moderate."
    return "Not enough text detected, so the prediction is mostly based on voice tone."

# -------------------------------
# UI: RECORDING
# -------------------------------
st.subheader(" Record your voice")

if not ffmpeg_exists():
    st.error(" ffmpeg not found! Install it using:\n\n`sudo apt install ffmpeg`")
    st.stop()

boost_volume = st.checkbox(" Boost volume (3x louder)", value=True)

audio = mic_recorder(start_prompt="⏺️ Start", stop_prompt="⏹️ Stop", key="recorder")

if audio:
    st.write(f" Raw recorded bytes: **{len(audio['bytes'])} bytes**")

    # Save raw webm
    save_raw_audio(audio, RAW_AUDIO_PATH)
    st.success(" Raw recording saved as recording.webm")

    #  Play raw recording
    st.write(" Raw Audio Playback (recording.webm)")
    st.audio(RAW_AUDIO_PATH)

    # Convert to wav with clarity filters
    ok, ffmpeg_err = convert_to_wav(RAW_AUDIO_PATH, TEMP_AUDIO_FILE_PATH, boost=boost_volume)

    if not ok:
        st.error(" ffmpeg conversion failed.")
        st.code(ffmpeg_err)
        st.stop()

    if not os.path.exists(TEMP_AUDIO_FILE_PATH):
        st.error(" WAV not created. Try again.")
        st.stop()

    wav_size = os.path.getsize(TEMP_AUDIO_FILE_PATH)
    st.success(f" Clean WAV Ready: {TEMP_AUDIO_FILE_PATH} ({wav_size} bytes)")

    if wav_size < MIN_WAV_SIZE_BYTES:
        st.warning(" Audio too small / silent. Speak for 3–5 seconds and try again.")

    # Play converted wav
    st.write(" Cleaned WAV Playback (output.wav)")
    st.audio(TEMP_AUDIO_FILE_PATH, format="audio/wav")

# -------------------------------
# UI: ANALYZE BUTTON
# -------------------------------
col1, col2 = st.columns([1, 1])
with col1:
    top_k = st.slider("Top emotions to show", min_value=3, max_value=10, value=5)

with col2:
    show_debug = st.checkbox("Show debug audio features", value=False)

if st.button(" Analyze My Speech"):
    if not os.path.exists(TEMP_AUDIO_FILE_PATH) or os.path.getsize(TEMP_AUDIO_FILE_PATH) < MIN_WAV_SIZE_BYTES:
        st.error("No valid WAV audio found. Record again (speak louder & longer).")
        st.stop()

    st.info("Transcribing audio...")
    text, lang = transcribe_audio(TEMP_AUDIO_FILE_PATH)

    st.subheader(" Transcription")
    if text:
        st.write(text)
        st.caption(f" Detected Language: **{lang}**")
    else:
        st.warning("Couldn’t detect speech clearly. Try speaking louder & closer to the mic.")

    st.subheader(" Text Emotion (GoEmotions)")
    top_emotions = analyze_emotions_topk(text, top_k=top_k)

    if top_emotions:
        for item in top_emotions:
            label = item["label"]
            score = float(item["score"])
            emoji = get_sentiment_emoji(label)
            st.write(f"**{label}** {emoji} — {score:.2f}")
            st.progress(min(int(score * 100), 100))
    else:
        st.write("No emotion detected from text.")

    st.subheader("🧠 Voice Stress Meter")
    features = extract_stress_features(TEMP_AUDIO_FILE_PATH)
    stress = stress_score_from_audio(features)

    st.write(f"Stress Score: **{stress:.2f}**")
    st.progress(int(stress * 100))

    if stress > 0.75:
        st.error("High stress detected 😬")
    elif stress > 0.50:
        st.warning("Mild stress detected 😐")
    else:
        st.success("Voice sounds calm 👍")

    if show_debug:
        st.caption(
            f"Energy(RMS)={features['rms']:.4f} | "
            f"PitchMean={features['pitch_mean']:.1f}Hz | "
            f"PitchSTD={features['pitch_std']:.1f} | "
            f"Tempo={features['tempo']:.1f}"
        )

    st.subheader("✅ Final Combined Prediction")
    final_mood = final_feeling_label(top_emotions, stress)
    st.write(f"### {final_mood}")
    st.info(explain_prediction(top_emotions, stress))

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown("Whisper Model by [OpenAI](https://github.com/openai/whisper)")
st.caption(" Emotion detection is an estimate, not medical advice.")
