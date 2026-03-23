import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
from faster_whisper import WhisperModel
import pyttsx3
import datetime
import threading
import queue
import os

# ==============================
# CONFIG
# ==============================
SAMPLE_RATE = 16000
DURATION = 3
AUDIO_FILE = "temp.wav"

# ==============================
# LOAD WHISPER MODEL (DL)
# ==============================
print("Loading Whisper model...")
model = WhisperModel("base", compute_type="int8")  # use "tiny" if slow
print("Model loaded.\n")

# ==============================
# TTS SETUP (SAFE)
# ==============================
engine = pyttsx3.init()
engine.setProperty('rate', 180)

tts_queue = queue.Queue()

def tts_worker():
    while True:
        text = tts_queue.get()
        if text is None:
            break
        engine.say(text)
        engine.runAndWait()
        tts_queue.task_done()

threading.Thread(target=tts_worker, daemon=True).start()

def speak(text):
    print("Assistant:", text)
    tts_queue.put(text)

# ==============================
# RECORD AUDIO
# ==============================
def record_audio():
    print("\n🎤 Speak...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE,
                   channels=1,
                   dtype='float32')
    sd.wait()
    wav.write(AUDIO_FILE, SAMPLE_RATE, audio)

# ==============================
# TRANSCRIBE (WHISPER)
# ==============================
def transcribe():
    segments, _ = model.transcribe(AUDIO_FILE)

    text = ""
    for seg in segments:
        text += seg.text

    return text.strip().lower()

# ==============================
# COMMAND PROCESSING
# ==============================
def process_command(command):
    print("You said:", command)

    if "yes" in command:
        speak("Confirmed")

    elif "no" in command:
        speak("Cancelled")

    elif "stop" in command:
        speak("Stopping")

    elif "go" in command:
        speak("Starting")

    elif "time" in command:
        t = datetime.datetime.now().strftime("%H:%M")
        speak(f"The time is {t}")

    elif "date" in command:
        d = datetime.datetime.now().strftime("%d %B %Y")
        speak(f"Today is {d}")

    elif "hello" in command or "hi" in command:
        speak("Hello! How can I help you?")

    elif "your name" in command:
        speak("I am your deep learning assistant")

    elif "exit" in command or "bye" in command:
        speak("Goodbye!")
        return False

    elif command == "":
        speak("No speech detected")

    else:
        speak("Command not recognized")

    return True

# ==============================
# MAIN LOOP
# ==============================
def main():
    speak("Deep learning voice assistant started")

    while True:
        record_audio()

        command = transcribe()

        if not process_command(command):
            break

    # Cleanup
    tts_queue.put(None)
    if os.path.exists(AUDIO_FILE):
        os.remove(AUDIO_FILE)

if __name__ == "__main__":
    main()