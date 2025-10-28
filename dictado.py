import sounddevice as sd
import numpy as np
import queue
import threading
import whisper
import time
from scipy.io.wavfile import write

# Configuración
CHUNK_DUR = 2       # segundos por bloque
FS = 16000          # frecuencia de muestreo
model = whisper.load_model("tiny")  # o "base" si tu CPU es potente

audio_queue = queue.Queue()
print("🎙️ Iniciando micrófono... ()")

def grabar_audio():
    """Graba audio continuamente y lo mete en una cola."""
    def callback(indata, frames, time_, status):
        if status:
            print(status)
        audio_queue.put(indata.copy())

    with sd.InputStream(samplerate=FS, channels=1, callback=callback):
        while True:
            time.sleep(0.1)

def procesar_audio():
    """Procesa el audio en trozos y los transcribe."""
    buffer = np.zeros((0, 1), dtype=np.float32)
    while True:
        while not audio_queue.empty():
            data = audio_queue.get()
            buffer = np.concatenate((buffer, data))
        # Si tenemos más de CHUNK_DUR segundos de audio, procesar
        if len(buffer) >= FS * CHUNK_DUR:
            chunk = buffer[:int(FS * CHUNK_DUR)]
            buffer = buffer[int(FS * CHUNK_DUR):]
            # Guardar temporalmente
            write("temp.wav", FS, (chunk * 32767).astype(np.int16))
            # Transcribir
            result = model.transcribe("temp.wav", language="es")
            print("(habla)=", result["text"].strip())

# Hilos: grabación + procesamiento simultáneos
threading.Thread(target=grabar_audio, daemon=True).start()
procesar_audio()
