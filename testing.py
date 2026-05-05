import sounddevice as sd
import numpy as np

DEVICE_ID = 11
SAMPLE_RATE = 48000

print("Using device:", sd.query_devices())
print("Listening... Press Ctrl+C to stop")

while True:
    audio = sd.rec(
        int(SAMPLE_RATE * 0.2),
        samplerate=SAMPLE_RATE,
        channels=2,
        dtype="float32",
        device=DEVICE_ID
    )
    sd.wait()

    volume = np.sqrt(np.mean(audio ** 2))  # RMS loudness
    peak = np.max(np.abs(audio))

    print(f"RMS: {volume:.6f} | Peak: {peak:.6f}")