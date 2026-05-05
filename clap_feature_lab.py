import sounddevice as sd
import numpy as np
import pandas as pd
from scipy.io.wavfile import write
from scipy.fft import rfft, rfftfreq
from pathlib import Path
import time

SAMPLE_RATE = 44100
DURATION = 0.7
DATA_DIR = Path("clap_dataset")
DATA_DIR.mkdir(exist_ok=True)

CSV_FILE = DATA_DIR / "features.csv"


def list_input_devices():
    print("\nAvailable input devices:\n")
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            print(f"{i}: {d['name']} | inputs: {d['max_input_channels']}")


def record_audio(device_id=None):
    print("Recording...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device_id
    )
    sd.wait()
    return audio.flatten()


def extract_features(audio):
    audio = audio - np.mean(audio)
    eps = 1e-9

    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))
    crest_factor = peak / (rms + eps)

    zcr = np.mean(np.abs(np.diff(np.sign(audio)))) / 2

    spectrum = np.abs(rfft(audio))
    freqs = rfftfreq(len(audio), 1 / SAMPLE_RATE)
    total_energy = np.sum(spectrum) + eps

    centroid = np.sum(freqs * spectrum) / total_energy
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * spectrum) / total_energy)

    cumulative = np.cumsum(spectrum)
    rolloff_index = np.searchsorted(cumulative, 0.85 * cumulative[-1])
    rolloff = freqs[min(rolloff_index, len(freqs) - 1)]

    high_band = np.sum(spectrum[(freqs >= 2000) & (freqs <= 8000)])
    low_band = np.sum(spectrum[(freqs >= 80) & (freqs <= 1000)])
    mid_band = np.sum(spectrum[(freqs >= 1000) & (freqs < 2000)])

    high_ratio = high_band / total_energy
    low_ratio = low_band / total_energy
    mid_ratio = mid_band / total_energy

    spectral_flatness = np.exp(np.mean(np.log(spectrum + eps))) / (np.mean(spectrum) + eps)

    abs_audio = np.abs(audio)
    threshold = max(rms * 3, peak * 0.25)

    above = np.where(abs_audio > threshold)[0]
    if len(above) > 0:
        active_duration = (above[-1] - above[0]) / SAMPLE_RATE
        attack_time = above[0] / SAMPLE_RATE
    else:
        active_duration = 0
        attack_time = DURATION

    return {
        "rms": rms,
        "peak": peak,
        "crest_factor": crest_factor,
        "zero_crossing_rate": zcr,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_rolloff": rolloff,
        "high_freq_ratio": high_ratio,
        "mid_freq_ratio": mid_ratio,
        "low_freq_ratio": low_ratio,
        "spectral_flatness": spectral_flatness,
        "active_duration": active_duration,
        "attack_time": attack_time,
    }


def save_sample(audio, label, sample_id, features):
    wav_path = DATA_DIR / f"{label}_{sample_id}.wav"
    write(wav_path, SAMPLE_RATE, (audio * 32767).astype(np.int16))

    row = {
        "label": label,
        "file": str(wav_path),
        **features
    }

    df = pd.DataFrame([row])

    if CSV_FILE.exists():
        df.to_csv(CSV_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(CSV_FILE, index=False)


def collect_samples(device_id):
    label = input("\nLabel this recording as clap / speech / noise: ").strip().lower()
    count = int(input("How many samples? Example 20: "))

    for i in range(count):
        input(f"\nPress ENTER, then make {label} sound...")
        audio = record_audio(device_id)
        features = extract_features(audio)

        sample_id = int(time.time() * 1000)
        save_sample(audio, label, sample_id, features)

        print("Saved.")
        print(features)


def analyze_benchmark():
    if not CSV_FILE.exists():
        print("No features.csv found yet.")
        return

    df = pd.read_csv(CSV_FILE)

    print("\nAverage features by label:\n")
    print(df.groupby("label").mean(numeric_only=True).round(5))

    print("\nStandard deviation by label:\n")
    print(df.groupby("label").std(numeric_only=True).round(5))

    if "clap" in df["label"].values:
        clap = df[df["label"] == "clap"]

        print("\nSuggested clap benchmark range:\n")
        for col in clap.select_dtypes(include=np.number).columns:
            mean = clap[col].mean()
            std = clap[col].std()
            low = mean - std
            high = mean + std
            print(f"{col}: {low:.5f} to {high:.5f}")


def live_test(device_id):
    print("\nLive feature test. CTRL+C to stop.\n")

    while True:
        audio = record_audio(device_id)
        f = extract_features(audio)

        print(
            f"RMS={f['rms']:.5f} | "
            f"Peak={f['peak']:.5f} | "
            f"Crest={f['crest_factor']:.2f} | "
            f"ZCR={f['zero_crossing_rate']:.3f} | "
            f"Centroid={f['spectral_centroid']:.0f}Hz | "
            f"HighRatio={f['high_freq_ratio']:.3f} | "
            f"Duration={f['active_duration']:.3f}s"
        )


def main():
    list_input_devices()

    device_id = input("\nEnter microphone device number: ").strip()
    device_id = int(device_id) if device_id else None

    while True:
        print("\n1. Collect clap/speech/noise samples")
        print("2. Analyze benchmark")
        print("3. Live feature test")
        print("4. Exit")

        choice = input("\nChoose: ").strip()

        if choice == "1":
            collect_samples(device_id)
        elif choice == "2":
            analyze_benchmark()
        elif choice == "3":
            live_test(device_id)
        elif choice == "4":
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()