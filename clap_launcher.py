import sounddevice as sd
import numpy as np
import subprocess
import webbrowser
import time
from scipy.fft import rfft, rfftfreq

#Check your device id using the testing.py file and set it here choose the one that can differentiate between output sound and input sound and not use the output as the input
#For example the system using the song as the input sound and having an unintended loop. You can also use a different mic if you have one and set that as the input device

DEVICE_ID = 11
SAMPLE_RATE = 48000
GITHUB_URL = "https://github.com/leadervenom"

MUSIC_URL = "https://music.youtube.com/watch?v=2RH5wNL9Cg8&list=RDAMVMo1YjuTtBEXE"

#Clap senseing parameters
#This entirely depends on your mic sensitivity and the environment you are in. You might have to adjust this value based on the clap_feature_lab.py file

# --- CLAP THRESHOLDS (based on your dataset) ---
CLAP_RMS_MIN = 0.00025
CLAP_PEAK_MIN = 0.002

CLAP_CREST_MIN = 6.0

CLAP_ZCR_MIN = 0.16
CLAP_ZCR_MAX = 0.21

CLAP_CENTROID_MIN = 2500
CLAP_CENTROID_MAX = 9000

CLAP_HIGH_RATIO_MIN = 0.28
CLAP_HIGH_RATIO_MAX = 0.45

CLAP_MID_RATIO_MIN = 0.08
CLAP_MID_RATIO_MAX = 0.35

CLAP_LOW_RATIO_MAX = 0.25

CLAP_FLATNESS_MIN = 0.15
CLAP_FLATNESS_MAX = 0.55

CLAP_DURATION_MAX = 0.12
CLAP_ATTACK_MIN = 0.40
CLAP_ATTACK_MAX = 0.75

COOLDOWN_TIME = 1.0



def open_apps():
    print("Clap detected! Setting up environment now...")
    
    #Open vs code
    subprocess.Popen("code", shell=True)
    
    #open github
    webbrowser.open(GITHUB_URL)
    
    #open music
    subprocess.Popen(
        f'start chrome --profile-directory="Default" --app="{MUSIC_URL}"',
        shell=True
    )
    
    
    print("Done")

#This is to take alll inputs
def extract_features(audio, sample_rate):
    audio = audio.flatten()
    audio = audio - np.mean(audio)
    eps = 1e-9

    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))
    crest_factor = peak / (rms + eps)

    zcr = np.mean(np.abs(np.diff(np.sign(audio)))) / 2

    spectrum = np.abs(rfft(audio))
    freqs = rfftfreq(len(audio), 1 / sample_rate)
    total_energy = np.sum(spectrum) + eps

    centroid = np.sum(freqs * spectrum) / total_energy

    high_band = np.sum(spectrum[(freqs >= 2000) & (freqs <= 8000)])
    mid_band = np.sum(spectrum[(freqs >= 1000) & (freqs < 2000)])
    low_band = np.sum(spectrum[(freqs >= 80) & (freqs < 1000)])

    high_ratio = high_band / total_energy
    mid_ratio = mid_band / total_energy
    low_ratio = low_band / total_energy

    spectral_flatness = np.exp(np.mean(np.log(spectrum + eps))) / (np.mean(spectrum) + eps)

    abs_audio = np.abs(audio)
    threshold = max(rms * 3, peak * 0.25)

    above = np.where(abs_audio > threshold)[0]
    if len(above) > 0:
        active_duration = (above[-1] - above[0]) / sample_rate
        attack_time = above[0] / sample_rate
    else:
        active_duration = 0
        attack_time = 1

    return {
        "rms": rms,
        "peak": peak,
        "crest_factor": crest_factor,
        "zero_crossing_rate": zcr,
        "spectral_centroid": centroid,
        "high_freq_ratio": high_ratio,
        "mid_freq_ratio": mid_ratio,
        "low_freq_ratio": low_ratio,
        "spectral_flatness": spectral_flatness,
        "active_duration": active_duration,
        "attack_time": attack_time,
    }

def detecting_clap():
    print("Listening for claps...")
    print("Clap once to start the program sir")
    
    last_clap_time = 0
    
    while True:
        audio = sd.rec(int(SAMPLE_RATE * 0.2), samplerate=SAMPLE_RATE, channels=1, device = DEVICE_ID, dtype="float32")
        
        sd.wait()
        
        features = extract_features(audio, SAMPLE_RATE)
        
        print(
        f"RMS={features['rms']:.5f} | "
        f"Peak={features['peak']:.5f} | "
        f"Crest={features['crest_factor']:.2f} | "
        f"Centroid={features['spectral_centroid']:.0f}Hz | "
        f"Duration={features['active_duration']:.3f}s"
        )
        
        volume = np.max(np.abs(audio))
        print(f"Volume: {volume:.6f}")
        
        current_time = time.time()
        
        if (
            features["rms"] > CLAP_RMS_MIN and
            features["peak"] > CLAP_PEAK_MIN and
            features["crest_factor"] > CLAP_CREST_MIN and

            features["zero_crossing_rate"] > CLAP_ZCR_MIN and
            features["spectral_centroid"] > CLAP_CENTROID_MIN and

            features["high_freq_ratio"] > CLAP_HIGH_RATIO_MIN and
            features["mid_freq_ratio"] < CLAP_MID_RATIO_MAX and
            features["low_freq_ratio"] < CLAP_LOW_RATIO_MAX and

            features["spectral_flatness"] > CLAP_FLATNESS_MIN and

            features["active_duration"] < CLAP_DURATION_MAX and
            features["attack_time"] < CLAP_ATTACK_MAX and

            (current_time - last_clap_time) > COOLDOWN_TIME
        ):
            last_clap_time = current_time
            open_apps()


if __name__ == "__main__":
    detecting_clap()

            
            