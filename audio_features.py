# scripts/audio_features.py
import numpy as np
import librosa
from pathlib import Path

SR = 16000
N_MFCC = 20
N_FFT = 2048
HOP_LENGTH = 512
MAX_DURATION = 45

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEAM_DIR = PROJECT_ROOT / "DEAM_data"
AUDIO_DIR = DEAM_DIR / "DEAM_audio" / "MEMD_audio"
CACHE_DIR = DEAM_DIR / "cache"
CACHE_FILE = CACHE_DIR / "features_mfcc.npz"


def extract_features(audio_path: str):
    try:
        y, sr = librosa.load(audio_path, sr=SR, mono=True, duration=MAX_DURATION)
    except Exception as e:
        print(f"  ! load error ({audio_path}): {e}")
        return None
    if len(y) == 0:
        return None
    mfcc     = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta    = librosa.feature.delta(mfcc)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP_LENGTH)
    rolloff  = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=HOP_LENGTH)
    zcr      = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    rms      = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
    return np.concatenate([
        mfcc.mean(axis=1),     mfcc.std(axis=1),
        delta.mean(axis=1),    delta.std(axis=1),
        centroid.mean(axis=1), centroid.std(axis=1),
        rolloff.mean(axis=1),  rolloff.std(axis=1),
        zcr.mean(axis=1),      zcr.std(axis=1),
        rms.mean(axis=1),      rms.std(axis=1),
    ]).astype(np.float32)


def build_cache():
    CACHE_DIR.mkdir(exist_ok=True)
    mp3s = sorted(AUDIO_DIR.glob("*.mp3"), key=lambda p: int(p.stem))
    total = len(mp3s)
    print(f"Извлекаю признаки из {total} MP3 (первый запуск — долго)...")
    song_ids, rows = [], []
    for i, mp3 in enumerate(mp3s, 1):
        feat = extract_features(str(mp3))
        if feat is not None:
            song_ids.append(int(mp3.stem))
            rows.append(feat)
        if i % 100 == 0 or i == total:
            print(f"  {i}/{total}")
    song_ids = np.array(song_ids)
    feats = np.array(rows)
    np.savez_compressed(CACHE_FILE, song_ids=song_ids, features=feats)
    return song_ids, feats


def load_or_build_cache():
    if CACHE_FILE.exists():
        d = np.load(CACHE_FILE)
        return d["song_ids"], d["features"]
    return build_cache()

# ← добавьте этот блок
if __name__ == "__main__":
    ids, feats = load_or_build_cache()
    print(f"Готово: {len(ids)} песен, матрица признаков {feats.shape}")