"""
Эмоциональный поиск ближайших песен DEAM к заданному аудио.

Результаты каждого прогона сохраняются в:
    emo_class/<stem>_<YYYYMMDD_HHMMSS>/
        ├── <stem>.wav        # копия входа
        ├── report.json       # метрики + топ-K
        └── sounds/           # копии mp3 из DEAM
            └── <song_id>.mp3
"""
import sys
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_features import (
    load_or_build_cache, extract_features,
    PROJECT_ROOT, DEAM_DIR, AUDIO_DIR,
)

# ---------- Пути ----------
ANN_DIR       = DEAM_DIR / "DEAM_Annotations" / "annotations" / \
                "annotations averaged per song" / "song_level"
DEFAULT_TEST  = PROJECT_ROOT / "test_16k.wav"
EMO_CLASS_DIR = PROJECT_ROOT / "emo_class"     # ← папка для результатов
TOP_K         = 5                              # сколько ближайших песен ищем


def load_annotations() -> pd.DataFrame:
    df = pd.concat([
        pd.read_csv(ANN_DIR / "static_annotations_averaged_songs_1_2000.csv"),
        pd.read_csv(ANN_DIR / "static_annotations_averaged_songs_2000_2058.csv"),
    ], ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[["song_id", "valence_mean", "arousal_mean"]].dropna()
    df["song_id"] = df["song_id"].astype(int)
    return df


def create_run_dir(test_path: Path) -> Path:
    """Создаёт emo_class/<stem>_<timestamp>/ (с защитой от коллизий)."""
    EMO_CLASS_DIR.mkdir(exist_ok=True)
    base = f"{test_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = EMO_CLASS_DIR / base
    if run_dir.exists():
        run_dir = EMO_CLASS_DIR / f"{base}_{datetime.now().strftime('%f')}"
    run_dir.mkdir()
    return run_dir


def save_report(run_dir: Path, test_path: Path, v_pred: float, a_pred: float,
                cv_v: float, cv_a: float, top_matches: list,
                n_songs: int, n_features: int) -> Path:
    report = {
        "test_file":  test_path.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": {
            "type":          "RandomForestRegressor",
            "n_estimators":  200,
            "n_features":    n_features,
            "n_training":    n_songs,
            "feature_set":   "MFCC(20)+delta + spectral_centroid/rolloff + zcr + rms (mean+std)",
            "cv_r2":         {"valence": round(cv_v, 4), "arousal": round(cv_a, 4)},
        },
        "predicted": {
            "valence": round(v_pred, 4),
            "arousal": round(a_pred, 4),
        },
        "top_matches": top_matches,
    }
    path = run_dir / "report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return path


def main():
    # 0. Входной файл: аргумент или test.wav по умолчанию
    test_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_TEST
    if not test_path.exists():
        raise FileNotFoundError(f"Не найден входной файл: {test_path}")

    # 1. Признаки и метки
    song_ids, X_all = load_or_build_cache()
    labels = load_annotations()
    print(f"Признаков: {X_all.shape[0]}, меток: {len(labels)}")

    feat_df = pd.DataFrame(X_all)
    feat_df["song_id"] = song_ids
    merged = feat_df.merge(labels, on="song_id")
    print(f"Песен с аудио+метками: {len(merged)}")

    X   = merged.drop(columns=["song_id", "valence_mean", "arousal_mean"]).values
    y_v = merged["valence_mean"].values
    y_a = merged["arousal_mean"].values

    # 2. Стандартизация
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # 3. Кросс-валидация + финальное обучение
    base_v = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    base_a = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    cv_v = cross_val_score(base_v, Xs, y_v, cv=5, scoring="r2").mean()
    cv_a = cross_val_score(base_a, Xs, y_a, cv=5, scoring="r2").mean()
    print(f"CV R²: valence={cv_v:.3f}   arousal={cv_a:.3f}")

    reg_v = base_v.fit(Xs, y_v)
    reg_a = base_a.fit(Xs, y_a)

    # 4. Предсказание V/A для входа
    test_feat = extract_features(str(test_path))
    if test_feat is None:
        raise RuntimeError(f"Не удалось извлечь признаки из {test_path}")
    test_s = scaler.transform(test_feat.reshape(1, -1))
    v_pred = float(reg_v.predict(test_s)[0])
    a_pred = float(reg_a.predict(test_s)[0])
    print(f"\n{test_path.name} → predicted "
          f"valence={v_pred:.2f}, arousal={a_pred:.2f}")

    # 5. Топ-K ближайших в (V, A)
    va_all = np.stack([y_v, y_a], axis=1)
    dists  = np.linalg.norm(va_all - np.array([v_pred, a_pred]), axis=1)
    top_idx = np.argsort(dists)[:TOP_K]

    top_matches = []
    print(f"\n=== Топ-{TOP_K} песен, ближайших по эмоциям ===")
    for rank, i in enumerate(top_idx, 1):
        sid = int(merged.iloc[i]["song_id"])
        entry = {
            "rank":        rank,
            "song_id":     sid,
            "valence":     round(float(y_v[i]), 4),
            "arousal":     round(float(y_a[i]), 4),
            "distance":    round(float(dists[i]), 4),
            "source_mp3":  f"DEAM_data/DEAM_audio/MEMD_audio/{sid}.mp3",
            "copied_to":   f"sounds/{sid}.mp3",
        }
        top_matches.append(entry)
        print(f"  {rank}. song_id={sid:4d}  V={y_v[i]:.2f}  "
              f"A={y_a[i]:.2f}  dist={dists[i]:.3f}")

    # 6. Сохраняем всё в emo_class/<stem>_<timestamp>/
    run_dir = create_run_dir(test_path)
    print(f"\nСоздаю папку прогона: {run_dir.relative_to(PROJECT_ROOT)}")

    # 6.1 — копия входного файла
    shutil.copy2(test_path, run_dir / test_path.name)
    print(f"  [copy] {test_path.name} → {run_dir.name}/{test_path.name}")

    # 6.2 — папка sounds/ с топ-K mp3
    sounds_dir = run_dir / "sounds"
    sounds_dir.mkdir()
    for entry in top_matches:
        src = AUDIO_DIR / f"{entry['song_id']}.mp3"
        if src.exists():
            shutil.copy2(src, sounds_dir / src.name)
            print(f"  [copy] {src.name} → {run_dir.name}/sounds/{src.name}")
        else:
            print(f"  [skip] {src} не найден!")
            entry["copied_to"] = None

    # 6.3 — report.json
    report_path = save_report(
        run_dir, test_path, v_pred, a_pred, cv_v, cv_a,
        top_matches, len(merged), X.shape[1],
    )
    print(f"  [json] report.json → {report_path.relative_to(PROJECT_ROOT)}")

    print(f"\n✓ Готово. Результаты в: {run_dir}")


if __name__ == "__main__":
    main()