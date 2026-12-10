"""
Emotion Map — веб-интерфейс к DEAM.

Запуск:
    python app.py
Затем открыть http://127.0.0.1:5000
"""
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_features import (
    load_or_build_cache, extract_features,
    PROJECT_ROOT, DEAM_DIR, AUDIO_DIR,
)

ANN_DIR    = DEAM_DIR / "DEAM_Annotations" / "annotations" / \
             "annotations averaged per song" / "song_level"
META_CSV   = DEAM_DIR / "metadata" / "metadata.csv"
UPLOAD_DIR = PROJECT_ROOT / "uploads"
ALLOWED_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}
TOP_K      = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 МБ


# ---------- Подготовка данных ----------

def load_annotations() -> pd.DataFrame:
    df = pd.concat([
        pd.read_csv(ANN_DIR / "static_annotations_averaged_songs_1_2000.csv"),
        pd.read_csv(ANN_DIR / "static_annotations_averaged_songs_2000_2058.csv"),
    ], ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[["song_id", "valence_mean", "arousal_mean"]].dropna()
    df["song_id"] = df["song_id"].astype(int)
    return df


def load_titles() -> dict:
    """song_id -> 'Исполнитель — Название' (если metadata.csv на месте)."""
    try:
        meta = pd.read_csv(META_CSV)
        meta.columns = [c.strip().lower() for c in meta.columns]
        out = {}
        for _, r in meta.iterrows():
            out[int(r["song_id"])] = f"{r['artist']} — {r['song_title']}"
        return out
    except Exception:
        return {}


# ---------- «Движок»: модель + база точек ----------

class Engine:
    def __init__(self):
        song_ids, X_all = load_or_build_cache()
        labels = load_annotations()
        self.titles = load_titles()

        feat_df = pd.DataFrame(X_all)
        feat_df["song_id"] = song_ids
        merged = feat_df.merge(labels, on="song_id")
        print(f"Песен с аудио+метками: {len(merged)}")

        X   = merged.drop(columns=["song_id", "valence_mean", "arousal_mean"]).values
        y_v = merged["valence_mean"].values
        y_a = merged["arousal_mean"].values

        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)

        print("Обучаю регрессоры valence/arousal...")
        self.reg_v = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(Xs, y_v)
        self.reg_a = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(Xs, y_a)

        # Все точки DEAM в плоскости V/A
        self.deam_points = []
        for sid, v, a in zip(merged["song_id"].values, y_v, y_a):
            self.deam_points.append({
                "id": int(sid),
                "title": self.titles.get(int(sid), f"song {int(sid)}"),
                "valence": float(v),
                "arousal": float(a),
                "user": False,
            })

        # Пользовательские треки (сессия, не переживает перезапуск)
        self.user_points = []
        self.user_audio = {}   # uid -> Path

    # --- API для фронтенда ---

    def all_points(self):
        return self.deam_points + self.user_points

    def nearest(self, v: float, a: float, k: int = TOP_K):
        pts = self.all_points()
        va = np.array([[p["valence"], p["arousal"]] for p in pts])
        d = np.linalg.norm(va - np.array([v, a]), axis=1)
        order = np.argsort(d)[:k]
        res = []
        for i in order:
            p = dict(pts[i])
            p["distance"] = round(float(d[i]), 4)
            res.append(p)
        return res

    def add_user_song(self, path: Path, orig_name: str):
        feat = extract_features(str(path))
        if feat is None:
            raise RuntimeError("Не удалось извлечь признаки из файла")
        xs = self.scaler.transform(feat.reshape(1, -1))
        v = float(self.reg_v.predict(xs)[0])
        a = float(self.reg_a.predict(xs)[0])

        uid = f"u_{uuid.uuid4().hex[:8]}"
        self.user_audio[uid] = path
        self.user_points.append({
            "id": uid, "title": orig_name,
            "valence": round(v, 4), "arousal": round(a, 4),
            "user": True,
        })
        return self.user_points[-1]

    def user_path(self, uid: str) -> Path | None:
        return self.user_audio.get(uid)


_engine = None

def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine


# ---------- Маршруты ----------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/songs")
def api_songs():
    return jsonify(get_engine().all_points())


@app.route("/api/nearest")
def api_nearest():
    v = float(request.args["v"])
    a = float(request.args["a"])
    k = int(request.args.get("k", TOP_K))
    return jsonify({"click": [v, a], "nearest": get_engine().nearest(v, a, k)})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "Файл не передан"}), 400
    if Path(f.filename).suffix.lower() not in ALLOWED_EXT:
        return jsonify({"error": "Нужен аудиофайл: mp3, wav, flac, ogg, m4a"}), 400

    UPLOAD_DIR.mkdir(exist_ok=True)
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{Path(f.filename).suffix.lower()}"
    f.save(path)
    try:
        point = get_engine().add_user_song(path, f.filename)
    except Exception as e:
        path.unlink(missing_ok=True)
        return jsonify({"error": f"Ошибка обработки аудио: {e}"}), 500

    nearest = get_engine().nearest(point["valence"], point["arousal"], TOP_K)
    # сам загруженный трек тоже попадёт в топ-5 — убираем его дубликат
    nearest = [p for p in nearest if p["id"] != point["id"]][:TOP_K]
    return jsonify({"song": point, "nearest": nearest})


@app.route("/audio/deam/<int:sid>")
def audio_deam(sid):
    src = AUDIO_DIR / f"{sid}.mp3"
    if not src.exists():
        return jsonify({"error": "Файл не найден"}), 404
    return send_file(src, mimetype="audio/mpeg", conditional=True)


@app.route("/audio/user/<uid>")
def audio_user(uid):
    p = get_engine().user_path(uid)
    if p is None or not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    return send_file(p, conditional=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
