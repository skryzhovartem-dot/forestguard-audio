import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile

import librosa
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# Конфигурация модели и порогов чувствительности
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DIRECT_THREAT_CLASSES = {
    "Gunshot, gunfire",
    "Machine gun",
    "Fusillade",
    "Artillery fire",
    "Cap gun",
    "Explosion",
    "Boom",
    "Fireworks",
    "Firecracker",
    "Chainsaw",
    "Power tool",
    "Sawing",
    "Drill",
    "Axe",
    "Chop",
    "Engine",
    "Vehicle",
    "Accelerating, revving, vroom",
    "All-terrain vehicle",
    "Motorcycle",
    "Truck",
    "Helicopter",
}

IMPULSE_PROXY_CLASSES = {
    "Whip",
    "Arrow",
    "Slap, smack",
    "Crack",
}

ALL_THREAT_CLASSES = DIRECT_THREAT_CLASSES | IMPULSE_PROXY_CLASSES

FAUNA_CLASSES = {
    "Bird",
    "Bird vocalization, bird call, bird song",
    "Chirp, tweet",
    "Squawk",
    "Crow",
    "Caw",
    "Owl",
    "Hoot",
    "Duck",
    "Goose",
    "Wild animals",
    "Animal",
    "Frog",
    "Croak",
    "Insect",
    "Cricket",
    "Bee, wasp, etc.",
    "Wolf",
    "Howl",
}


@st.cache_resource
def load_ast_model():
    """Загружает и кэширует модель MIT AST и экстрактор признаков."""
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    clf = AutoModelForAudioClassification.from_pretrained(MODEL_ID).to(DEVICE)
    clf.eval()
    return extractor, clf, clf.config.id2label


def format_threat_label(raw_label: str) -> str:
    """Помечает импульсные прокси-классы как подозрение на выстрел."""
    if raw_label in IMPULSE_PROXY_CLASSES:
        return f"Suspected gunshot / impulse ({raw_label})"
    return raw_label


def load_and_slice_audio(
    file_path: Path,
    target_sr: int = 16000,
    window_sec: float = 5.0,
    hop_sec: float = 2.5,
):
    """Приводит аудио к 16 кГц моно и нарезает на скользящие окна по 5 секунд."""
    y, sr = librosa.load(str(file_path), sr=target_sr, mono=True)
    total_sec = len(y) / sr
    win_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)

    segments = []
    if len(y) <= win_samples:
        padded = np.pad(y, (0, max(0, win_samples - len(y))))
        segments.append((0.0, round(total_sec, 1), padded))
    else:
        start = 0
        while start < len(y):
            end = min(start + win_samples, len(y))
            chunk = y[start:end]
            if len(chunk) < int(1.0 * sr) and segments:
                break
            if len(chunk) < win_samples:
                chunk = np.pad(chunk, (0, win_samples - len(chunk)))
            segments.append((round(start / sr, 1), round(end / sr, 1), chunk))
            if end == len(y):
                break
            start += hop_samples
    return segments, sr


@st.cache_data(ttl=600)
def get_weather_context(lat: float = 43.7, lon: float = 40.2) -> dict:
    """Получает текущую погоду в секторе заповедника через Open-Meteo API."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,wind_speed_10m,precipitation&wind_speed_unit=ms"
    )
    try:
        resp = requests.get(url, timeout=4)
        resp.raise_for_status()
        cur = resp.json().get("current", {})
        return {
            "temperature_c": round(float(cur.get("temperature_2m", 8.5)), 1),
            "wind_speed_ms": round(float(cur.get("wind_speed_10m", 2.4)), 2),
            "precipitation_mm": round(float(cur.get("precipitation", 0.0)), 2),
        }
    except Exception:
        return {"temperature_c": 8.5, "wind_speed_ms": 2.4, "precipitation_mm": 0.0}


def compute_adaptive_threshold(base_threshold: float, weather: dict, is_night: bool) -> float:
    """Адаптирует порог срабатывания под время суток и метеоусловия."""
    threshold = base_threshold
    if is_night:
        threshold -= 0.04
    if weather:
        if weather.get("wind_speed_ms", 0.0) > 6.0:
            threshold += 0.05
        if weather.get("precipitation_mm", 0.0) > 0.5:
            threshold += 0.05
    return round(float(np.clip(threshold, 0.15, 0.65)), 2)


def analyze_audio(
    file_path: Path,
    display_name: str,
    extractor,
    clf,
    id2label: dict,
    weather: dict,
    is_night: bool = False,
    base_threshold: float = 0.25,
    persistent_threshold: float = 0.18,
    short_clip_threshold: float = 0.18,
):
    """Выполняет посегментный инференс MIT AST и формирует сводку по записи."""
    threshold = compute_adaptive_threshold(base_threshold, weather, is_night)
    segments, sr = load_and_slice_audio(file_path)

    rows = []
    fauna_active_windows = 0
    persistent_threat_windows = 0
    detected_species = set()
    peak_threat_score = 0.0
    peak_threat_raw_label = "—"

    for t_start, t_end, chunk in segments:
        inputs = extractor(chunk, sampling_rate=sr, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = clf(**inputs).logits[0]
            probs = torch.sigmoid(logits).cpu().numpy()

        top_idx = int(np.argmax(probs))
        top_label = id2label[top_idx]
        top_prob = float(probs[top_idx])

        threat_scores = {
            id2label[i]: float(probs[i])
            for i in range(len(probs))
            if id2label[i] in ALL_THREAT_CLASSES
        }
        max_threat_label = max(threat_scores, key=threat_scores.get)
        max_threat_val = threat_scores[max_threat_label]

        if max_threat_val >= persistent_threshold:
            persistent_threat_windows += 1

        if max_threat_val > peak_threat_score:
            peak_threat_score = max_threat_val
            peak_threat_raw_label = max_threat_label

        fauna_scores = {
            id2label[i]: float(probs[i])
            for i in range(len(probs))
            if id2label[i] in FAUNA_CLASSES
        }
        max_fauna_label = max(fauna_scores, key=fauna_scores.get)
        max_fauna_val = fauna_scores[max_fauna_label]

        if max_fauna_val >= 0.15:
            fauna_active_windows += 1
            detected_species.add(max_fauna_label)

        rows.append({
            "Интервал": f"{t_start:.1f}–{t_end:.1f} с",
            "Топ-1 класс": top_label,
            "Топ-1 уверенность": round(top_prob, 3),
            "Макс. риск угрозы": round(max_threat_val, 3),
            "Активность фауны": round(max_fauna_val, 3),
        })

    df_windows = pd.DataFrame(rows)
    biodiversity_index = round(fauna_active_windows / max(len(segments), 1), 2)

    is_persistent_threat = persistent_threat_windows >= 2
    is_short_clip_threat = len(segments) == 1 and peak_threat_score >= short_clip_threshold

    if peak_threat_score >= max(threshold + 0.15, 0.45):
        status = "CRITICAL"
    elif peak_threat_score >= threshold or is_persistent_threat or is_short_clip_threat:
        status = "WARNING"
    else:
        status = "NORMAL"

    summary = {
        "file": display_name,
        "status": status,
        "threshold": threshold,
        "peak_threat_class": format_threat_label(peak_threat_raw_label) if status != "NORMAL" else "Нет",
        "peak_threat_score": round(peak_threat_score, 3),
        "persistent_threat_windows": persistent_threat_windows,
        "biodiversity_index": biodiversity_index,
        "detected_fauna": ", ".join(sorted(detected_species)) if detected_species else "Не зафиксирована",
        "weather": weather,
    }
    return df_windows, summary


def build_alert_payload(summary: dict, sector_id: str) -> dict | None:
    """Формирует JSON-уведомление для диспетчера при тревоге."""
    if summary["status"] == "NORMAL":
        return None
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "alert_level": summary["status"],
        "sector_id": sector_id,
        "source_file": summary["file"],
        "detected_threat": summary["peak_threat_class"],
        "peak_confidence": summary["peak_threat_score"],
        "persistent_windows": summary["persistent_threat_windows"],
        "applied_threshold": summary["threshold"],
        "weather_context": summary["weather"],
        "recommended_action": (
            "Немедленный выезд оперативной патрульной группы в сектор"
            if summary["status"] == "CRITICAL"
            else "Проверка сектора по фотоловушкам и повторный акустический замер"
        ),
    }


# =====================================================================
# ИНТЕРФЕЙС STREAMLIT
# =====================================================================
st.set_page_config(page_title="ForestGuard Audio", page_icon="🌲", layout="wide")
st.title("🌲 ForestGuard Audio — Акустический мониторинг экосистем")
st.caption(f"Модель: `{MODEL_ID}` | Устройство: `{DEVICE}`")

with st.sidebar:
    st.header("Параметры мониторинга")
    sector_id = st.text_input("ID лесного сектора", value="Sector-North-04")
    is_night = st.checkbox("Ночной режим (снижение порога на 0.04)", value=False)
    base_threshold = st.slider("Базовый порог угрозы", 0.15, 0.60, 0.25, 0.01)
    persistent_threshold = st.slider("Порог устойчивой угрозы (≥2 окон)", 0.10, 0.45, 0.18, 0.01)

    st.subheader("Координаты для погодного API")
    lat = st.number_input("Широта", value=43.70, format="%.2f")
    lon = st.number_input("Долгота", value=40.20, format="%.2f")

weather = get_weather_context(lat, lon)
st.info(
    f"**Погода в секторе {sector_id}:** {weather['temperature_c']} °C | "
    f"Ветер: {weather['wind_speed_ms']} м/с | Осадки: {weather['precipitation_mm']} мм"
)

extractor, clf, id2label = load_ast_model()

source_mode = st.radio(
    "Источник аудиоданных:",
    ["Выбрать из тестового набора (data/samples/)", "Загрузить свой аудиофайл"],
    horizontal=True,
)

target_path = None
display_name = None
temp_file_path = None

if source_mode == "Выбрать из тестового набора (data/samples/)":
    samples_dir = Path("data/samples")
    audio_exts = {".mp3", ".wav", ".ogg", ".flac"}
    sample_files = (
        sorted(f for f in samples_dir.iterdir() if f.is_file() and f.suffix.lower() in audio_exts)
        if samples_dir.exists()
        else []
    )
    if not sample_files:
        st.warning("Папка `data/samples/` не найдена или пуста.")
    else:
        selected_name = st.selectbox("Выберите аудиозапись:", [f.name for f in sample_files])
        target_path = samples_dir / selected_name
        display_name = selected_name
else:
    uploaded = st.file_uploader(
        "Загрузите аудиозапись (.mp3, .wav, .ogg, .flac)",
        type=["mp3", "wav", "ogg", "flac"],
    )
    if uploaded is not None:
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            temp_file_path = Path(tmp.name)
        target_path = temp_file_path
        display_name = uploaded.name

if target_path and target_path.exists():
    st.audio(str(target_path))

    with st.spinner("Выполняется спектральный анализ MIT AST..."):
        df_win, summary = analyze_audio(
            file_path=target_path,
            display_name=display_name,
            extractor=extractor,
            clf=clf,
            id2label=id2label,
            weather=weather,
            is_night=is_night,
            base_threshold=base_threshold,
            persistent_threshold=persistent_threshold,
            short_clip_threshold=persistent_threshold,
        )

    if temp_file_path and temp_file_path.exists():
        temp_file_path.unlink(missing_ok=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Статус сектора", summary["status"])
    col2.metric("Пиковый риск угрозы", f"{summary['peak_threat_score']:.3f}", f"Порог: {summary['threshold']}")
    col3.metric("Индекс биоразнообразия", f"{summary['biodiversity_index']:.2f}")
    col4.metric("Окон с признаками угрозы", summary["persistent_threat_windows"])

    if summary["status"] == "CRITICAL":
        st.error(f"🚨 КРИТИЧЕСКАЯ ТРЕВОГА: обнаружено **{summary['peak_threat_class']}** (уверенность {summary['peak_threat_score']:.3f})")
    elif summary["status"] == "WARNING":
        st.warning(f"⚠️ ВНИМАНИЕ: зафиксировано **{summary['peak_threat_class']}** (уверенность {summary['peak_threat_score']:.3f})")
    else:
        st.success(f"✅ Угроз не обнаружено. Активность фауны: {summary['detected_fauna']}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_win["Интервал"], y=df_win["Макс. риск угрозы"], mode="lines+markers", name="Риск угрозы", line=dict(color="#ef4444")))
    fig.add_trace(go.Scatter(x=df_win["Интервал"], y=df_win["Активность фауны"], mode="lines+markers", name="Активность фауны", line=dict(color="#22c55e")))
    fig.add_hline(y=summary["threshold"], line_dash="dash", line_color="#dc2626", annotation_text="Порог тревоги")
    fig.update_layout(title=f"Посегментная динамика: {display_name}", xaxis_title="Временное окно", yaxis_title="Вероятность (0–1)", template="plotly_white", height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Детализация по 5-секундным окнам")
    st.dataframe(df_win, use_container_width=True)

    alert_payload = build_alert_payload(summary, sector_id)
    if alert_payload:
        st.subheader("Автоматическое JSON-оповещение для диспетчера")
        st.json(alert_payload)
