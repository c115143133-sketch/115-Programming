"""使用 MediaPipe Pose Landmarker 偵測圖片中的人體骨架。"""

from __future__ import annotations

import io
import shutil
import threading
from pathlib import Path
from urllib.request import urlopen

import streamlit as st
from PIL import Image, ImageDraw


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_PATH = Path.home() / ".cache" / "boby_detect" / "pose_landmarker_lite.task"
MODEL_DOWNLOAD_LOCK = threading.Lock()

# MediaPipe Pose Landmarker 的 33 個地標之間的骨架連線。
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)


def ensure_model_file() -> Path:
    """確保 Pose Landmarker 模型存在；第一次執行時從官方網址下載。"""
    with MODEL_DOWNLOAD_LOCK:
        if MODEL_PATH.is_file():
            return MODEL_PATH

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = MODEL_PATH.with_suffix(".task.download")
        try:
            with urlopen(MODEL_URL, timeout=60) as response:
                with temporary_path.open("wb") as model_file:
                    shutil.copyfileobj(response, model_file)
            temporary_path.replace(MODEL_PATH)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    return MODEL_PATH


def draw_pose(image: Image.Image, landmarks: list) -> Image.Image:
    """將可見的骨架連線與地標畫在圖片上。"""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    line_width = max(2, round(min(width, height) * 0.006))
    radius = max(3, round(min(width, height) * 0.009))

    points: dict[int, tuple[int, int] | None] = {}
    for index, landmark in enumerate(landmarks):
        visible = getattr(landmark, "visibility", 1.0)
        x, y = landmark.x, landmark.y
        if visible < 0.35 or not (0 <= x <= 1 and 0 <= y <= 1):
            points[index] = None
            continue
        points[index] = (round(x * (width - 1)), round(y * (height - 1)))

    for start, end in POSE_CONNECTIONS:
        point_a, point_b = points.get(start), points.get(end)
        if point_a is not None and point_b is not None:
            draw.line((point_a, point_b), fill=(0, 220, 120), width=line_width)

    for point in points.values():
        if point is None:
            continue
        x, y = point
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=(255, 220, 0),
            outline=(20, 20, 20),
            width=max(1, line_width // 2),
        )

    return annotated


@st.cache_data(show_spinner=False)
def detect_pose(image_bytes: bytes) -> tuple[bytes, bool]:
    """偵測骨架並回傳標註後的 PNG 影像及是否找到人體。"""
    import mediapipe as mp
    import numpy as np

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    model_path = ensure_model_file()
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    image_data = np.asarray(image)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_data)
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        annotated = image
        found_pose = False
    else:
        annotated = draw_pose(image, result.pose_landmarks[0])
        found_pose = True

    output = io.BytesIO()
    annotated.save(output, format="PNG")
    return output.getvalue(), found_pose


st.set_page_config(page_title="人體骨架偵測", page_icon="🦴", layout="wide")
st.title("人體骨架偵測")
st.write("載入一張圖片，使用 MediaPipe Pose Landmarker 偵測並標示人體骨架。")

uploaded_file = st.file_uploader(
    "載入圖片",
    type=("jpg", "jpeg", "png", "webp"),
    help="按下按鈕後，從裝置選擇一張圖片。",
)

st.divider()
left_column, right_column = st.columns(2)
left_column.subheader("原始圖片")
right_column.subheader("人體骨架偵測結果")

if uploaded_file is None:
    left_column.info("請使用上方「載入圖片」按鈕選擇圖片。")
    right_column.info("偵測後的圖片會顯示在這裡。")
else:
    image_bytes = uploaded_file.getvalue()
    try:
        original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        left_column.image(original_image, width="stretch")

        with st.spinner("正在載入模型並偵測人體骨架…"):
            annotated_bytes, found_pose = detect_pose(image_bytes)
        right_column.image(annotated_bytes, width="stretch")

        if not found_pose:
            st.warning("這張圖片中沒有偵測到人體；右側顯示未標註的原圖。")
    except ImportError:
        st.error(
            "缺少 MediaPipe 或 NumPy 套件，請在 iem_python conda 環境中安裝後再執行。"
        )
    except Exception as error:
        st.error(f"圖片處理失敗：{error}")
