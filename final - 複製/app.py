"""上傳式 PoseRank 3D 姿勢檢索介面。"""

from __future__ import annotations

from io import BytesIO
import tempfile
from pathlib import Path

import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

import query as pose_query


BASE_DIR = Path(__file__).resolve().parent
FEATURES_CSV = BASE_DIR / "features.csv"
STUDENT_IMAGES = BASE_DIR / "student" / "images"
FALLBACK_IMAGES = BASE_DIR / "images"
REPOSITORY_IMAGES = BASE_DIR.parent / "final-1" / "images"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

st.set_page_config(
    page_title="PoseRank 3D 姿勢檢索",
    page_icon="🧘",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
      .block-container { max-width: 1480px; padding-top: 1.6rem; padding-bottom: 2.5rem; }
      [data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,128,.18); }
      h1 { letter-spacing: -.025em; }
      div[data-testid="stMetric"] { background: rgba(128,128,128,.06); padding: 12px 16px; border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False, max_entries=128)
def pose_from_upload(contents: bytes, suffix: str) -> tuple[float, ...]:
    """依上傳內容快取骨架特徵，重新執行 UI 時不重跑 MediaPipe。"""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(contents)
            temp_path = Path(temp_file.name)
        return tuple(pose_query.get_pose(temp_path))
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@st.cache_data(show_spinner=False, max_entries=128)
def image_landmarks_from_upload(contents: bytes) -> tuple[tuple[float, float, float], ...]:
    """讀取影像座標，只供預覽骨架疊圖；不參與檢索排序。"""
    with Image.open(BytesIO(contents)) as source:
        rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8)
    if rgb.size == 0:
        return ()

    frame = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb),
    )
    detected = pose_query._build_landmarker(pose_query.PRIMARY_CONF).detect(frame)
    if not detected.pose_landmarks or len(detected.pose_landmarks[0]) != pose_query.NUM_KEYPOINTS:
        return ()
    return tuple(
        (float(point.x), float(point.y), float(pose_query._safe_conf(point)))
        for point in detected.pose_landmarks[0]
    )


@st.cache_data(show_spinner=False, max_entries=64)
def search_cached(
    pose: tuple[float, ...], feature_path: str, feature_mtime_ns: int
) -> tuple[str, ...]:
    """使用 query.py 原有檢索排序；快取鍵包含 features.csv 修改時間。"""
    del feature_mtime_ns
    return tuple(pose_query.search_pose(list(pose), feature_path))


def resolve_image_dir() -> tuple[Path | None, str]:
    if STUDENT_IMAGES.is_dir():
        return STUDENT_IMAGES, "student/images"
    if FALLBACK_IMAGES.is_dir():
        return FALLBACK_IMAGES, "images"
    if REPOSITORY_IMAGES.is_dir():
        return REPOSITORY_IMAGES, "final-1/images"
    return None, "未提供圖庫縮圖"


def safe_thumbnail_path(directory: Path | None, filename: str) -> Path | None:
    if directory is None:
        return None
    root = directory.resolve()
    candidate = (root / filename).resolve()
    if root not in candidate.parents or not candidate.is_file():
        return None
    return candidate


def draw_skeleton(image: Image.Image, points: tuple[tuple[float, float, float], ...]) -> Image.Image:
    """只在查詢預覽上疊加 2D 節點；不改變送入檢索器的 3D 特徵。"""
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    radius = max(3, min(width, height) // 100)
    line_width = max(2, min(width, height) // 180)

    def pixel(point):
        x = int(np.clip(point[0], 0.0, 1.0) * (width - 1))
        y = int(np.clip(point[1], 0.0, 1.0) * (height - 1))
        return x, y

    for start, end in pose_query.LIMB_LINKS:
        a, b = int(start), int(end)
        if points[a][2] >= 0.15 and points[b][2] >= 0.15:
            draw.line((pixel(points[a]), pixel(points[b])), fill=(56, 189, 248), width=line_width)

    for x, y, confidence in points:
        if confidence < 0.15:
            continue
        px, py = pixel((x, y))
        draw.ellipse(
            (px - radius, py - radius, px + radius, py + radius),
            fill=(251, 191, 36),
            outline=(255, 255, 255),
            width=1,
        )
    return canvas


st.title("PoseRank 3D 姿勢檢索")
st.caption("上傳 JPG 或 PNG 查詢圖片；相似姿勢由既有 3D 骨架檢索器排序。")

with st.sidebar:
    st.header("查詢設定")
    top_k_limit = max(1, int(pose_query.TOP_K))
    top_k = st.slider(
        "顯示 Top-K 筆數",
        min_value=1,
        max_value=top_k_limit,
        value=min(12, top_k_limit),
        help=f"最多顯示 {top_k_limit} 筆，不會改變 query.py 的檢索排序。",
    )
    columns_per_row = st.slider("每列結果張數", min_value=1, max_value=6, value=3)
    show_skeleton = st.toggle("顯示骨架節點", value=False, help="只切換查詢圖片預覽，不影響檢索結果。")
    st.divider()
    with st.form("upload_query_form", clear_on_submit=False):
        uploaded_file = st.file_uploader(
            "上傳查詢圖片",
            type=["jpg", "jpeg", "png"],
            help="支援 JPG / PNG，單張上限 20 MB。",
        )
        submitted = st.form_submit_button(
            "開始搜尋相似姿勢",
            type="primary",
            use_container_width=True,
        )

    if st.button("清除目前查詢", use_container_width=True):
        st.session_state.pop("query_image_bytes", None)
        st.session_state.pop("query_image_name", None)
        st.session_state.pop("query_input_error", None)

if submitted:
    if uploaded_file is None:
        st.session_state.pop("query_image_bytes", None)
        st.session_state.pop("query_image_name", None)
        st.session_state["query_input_error"] = "請先上傳 JPG 或 PNG 圖片。"
    else:
        image_bytes = uploaded_file.getvalue()
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            st.session_state.pop("query_image_bytes", None)
            st.session_state.pop("query_image_name", None)
            st.session_state["query_input_error"] = "圖片超過 20 MB，請縮小後再上傳。"
        else:
            st.session_state["query_image_bytes"] = image_bytes
            st.session_state["query_image_name"] = uploaded_file.name
            st.session_state.pop("query_input_error", None)

if not FEATURES_CSV.is_file():
    st.error("找不到 features.csv，請先建立 3D 特徵庫。")
    st.stop()

input_error = st.session_state.get("query_input_error")
if input_error:
    st.warning(input_error)

upload_bytes = st.session_state.get("query_image_bytes")
if not upload_bytes:
    st.info("請從左側上傳查詢圖片，再按「開始搜尋相似姿勢」。")
    st.stop()

query_name = st.session_state.get("query_image_name", "上傳圖片")
suffix = Path(query_name).suffix.lower()
try:
    with st.spinner("正在擷取 3D 骨架並搜尋相似姿勢…"):
        pose = pose_from_upload(upload_bytes, suffix)
except Exception as exc:
    st.error(f"圖片處理失敗：{exc}")
    st.stop()

left, right = st.columns([1, 2.4], gap="large")
with left:
    with st.container(border=True):
        st.subheader("查詢圖片")
        try:
            with Image.open(BytesIO(upload_bytes)) as source:
                preview = ImageOps.exif_transpose(source).convert("RGB")
        except Exception as exc:
            st.error(f"無法讀取圖片：{exc}")
            st.stop()

        if show_skeleton:
            try:
                keypoints = image_landmarks_from_upload(upload_bytes)
                if keypoints:
                    preview = draw_skeleton(preview, keypoints)
                    st.caption("骨架節點已顯示；此疊圖只供視覺化，不參與檢索。")
                else:
                    st.caption("此圖片未取得可疊加的 2D 節點；檢索仍使用 query.py 的 3D 骨架。")
            except Exception as exc:
                st.caption(f"骨架預覽無法顯示：{exc}")
        else:
            st.caption("骨架節點預覽已隱藏。")
        st.image(preview, width="stretch")
        st.caption(query_name)

with right:
    with st.container(border=True):
        st.subheader("相似姿勢")
        if not pose:
            st.warning("未偵測到人體，請上傳人體清楚可見的圖片後重試。")
            st.stop()
        if len(pose) != pose_query.VECTOR_DIM:
            st.error(f"骨架特徵維度不符（取得 {len(pose)}，預期 {pose_query.VECTOR_DIM}）。")
            st.stop()

        try:
            feature_mtime_ns = FEATURES_CSV.stat().st_mtime_ns
            with st.spinner("正在比對特徵庫…"):
                results = search_cached(tuple(pose), str(FEATURES_CSV), feature_mtime_ns)
        except Exception as exc:
            st.error(f"讀取特徵庫或檢索時發生錯誤：{exc}")
            st.stop()

        shown_results = results[:top_k]
        if not shown_results:
            st.info("目前沒有可顯示的相似姿勢結果。")
        else:
            st.caption(f"顯示 {len(shown_results)} / {len(results)} 筆相似結果")
            image_dir, image_dir_label = resolve_image_dir()
            if image_dir is None:
                st.caption("結果縮圖目前不可用；仍可查看排序與檔名。")
            for start in range(0, len(shown_results), columns_per_row):
                grid = st.columns(columns_per_row)
                for offset, filename in enumerate(shown_results[start : start + columns_per_row]):
                    rank = start + offset + 1
                    thumbnail = safe_thumbnail_path(image_dir, filename)
                    with grid[offset]:
                        st.markdown(f"**#{rank}**")
                        if thumbnail is not None:
                            st.image(str(thumbnail), width="stretch")
                        else:
                            st.caption("本機無此縮圖")
                        st.caption(filename)
