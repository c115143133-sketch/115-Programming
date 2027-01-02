"""上傳圖片並搜尋圖庫中相似姿勢的 Streamlit 介面。"""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import tempfile

import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

import query as pose_query


BASE_DIR = Path(__file__).resolve().parent
FEATURES_CSV = BASE_DIR / "features.csv"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
DETECT_MAX_SIZE = 1600
MIN_VISIBILITY = 0.15
MAX_RESULTS = min(36, max(1, int(pose_query.TOP_K)))

# MediaPipe Pose 的 33 個關節連線；涵蓋臉部、軀幹、手臂與腿部。
SKELETON_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)

st.set_page_config(
    page_title="PoseMatch｜相似姿勢搜尋",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container { max-width: 1440px; padding-top: 1.7rem; padding-bottom: 3rem; }
      header[data-testid="stHeader"] { background: transparent; }
      .hero { display:flex; align-items:center; justify-content:space-between; gap:1rem; margin:0 0 1.35rem; }
      .brand { display:flex; align-items:center; gap:1rem; }
      .brand-icon { display:grid; place-items:center; width:3.25rem; height:3.25rem; border-radius:1rem; background:#dff6f1; font-size:1.55rem; }
      .hero h1 { margin:0; color:#142d3b; font-size:2rem; letter-spacing:-.04em; }
      .hero p { margin:.35rem 0 0; color:#667985; font-size:.98rem; }
      .cloud-pill { flex:none; padding:.48rem .8rem; border:1px solid #d7e5ef; border-radius:999px; color:#3d6277; background:#f5f9fc; font-size:.82rem; font-weight:600; }
      div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#e3eaed; border-radius:17px; box-shadow:0 8px 28px rgba(25,51,63,.045); }
      .section-label { color:#294552; font-weight:700; font-size:1.04rem; margin-bottom:.25rem; }
      .helper { color:#788992; font-size:.87rem; line-height:1.6; }
      .rank-label { color:#16735f; font-size:.84rem; font-weight:700; letter-spacing:.04em; }
      .stButton button, [data-testid="stFormSubmitButton"] button { border-radius:10px; }
      @media (max-width: 700px) { .hero { align-items:flex-start; flex-direction:column; } .hero h1 { font-size:1.65rem; } }
    </style>
    <div class="hero">
      <div class="brand">
        <div class="brand-icon">🦴</div>
        <div><h1>PoseMatch 相似姿勢搜尋</h1><p>上傳一張人物照片，從圖庫找出姿勢最接近的圖片。</p></div>
      </div>
      <div class="cloud-pill">✦ PoseRank 3D 姿勢比對</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _upload_temp_dir() -> Path:
    """Windows 開發環境使用核准暫存目錄；部署環境使用系統暫存目錄。"""
    if os.name == "nt":
        local_temp = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Temp" / "opencode"
        if local_temp.is_dir():
            return local_temp
    return Path(tempfile.gettempdir())


@st.cache_data(show_spinner=False, max_entries=16)
def pose_from_upload(image_bytes: bytes, suffix: str) -> tuple[float, ...]:
    """利用既有 3D 偵測器擷取查詢向量；結束後立即刪除暫存圖片。"""
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            dir=_upload_temp_dir(),
            delete=False,
        ) as temp_file:
            temp_file.write(image_bytes)
            temp_path = Path(temp_file.name)
        return tuple(pose_query.get_pose(temp_path))
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@st.cache_data(show_spinner=False, max_entries=16)
def landmarks_from_upload(image_bytes: bytes) -> tuple[tuple[float, float, float], ...]:
    """擷取正規化 2D 關節，只供查詢圖片的視覺化疊圖使用。"""
    with Image.open(BytesIO(image_bytes)) as source:
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("圖片尺寸過大，請選擇小於 5,000 萬像素的圖片。")
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((DETECT_MAX_SIZE, DETECT_MAX_SIZE), Image.Resampling.LANCZOS)
    frame = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(np.asarray(image, dtype=np.uint8)),
    )
    for threshold in (pose_query.PRIMARY_CONF, pose_query.RETRY_CONF):
        result = pose_query._build_landmarker(threshold).detect(frame)
        if result.pose_landmarks and len(result.pose_landmarks[0]) == pose_query.NUM_KEYPOINTS:
            return tuple(
                (float(point.x), float(point.y), float(pose_query._safe_conf(point)))
                for point in result.pose_landmarks[0]
            )
    return ()


@st.cache_data(show_spinner=False, max_entries=32)
def search_cached(
    pose: tuple[float, ...], feature_path: str, feature_mtime_ns: int
) -> tuple[tuple[str, float], ...]:
    """快取檢索結果；向量排序使用 query.py 既有的 3D 混合距離。"""
    del feature_mtime_ns
    return tuple(pose_query.search_pose_with_scores(pose, feature_path, top_k=MAX_RESULTS))


@st.cache_data(show_spinner=False, max_entries=4)
def feature_row_count(feature_path: str, mtime_ns: int) -> int:
    del mtime_ns
    with open(feature_path, encoding="utf-8-sig", newline="") as feature_file:
        return max(0, sum(1 for _ in feature_file) - 1)


def resolve_image_dir() -> tuple[Path | None, str]:
    """優先使用此資料夾圖庫；雲端未複製圖庫時使用 repo 內既有 images。"""
    candidates = (
        (BASE_DIR / "student" / "images", "student/images"),
        (BASE_DIR / "images", "images"),
        (BASE_DIR.parent / "final-1" / "images", "final-1/images"),
    )
    for directory, label in candidates:
        if directory.is_dir():
            return directory, label
    return None, "未找到圖庫資料夾"


def safe_thumbnail_path(directory: Path | None, filename: str) -> Path | None:
    if directory is None or not filename:
        return None
    root = directory.resolve()
    candidate = (root / filename).resolve()
    if root not in candidate.parents or not candidate.is_file():
        return None
    return candidate


def draw_skeleton(
    image: Image.Image,
    landmarks: tuple[tuple[float, float, float], ...],
) -> Image.Image:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    radius = max(4, min(width, height) // 100)
    line_width = max(3, min(width, height) // 180)

    def pixel(index: int) -> tuple[int, int]:
        x, y, _ = landmarks[index]
        return int(np.clip(x, 0.0, 1.0) * (width - 1)), int(np.clip(y, 0.0, 1.0) * (height - 1))

    for start, end in SKELETON_CONNECTIONS:
        if landmarks[start][2] >= MIN_VISIBILITY and landmarks[end][2] >= MIN_VISIBILITY:
            draw.line((pixel(start), pixel(end)), fill=(9, 43, 55), width=line_width + 3)
            draw.line((pixel(start), pixel(end)), fill=(52, 211, 193), width=line_width)
    for x, y, visibility in landmarks:
        if visibility < MIN_VISIBILITY:
            continue
        px = int(np.clip(x, 0.0, 1.0) * (width - 1))
        py = int(np.clip(y, 0.0, 1.0) * (height - 1))
        draw.ellipse((px - radius - 2, py - radius - 2, px + radius + 2, py + radius + 2), fill="white")
        draw.ellipse(
            (px - radius, py - radius, px + radius, py + radius),
            fill=(255, 191, 71),
            outline=(9, 43, 55),
            width=1,
        )
    return canvas


upload_col, results_col = st.columns([0.78, 1.75], gap="large")

with upload_col:
    with st.container(border=True):
        st.markdown('<div class="section-label">① 上傳查詢圖片</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="helper">支援 JPG、PNG、WebP，單張上限 20 MB。圖片會傳送至服務端進行比對，不會加入圖庫；請勿上傳敏感照片。</div>',
            unsafe_allow_html=True,
        )
        with st.form("pose_search_form", clear_on_submit=False):
            uploaded_file = st.file_uploader(
                "選擇或拖曳圖片到這裡",
                type=["jpg", "jpeg", "png", "webp"],
                help="建議使用人物清楚、完整入鏡的圖片。",
                max_upload_size=20,
            )
            submitted = st.form_submit_button(
                "開始搜尋相似姿勢",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            if uploaded_file is None:
                st.session_state.pop("pose_search_bytes", None)
                st.session_state.pop("pose_search_name", None)
                st.session_state["pose_search_error"] = "請先選擇一張圖片。"
            else:
                data = uploaded_file.getvalue()
                if len(data) > MAX_UPLOAD_BYTES:
                    st.session_state.pop("pose_search_bytes", None)
                    st.session_state.pop("pose_search_name", None)
                    st.session_state["pose_search_error"] = "圖片超過 20 MB，請縮小後再上傳。"
                else:
                    try:
                        with Image.open(BytesIO(data)) as check_image:
                            if check_image.width * check_image.height > MAX_IMAGE_PIXELS:
                                raise ValueError("圖片尺寸超過 5,000 萬像素。")
                            check_image.verify()
                    except (OSError, ValueError) as exc:
                        st.session_state.pop("pose_search_bytes", None)
                        st.session_state.pop("pose_search_name", None)
                        st.session_state["pose_search_error"] = f"無法讀取這張圖片：{exc}"
                    else:
                        st.session_state["pose_search_bytes"] = data
                        st.session_state["pose_search_name"] = uploaded_file.name
                        st.session_state.pop("pose_search_error", None)

        query_bytes = st.session_state.get("pose_search_bytes")
        if st.session_state.get("pose_search_error"):
            st.warning(st.session_state["pose_search_error"])

        show_skeleton = st.toggle(
            "顯示骨架節點與連線",
            value=True,
            disabled=not query_bytes,
            help="切換疊圖不會重新執行姿勢比對。",
        )
        top_k = st.slider(
            "顯示前幾名",
            min_value=1,
            max_value=MAX_RESULTS,
            value=min(12, MAX_RESULTS),
            disabled=not query_bytes,
        )
        columns_per_row = st.select_slider(
            "每列顯示圖片",
            options=[2, 3, 4, 6],
            value=3,
            disabled=not query_bytes,
        )
        st.caption("距離分數越低，姿勢越相似。")

with results_col:
    with st.container(border=True):
        st.markdown('<div class="section-label">② 查詢預覽與搜尋排名</div>', unsafe_allow_html=True)
        query_bytes = st.session_state.get("pose_search_bytes")
        if not query_bytes:
            st.info("上傳圖片後按「開始搜尋相似姿勢」，系統會擷取骨架並依相似度排名。")
        else:
            results: tuple[tuple[str, float], ...] = ()
            image_dir: Path | None = None
            try:
                with Image.open(BytesIO(query_bytes)) as source:
                    original = ImageOps.exif_transpose(source).convert("RGB")

                image_col, detail_col = st.columns([0.8, 1.2], gap="medium")
                with image_col:
                    try:
                        landmarks = landmarks_from_upload(query_bytes)
                    except Exception:
                        landmarks = ()
                    preview = draw_skeleton(original, landmarks) if show_skeleton and landmarks else original
                    st.image(preview, width="stretch")
                    st.caption(st.session_state.get("pose_search_name", "查詢圖片"))
                    if landmarks and show_skeleton:
                        st.caption(f"骨架疊圖已開啟 · {sum(p[2] >= MIN_VISIBILITY for p in landmarks)} 個可見節點")
                    elif landmarks:
                        st.caption("骨架疊圖已隱藏")

                with detail_col:
                    if not FEATURES_CSV.is_file():
                        st.error("找不到 features.csv，無法搜尋相似姿勢。")
                    else:
                        with st.spinner("正在偵測 3D 骨架…"):
                            query_pose = pose_from_upload(
                                query_bytes,
                                Path(st.session_state.get("pose_search_name", "query.jpg")).suffix.lower() or ".jpg",
                            )
                        if not query_pose:
                            st.warning("查詢圖片未偵測到人體，請換一張人物更清楚的圖片。")
                        elif len(query_pose) != pose_query.VECTOR_DIM:
                            st.error("骨架特徵格式不符，請確認 query.py 與模型版本。")
                        else:
                            mtime_ns = FEATURES_CSV.stat().st_mtime_ns
                            with st.spinner("正在比對圖庫中的姿勢…"):
                                results = search_cached(tuple(query_pose), str(FEATURES_CSV), mtime_ns)
                            bank_rows = feature_row_count(str(FEATURES_CSV), mtime_ns)
                            st.metric("可搜尋姿勢", f"{bank_rows:,} 張")
                            image_dir, image_dir_label = resolve_image_dir()
                            st.caption(f"圖庫來源：{image_dir_label} · 距離越低越相似")
                            if not results:
                                st.info("目前沒有可顯示的相似姿勢。")
                            else:
                                st.success(f"完成搜尋 · 共找到 {len(results)} 筆，顯示前 {min(top_k, len(results))} 名")
                for start in range(0, min(top_k, len(results)), columns_per_row):
                    row = results[start : start + columns_per_row]
                    cards = st.columns(columns_per_row, gap="small")
                    for offset, (filename, score) in enumerate(row):
                        rank = start + offset + 1
                        thumbnail = safe_thumbnail_path(image_dir, filename)
                        with cards[offset]:
                            with st.container(border=True):
                                st.markdown(f'<div class="rank-label">RANK&nbsp; #{rank:02d}</div>', unsafe_allow_html=True)
                                if thumbnail is not None:
                                    st.image(str(thumbnail), width="stretch")
                                else:
                                    st.info("本機／部署環境找不到此縮圖")
                                st.caption(filename)
                                st.markdown(f"**距離** `{score:.4f}`")
            except (OSError, ValueError) as exc:
                st.error(f"讀取圖片時發生問題：{exc}")
            except Exception as exc:
                st.error(f"搜尋失敗：{exc}")
                st.caption("請確認 query.py、features.csv 與 pose_landmarker_full.task 已一併提供。")

st.markdown(
    '<div class="helper" style="text-align:center;margin-top:1rem">相似度由姿勢骨架計算 · 查詢照片不會加入結果圖庫</div>',
    unsafe_allow_html=True,
)
