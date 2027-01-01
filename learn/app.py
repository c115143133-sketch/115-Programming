"""PoseRank 姿勢相似搜尋網頁介面。"""

from __future__ import annotations

import csv
from html import escape
from io import BytesIO
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import streamlit as st

import query


BASE_DIR = Path(__file__).resolve().parent
FEATURES_PATH = BASE_DIR / "features.csv"
if not FEATURES_PATH.is_file():
    FEATURES_PATH = BASE_DIR.parent / "final-1" / "features.csv"
IMAGE_DIR = next(
    (
        candidate
        for candidate in (
            BASE_DIR / "student" / "images",
            BASE_DIR / "images",
            BASE_DIR.parent / "final-1" / "images",
        )
        if candidate.is_dir()
    ),
    BASE_DIR / "images",
)
LABELS_PATH = BASE_DIR / "pose_labels.csv"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_SIDE = 2048

# MediaPipe Pose landmark connections, grouped for a clean, easy-to-read overlay.
POSE_CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    (11, 17), (12, 18), (17, 18),
)

st.set_page_config(
    page_title="PoseRank｜姿勢相似搜尋",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Noto+Sans+TC:wght@400;500;600;700;800&display=swap');
      :root { --ink:#202a35; --muted:#718092; --line:#e9edf0; --mint:#b7edce; --blue:#607fe8; }
      html, body, [class*="css"] { font-family:'DM Sans','Noto Sans TC',sans-serif; color:var(--ink); }
      .stApp { background:#f7f8f6; }
      [data-testid="stHeader"] { background:rgba(247,248,246,.92); }
      .block-container { max-width:1320px; padding-top:1.5rem; padding-bottom:4rem; }
      .brand { display:flex; align-items:center; gap:10px; color:var(--ink); font-size:14px; font-weight:700; letter-spacing:.02em; }
      .brand-mark { display:inline-flex; width:30px; height:30px; align-items:center; justify-content:center; border-radius:10px; background:#d9f4e4; color:#27764a; font-size:17px; }
      .hero { padding:38px 0 24px; }
      .eyebrow { color:#548768; font-size:11px; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
      .hero h1 { margin:9px 0 10px; font-size:clamp(32px,4vw,48px); line-height:1.15; letter-spacing:-.045em; font-weight:700; }
      .hero p { max-width:610px; margin:0; color:#718092; font-size:15px; line-height:1.8; }
      .soft-card { border:1px solid var(--line); border-radius:20px; background:#fff; padding:22px; box-shadow:0 8px 26px rgba(26,46,36,.035); }
      .section-kicker { color:#809080; font-size:11px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
      .section-title { margin:5px 0 14px; font-size:20px; font-weight:700; letter-spacing:-.02em; }
      .result-heading { display:flex; align-items:center; justify-content:space-between; gap:12px; margin:2px 0 15px; }
      .result-heading h2 { margin:0; font-size:22px; letter-spacing:-.025em; }
      .result-count { border-radius:999px; background:#edf7f0; color:#39784f; padding:6px 10px; font-size:12px; font-weight:700; }
      .rank { color:#6b7a88; font-size:11px; font-weight:700; letter-spacing:.12em; }
      .pose-name { margin:5px 0 3px; font-size:16px; font-weight:700; }
      .pose-file { overflow:hidden; color:#8a96a2; font-size:11px; text-overflow:ellipsis; white-space:nowrap; }
      .score-label { display:inline-block; margin-top:10px; border-radius:999px; background:#f0f3ff; color:#566ac4; padding:5px 9px; font-size:11px; font-weight:600; }
      .empty-state { border:1px dashed #d7ded9; border-radius:18px; background:rgba(255,255,255,.65); padding:30px 24px; color:#768394; line-height:1.8; }
      .footer { padding-top:25px; color:#9aa4ad; font-size:11px; text-align:center; }
      div[data-testid="stFileUploader"] section { border:1px dashed #cbd8cf; border-radius:14px; background:#fbfdfb; }
      div[data-testid="stButton"] > button[kind="primary"] { min-height:46px; border:0; border-radius:12px; background:#273b31; font-weight:700; }
      div[data-testid="stButton"] > button[kind="primary"]:hover { background:#355443; border:0; }
      @media (max-width: 700px) { .hero { padding:25px 0 18px; } .soft-card { padding:17px; } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_display_landmarker():
    """Share one lightweight detector for optional preview overlays."""
    return query._build_landmarker(query.RETRY_CONF)


@st.cache_data(show_spinner=False)
def load_pose_labels(modified_ns: int) -> dict[str, str]:
    """Load optional filename,pose_name annotations maintained by the app owner."""
    del modified_ns
    if not LABELS_PATH.is_file():
        return {}
    labels: dict[str, str] = {}
    with LABELS_PATH.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            filename = Path((row.get("filename") or "").strip()).name
            pose_name = (row.get("pose_name") or "").strip()
            if filename and pose_name:
                labels[filename] = pose_name[:80]
    return labels


def prepare_image(upload: bytes) -> Image.Image:
    """Decode safely, normalize orientation/transparency, and cap inference size."""
    with Image.open(BytesIO(upload)) as original:
        image = ImageOps.exif_transpose(original)
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        return image.copy()


def draw_skeleton(image: Image.Image) -> tuple[Image.Image, bool]:
    """Return a copy with detected pose lines and keypoint nodes overlaid."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    mp_image = query.mp.Image(image_format=query.mp.ImageFormat.SRGB, data=rgb)
    detection = get_display_landmarker().detect(mp_image)
    if not detection.pose_landmarks:
        return image.copy(), False

    landmarks = detection.pose_landmarks[0]
    width, height = image.size
    points: dict[int, tuple[int, int]] = {}
    for index, landmark in enumerate(landmarks):
        visibility = getattr(landmark, "visibility", 1.0)
        presence = getattr(landmark, "presence", 1.0)
        if min(float(visibility or 0.0), float(presence or 0.0)) < 0.18:
            continue
        x = int(np.clip(landmark.x, 0.0, 1.0) * width)
        y = int(np.clip(landmark.y, 0.0, 1.0) * height)
        points[index] = (x, y)

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    line_width = max(2, round(min(width, height) / 190))
    radius = max(3, round(min(width, height) / 105))
    for first, second in POSE_CONNECTIONS:
        if first in points and second in points:
            draw.line((points[first], points[second]), fill=(105, 226, 182, 230), width=line_width)
    for x, y in points.values():
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(110, 232, 188, 255), outline=(255, 255, 255, 245), width=max(1, line_width // 2))

    result = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    return result, bool(points)


def safe_result_image(filename: str) -> Path | None:
    """Resolve an indexed filename without allowing paths outside the image bank."""
    clean_name = Path(filename).name
    if clean_name != filename:
        return None
    candidate = (IMAGE_DIR / clean_name).resolve()
    if candidate.parent != IMAGE_DIR.resolve() or not candidate.is_file():
        return None
    return candidate


def run_search(image: Image.Image, top_k: int) -> tuple[list[float], list[tuple[str, float]]]:
    with tempfile.TemporaryDirectory(prefix="poserank-") as temp_dir:
        image_path = Path(temp_dir) / "query.jpg"
        image.save(image_path, format="JPEG", quality=94)
        pose = query.get_pose(image_path)
    if not pose:
        return [], []
    return pose, query.search_pose_with_scores(pose, FEATURES_PATH, top_k=top_k)


def index_count() -> int:
    if not FEATURES_PATH.is_file():
        return 0
    return len(query.load_features(str(FEATURES_PATH.resolve()), FEATURES_PATH.stat().st_mtime_ns)[0])


st.markdown(
    '<div class="brand"><span class="brand-mark">✳</span> PoseRank <span style="color:#a2ada5;font-weight:500">/ 姿勢探索</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Find your movement</div>
      <h1>每個姿勢，都有相似的身影。</h1>
      <p>上傳一張人物照片，PoseRank 會分析身體骨架，從圖庫中找出最接近的姿勢，並依相似程度為你排序。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not FEATURES_PATH.is_file():
    st.error(f"找不到特徵資料：`{FEATURES_PATH.name}`。請確認特徵表已放在 `learn` 資料夾。")
    st.stop()
if not IMAGE_DIR.is_dir():
    st.error("找不到圖庫資料夾，請確認 `images` 或 `student/images` 存在。")
    st.stop()

left, right = st.columns([0.86, 1.65], gap="large")
with left:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">01 — YOUR PHOTO</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">上傳查詢圖片</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "選擇一張人物照片",
            type=("jpg", "jpeg", "png", "webp"),
            accept_multiple_files=False,
            help="支援 JPG、PNG、WebP；單張上限 15 MB。照片只用於這次姿勢搜尋。",
            label_visibility="collapsed",
            key="pose_upload",
        )

        raw_upload = uploaded.getvalue() if uploaded else None
        upload_signature = (uploaded.name, len(raw_upload), hash(raw_upload)) if uploaded and raw_upload else None
        if st.session_state.get("upload_signature") != upload_signature:
            st.session_state["upload_signature"] = upload_signature
            st.session_state.pop("pose_search_result", None)
            st.session_state.pop("skeleton_preview", None)

        preview: Image.Image | None = None
        if raw_upload:
            if len(raw_upload) > MAX_UPLOAD_BYTES:
                st.error("圖片超過 15 MB，請先縮小圖片後再試一次。")
            else:
                try:
                    preview = prepare_image(raw_upload)
                except (UnidentifiedImageError, OSError, ValueError):
                    st.error("無法讀取這張圖片，請改用 JPG、PNG 或 WebP 檔案。")
        if preview is None:
            st.markdown(
                '<div class="empty-state">把照片拖曳到這裡，或點擊上方選擇檔案。<br><span style="font-size:12px">建議使用全身清楚、光線充足的單人照片。</span></div>',
                unsafe_allow_html=True,
            )

        show_skeleton = st.toggle("顯示骨架節點", value=True, disabled=preview is None)
        if preview is not None:
            if show_skeleton:
                skeleton = st.session_state.get("skeleton_preview")
                if not skeleton or skeleton.get("signature") != upload_signature:
                    with st.spinner("正在標記骨架…"):
                        pose_preview, pose_visible = draw_skeleton(preview)
                    rendered = BytesIO()
                    pose_preview.save(rendered, format="JPEG", quality=92)
                    skeleton = {
                        "signature": upload_signature,
                        "image": rendered.getvalue(),
                        "visible": pose_visible,
                    }
                    st.session_state["skeleton_preview"] = skeleton
                st.image(skeleton["image"], caption="骨架節點預覽", use_container_width=True)
                if not skeleton["visible"]:
                    st.caption("尚未偵測到明顯骨架；試試正面、全身且光線較好的照片。")
            else:
                st.image(preview, use_container_width=True)

        top_k = st.select_slider("顯示相似圖片", options=(6, 9, 12, 18, 24, 36), value=12)
        search_clicked = st.button(
            "✳　開始搜尋姿勢",
            type="primary",
            use_container_width=True,
            disabled=preview is None or len(raw_upload or b"") > MAX_UPLOAD_BYTES,
        )
        if search_clicked and preview is not None:
            try:
                with st.spinner("正在分析姿勢並比對圖庫…"):
                    vector, matches = run_search(preview, top_k)
                st.session_state["pose_search_result"] = {
                    "signature": upload_signature,
                    "vector": vector,
                    "matches": matches,
                    "top_k": top_k,
                }
            except Exception as exc:
                st.error(f"搜尋時發生問題：{exc}")
                st.session_state.pop("pose_search_result", None)

        st.markdown(
            f'<div style="margin-top:13px;color:#96a19a;font-size:11px">圖庫索引　<b style="color:#607267">{index_count():,}</b> 張有效骨架</div>',
            unsafe_allow_html=True,
        )

with right:
    st.markdown('<div class="section-kicker">02 — CLOSEST MATCHES</div>', unsafe_allow_html=True)
    stored = st.session_state.get("pose_search_result")
    if not stored or stored.get("signature") != upload_signature:
        st.markdown(
            '<div class="empty-state"><b style="color:#35443b">相似姿勢會在這裡出現。</b><br>上傳照片後按下「開始搜尋姿勢」，即可查看排名、姿勢名稱與相似度分數。分數越低，姿勢越接近。</div>',
            unsafe_allow_html=True,
        )
    elif not stored["vector"]:
        st.markdown(
            '<div class="empty-state"><b style="color:#35443b">這張照片沒有偵測到清楚的人體姿勢。</b><br>請嘗試人物完整入鏡、肢體沒有被遮住的照片，再重新搜尋。</div>',
            unsafe_allow_html=True,
        )
    elif not stored["matches"]:
        st.markdown('<div class="empty-state">目前圖庫中沒有可比較的骨架姿勢。請確認 `features.csv` 有有效的姿勢資料。</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="result-heading"><h2>相似姿勢</h2><span class="result-count">{len(stored["matches"])} 個結果</span></div>',
            unsafe_allow_html=True,
        )
        try:
            labels = load_pose_labels(LABELS_PATH.stat().st_mtime_ns if LABELS_PATH.is_file() else 0)
        except (OSError, csv.Error):
            labels = {}
        for row_start in range(0, len(stored["matches"]), 3):
            result_columns = st.columns(3, gap="medium")
            for column_offset, (col, (filename, distance)) in enumerate(
                zip(result_columns, stored["matches"][row_start:row_start + 3])
            ):
                rank = row_start + column_offset + 1
                image_path = safe_result_image(filename)
                with col:
                    with st.container(border=True):
                        if image_path:
                            st.image(str(image_path), use_container_width=True)
                        else:
                            st.markdown('<div class="empty-state">找不到對應的圖庫圖片</div>', unsafe_allow_html=True)
                        pose_name = labels.get(filename, "名稱未標註")
                        st.markdown(f'<div class="rank">RANK　{rank:02d}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="pose-name">{escape(pose_name)}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="pose-file">{escape(filename)}</div>', unsafe_allow_html=True)
                        st.markdown(f'<span class="score-label">距離分數　{distance:.4f}</span>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer">PoseRank　·　姿勢檢索僅供參考，排序分數代表骨架相似程度，並非動作正確性評分。</div>',
    unsafe_allow_html=True,
)
