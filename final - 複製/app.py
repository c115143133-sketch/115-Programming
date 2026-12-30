"""PoseRank 3D 姿勢檢索的輕量 Streamlit 介面。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

import query as pose_query


BASE_DIR = Path(__file__).resolve().parent
FEATURES_CSV = BASE_DIR / "features.csv"
STUDENT_IMAGES = BASE_DIR / "student" / "images"
FALLBACK_IMAGES = BASE_DIR / "images"
REPOSITORY_IMAGES = BASE_DIR.parent / "final-1" / "images"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

st.set_page_config(page_title="PoseRank 3D 姿勢檢索", page_icon="🧘", layout="wide")


@st.cache_data(show_spinner=False, max_entries=8)
def list_jpg_names(directory: str, directory_mtime_ns: int) -> tuple[str, ...]:
    del directory_mtime_ns
    root = Path(directory)
    return tuple(sorted(p.name for p in root.glob("*.jpg") if p.is_file()))


@st.cache_data(show_spinner=False, max_entries=256)
def pose_from_path(path: str, mtime_ns: int) -> tuple[float, ...]:
    """以路徑與 mtime 作快取鍵，滑動 UI 控制項時不重跑 MediaPipe。"""
    del mtime_ns
    return tuple(pose_query.get_pose(path))


@st.cache_data(show_spinner=False, max_entries=64)
def pose_from_upload(contents: bytes, suffix: str) -> tuple[float, ...]:
    """上傳檔以內容作快取鍵，暫存檔只在首次偵測時短暫建立。"""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(contents)
            temp_path = temp_file.name
        return tuple(pose_query.get_pose(temp_path))
    finally:
        if temp_path is not None:
            Path(temp_path).unlink(missing_ok=True)


@st.cache_data(show_spinner=False, max_entries=64)
def search_cached(
    pose: tuple[float, ...], feature_path: str, feature_mtime_ns: int
) -> tuple[str, ...]:
    """快取檢索結果；mtime 變更時會自動重建特徵索引。"""
    del feature_mtime_ns
    return tuple(pose_query.search_pose(list(pose), feature_path))


def resolve_image_dir() -> tuple[Path | None, str]:
    if STUDENT_IMAGES.is_dir():
        return STUDENT_IMAGES, "student/images"
    if FALLBACK_IMAGES.is_dir():
        return FALLBACK_IMAGES, "images（student/images 不存在，使用專案圖庫）"
    if REPOSITORY_IMAGES.is_dir():
        return REPOSITORY_IMAGES, "final-1/images（部署用圖庫）"
    return None, "找不到 student/images 或 images 圖庫"


def safe_thumbnail_path(directory: Path | None, filename: str) -> Path | None:
    if directory is None:
        return None
    candidate = (directory / filename).resolve()
    root = directory.resolve()
    if root not in candidate.parents or not candidate.is_file():
        return None
    return candidate


st.title("PoseRank 3D 姿勢相似檢索")
st.caption("上傳一張圖片，或從本機圖庫選取測試圖片；檢索直接使用 query.py 與 features.csv。")

image_dir, image_dir_label = resolve_image_dir()
image_names: tuple[str, ...] = ()
if image_dir is not None:
    image_names = list_jpg_names(str(image_dir), image_dir.stat().st_mtime_ns)

with st.sidebar:
    st.header("檢索設定")
    top_k_limit = max(1, int(pose_query.TOP_K))
    top_k = st.slider(
        "顯示 Top-K 筆數",
        min_value=1,
        max_value=top_k_limit,
        value=min(12, top_k_limit),
        help=f"最多顯示 query.py 設定的 {top_k_limit} 筆結果；不會更改檢索排序。",
    )
    columns_per_row = st.slider("每列縮圖張數", min_value=1, max_value=6, value=3)
    st.divider()
    st.subheader("圖庫測試圖片")
    st.caption(f"抽樣來源：{image_dir_label}")
    if image_names:
        sample_name = st.selectbox("選取一張 JPG", options=image_names, index=0)
    else:
        st.selectbox("選取一張 JPG", options=["（沒有可用 JPG）"], disabled=True)
        sample_name = None

    uploaded_file = st.file_uploader(
        "上傳查詢圖片（JPG / PNG）",
        type=["jpg", "jpeg", "png"],
        help="有上傳圖片時優先使用上傳檔；否則使用上方選取的圖庫圖片。",
    )

if not FEATURES_CSV.is_file():
    st.error(f"找不到特徵資料庫：{FEATURES_CSV.name}。請先執行 preprocessing.py 建立 features.csv。")
    st.stop()

upload_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
if upload_bytes is not None and len(upload_bytes) > MAX_UPLOAD_BYTES:
    st.error("上傳圖片超過 20 MB，請縮小圖片後再試。")
    st.stop()

sample_path = image_dir / sample_name if image_dir is not None and sample_name else None
if upload_bytes is None and sample_path is None:
    st.warning("請上傳一張 JPG/PNG，或先準備可用的圖庫 JPG。")
    st.stop()

left, right = st.columns([1, 2.6], gap="large")
with left:
    st.subheader("查詢圖片")
    if upload_bytes is not None:
        st.image(upload_bytes, width="stretch")
        query_label = uploaded_file.name
    else:
        st.image(str(sample_path), width="stretch")
        query_label = sample_path.name
    st.caption(query_label)

try:
    with st.spinner("MediaPipe 正在擷取 3D 骨架…"):
        if upload_bytes is not None:
            suffix = Path(uploaded_file.name).suffix.lower()
            pose = pose_from_upload(upload_bytes, suffix)
        else:
            pose = pose_from_path(str(sample_path), sample_path.stat().st_mtime_ns)
except Exception as exc:
    with right:
        st.error(f"圖片處理失敗：{exc}")
    st.stop()

with right:
    st.subheader("相似姿勢結果")
    if not pose:
        st.warning("未偵測到人體，請改用其他圖片或確認圖片中有清楚可見的人體。")
        st.stop()
    if len(pose) != pose_query.VECTOR_DIM:
        st.error(f"骨架特徵維度不符（取得 {len(pose)}，預期 {pose_query.VECTOR_DIM}）。")
        st.stop()

    try:
        feature_mtime_ns = FEATURES_CSV.stat().st_mtime_ns
        with st.spinner("正在比對骨架特徵…"):
            results = search_cached(tuple(pose), str(FEATURES_CSV), feature_mtime_ns)
    except Exception as exc:
        st.error(f"讀取 features.csv 或執行檢索時發生錯誤：{exc}")
        st.stop()

    shown_results = results[:top_k]
    if not shown_results:
        st.info("目前沒有可顯示的相似姿勢結果。")
    else:
        st.caption(f"顯示 {len(shown_results)} / {len(results)} 筆檢索結果")
        for start in range(0, len(shown_results), columns_per_row):
            grid = st.columns(columns_per_row)
            for offset, filename in enumerate(
                shown_results[start : start + columns_per_row]
            ):
                rank = start + offset + 1
                thumbnail = safe_thumbnail_path(image_dir, filename)
                with grid[offset]:
                    st.markdown(f"**排名 #{rank}**")
                    if thumbnail is not None:
                        st.image(str(thumbnail), width="stretch")
                    else:
                        st.info("找不到此結果的本機縮圖。")
                    st.caption(filename)
