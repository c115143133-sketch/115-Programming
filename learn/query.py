"""PoseRank 3D 姿勢檢索模組（3D 骨架角度/骨段為主 + 2D XY 投影 + 全域交疊關節對距）
設計重點：
1. 維持 133 欄特徵相容性（33 點 3D world landmarks + 33 點信心值），不需更動 features.csv。
2. 以關節夾角（角度差）與骨段方向餘弦距離為主，降低極端姿態（橫躺、倒立、後彎、蜷縮）
   下 z 軸深度飄移與單點座標雜訊的影響。
3. 加入 2D (XY 平面) 骨段餘弦距離作為輔助，補強側面重疊或逆光下的輪廓判別。
4. 加入全域對稱與跨側關節對距（CROSS_PAIRS），提升盤腿、交疊、抱膝等重疊動作的區辨度。
5. 預設停用上下半身落差懲罰（BALANCE_ALPHA = 0.0），可透過環境變數做消融對照。"""

from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
NUM_KEYPOINTS = 33
VECTOR_DIM = NUM_KEYPOINTS * 4  # 33*(x,y,z) + 33*confidence
TOP_K = 36
SCORE_CUTOFF: Optional[float] = None
ALLOW_MIRROR_MATCH = os.environ.get("POSERANK_ALLOW_MIRROR", "1").strip().lower() in {
    "1", "true", "yes", "on"
}

PRIMARY_CONF = 0.50
RETRY_CONF = 0.28

# 骨架描述權重（可由環境變數微調，不改 features.csv 133 欄格式）
W_COORD_3D = float(os.environ.get("POSERANK_W_COORD", "0.18"))
W_ANGLE_3D = float(os.environ.get("POSERANK_W_ANGLE", "0.36"))
W_LIMB_3D = float(os.environ.get("POSERANK_W_LIMB", "0.26"))
W_LIMB_2D = float(os.environ.get("POSERANK_W_LIMB2D", "0.12"))
W_CROSS = float(os.environ.get("POSERANK_W_CROSS", "0.08"))
W_ORDER = float(os.environ.get("POSERANK_W_ORDER", "0.06"))

# 預設關閉上下半身落差懲罰（先前測試在多姿態下會拉低 F1）
BALANCE_ALPHA = float(os.environ.get("POSERANK_BALANCE_ALPHA", "0.0"))
MIN_LOWER_CONF = float(os.environ.get("POSERANK_MIN_LOWER_CONF", "0.25"))

UPPER_JOINTS = (11, 12, 13, 14, 15, 16)
LOWER_JOINTS = (23, 24, 25, 26, 27, 28)

# 全域交疊／開合描述關節對：(對稱對 + 跨側對)，具鏡像不變性
CROSS_PAIRS = np.array([
    (13, 14),  # 雙肘距離
    (15, 16),  # 雙腕距離
    (25, 26),  # 雙膝距離
    (27, 28),  # 雙踝距離
    (15, 24), (16, 23),  # 腕-對側髖
    (15, 26), (16, 25),  # 腕-對側膝
    (27, 26), (28, 25),  # 踝-對側膝
    (27, 23), (28, 24),  # 踝-對側髖
], dtype=np.intp)
CROSS_WEIGHTS = np.array(
    [0.9, 1.1, 1.2, 1.3, 0.7, 0.7, 0.8, 0.8, 1.0, 1.0, 0.8, 0.8],
    dtype=np.float32,
)

# 有方向的上下／深度順序；不同於只比較距離的 CROSS_PAIRS。
ORDER_PAIRS = np.array([
    (15, 16), (27, 28),  # 左右腕、左右踝
    (13, 14), (25, 26),  # 左右肘、左右膝
    (15, 27), (16, 28),  # 同側腕-踝
    (15, 28), (16, 27),  # 對側腕-踝
], dtype=np.intp)
ORDER_IMPORTANCE = np.array(
    [1.1, 1.3, 0.8, 1.0, 0.7, 0.7, 0.9, 0.9],
    dtype=np.float32,
)
ORDER_DELTA_CAP = max(float(os.environ.get("POSERANK_ORDER_DELTA_CAP", "2.0")), 1e-6)
ORDER_SIGN_MARGIN = max(float(os.environ.get("POSERANK_ORDER_SIGN_MARGIN", "0.05")), 0.0)
ORDER_OVERLAP_DISTANCE = max(float(os.environ.get("POSERANK_ORDER_OVERLAP", "0.35")), 0.0)

LEFT_RIGHT_PAIRS = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)
FLIP_MAP = np.arange(NUM_KEYPOINTS, dtype=np.intp)
for _l, _r in LEFT_RIGHT_PAIRS:
    FLIP_MAP[_l], FLIP_MAP[_r] = _r, _l

# 10 組關鍵關節夾角：(端點A, 頂點B, 端點C)
JOINT_ANGLES = np.array([
    (11, 13, 15), (12, 14, 16),  # 左右肘
    (13, 11, 23), (14, 12, 24),  # 左右肩軀幹
    (11, 23, 25), (12, 24, 26),  # 左右髖
    (23, 25, 27), (24, 26, 28),  # 左右膝
    (11, 23, 27), (12, 24, 28),  # 軀幹-大腿-小腿整體開合
], dtype=np.intp)

LIMB_LINKS = np.array([
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (11, 12), (23, 24), (11, 23), (12, 24),
], dtype=np.intp)
LIMB_IMPORTANCE = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.25, 1.25, 1.25, 1.25, 0.85, 0.85, 1.05, 1.05],
    dtype=np.float32,
)

KP_WEIGHTS = np.zeros(NUM_KEYPOINTS, dtype=np.float32)
KP_WEIGHTS[[11, 12]] = 1.35
KP_WEIGHTS[[13, 14]] = 1.25
KP_WEIGHTS[[15, 16]] = 1.25
KP_WEIGHTS[[23, 24]] = 1.45
KP_WEIGHTS[[25, 26]] = 1.35
KP_WEIGHTS[[27, 28]] = 1.25
KP_WEIGHTS[[29, 30, 31, 32]] = 0.50
KP_WEIGHTS[[17, 18, 19, 20, 21, 22]] = 0.20


@lru_cache(maxsize=4)
def _build_landmarker(conf_threshold: float):
    model_file = Path(os.environ.get("POSE_MODEL", BASE_DIR / "pose_landmarker_lite.task"))
    if not model_file.exists():
        model_file = BASE_DIR.parent.parent / "pose_landmarker_lite.task"
    if not model_file.exists():
        raise FileNotFoundError("找不到 pose_landmarker_lite.task 模型檔案。")

    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_file.read_bytes()),
        num_poses=1,
        min_pose_detection_confidence=conf_threshold,
        min_pose_presence_confidence=conf_threshold,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(opts)


def _safe_conf(lm) -> float:
    vis = getattr(lm, "visibility", None)
    pre = getattr(lm, "presence", None)
    vals = []
    for raw in (vis, pre):
        try:
            v = 1.0 if raw is None else float(raw)
        except (TypeError, ValueError):
            v = 0.0
        vals.append(float(np.clip(v if np.isfinite(v) else 0.0, 0.0, 1.0)))
    return float(np.sqrt(vals[0] * vals[1]))


def _extract_from_result(res) -> Optional[tuple[np.ndarray, np.ndarray]]:
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return None
    img_lms = res.pose_landmarks[0]
    wld_lms = res.pose_world_landmarks[0]
    if len(img_lms) != NUM_KEYPOINTS or len(wld_lms) != NUM_KEYPOINTS:
        return None

    coords = np.array([[p.x, p.y, p.z] for p in wld_lms], dtype=np.float32)
    confs = np.array([_safe_conf(p) for p in img_lms], dtype=np.float32)
    if not np.isfinite(coords).all():
        return None
    if int(np.count_nonzero(confs[11:] >= 0.15)) < 5:
        return None
    return coords, confs


def _undo_rot90(coords: np.ndarray, k: int) -> np.ndarray:
    out = coords.copy()
    x, y = out[:, 0].copy(), out[:, 1].copy()
    if k == 1:
        out[:, 0], out[:, 1] = -y, x
    elif k == 2:
        out[:, 0], out[:, 1] = -x, -y
    elif k == 3:
        out[:, 0], out[:, 1] = y, -x
    return out


def _crop_windows(width: int, height: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    """以 10% 步距產生多尺度視窗，與檔名及標籤無關。"""
    specs = (
        (1.00, 0.45),
        (0.90, 0.50),
        (0.80, 0.55),
        (0.70, 0.60),
        (0.60, 0.65),
        (0.55, 0.55),
        (0.50, 0.70),
        (0.45, 0.80),
    )

    def positions(maximum: float) -> list[float]:
        if maximum <= 0.0:
            return [0.0]
        result = [round(value, 3) for value in np.arange(0.0, maximum, 0.10)]
        endpoint = round(maximum, 3)
        if not result or result[-1] != endpoint:
            result.append(endpoint)
        return result

    windows: list[tuple[str, tuple[int, int, int, int]]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for width_fraction, height_fraction in specs:
        crop_width = max(1, round(width * width_fraction))
        crop_height = max(1, round(height * height_fraction))
        x_starts = positions(1.0 - width_fraction)
        y_starts = positions(1.0 - height_fraction)
        for y_fraction in y_starts:
            for x_fraction in x_starts:
                left = min(round(width * x_fraction), width - crop_width)
                top = min(round(height * y_fraction), height - crop_height)
                box = (left, top, left + crop_width, top + crop_height)
                if box in seen or crop_width < 160 or crop_height < 160:
                    continue
                seen.add(box)
                label = f"x{x_fraction:.3f}-y{y_fraction:.3f}-w{width_fraction:.2f}-h{height_fraction:.2f}"
                windows.append((label, box))
    return windows


def _detect_array(
    image: np.ndarray, detector, rotations: tuple[int, ...] = (0, 1, 2, 3)
) -> Optional[tuple[np.ndarray, np.ndarray, int]]:
    """對單一影像陣列測試指定方向，回傳信心值最高的骨架。"""
    best_pose = None
    best_score = -1.0
    for rot_k in rotations:
        arr = image if rot_k == 0 else np.ascontiguousarray(np.rot90(image, rot_k))
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
        candidate = _extract_from_result(detector.detect(frame))
        if candidate is None:
            continue
        pts, confs = candidate
        if rot_k:
            pts = _undo_rot90(pts, rot_k)
        score = float(confs[11:].sum())
        if score > best_score:
            best_pose = (pts, confs, rot_k)
            best_score = score
            # 高信心骨架不需再測同一視窗的其他方向。
            if score >= 20.9:
                break
    return best_pose


def _box_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _pose_distance_for_consensus(
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
) -> float:
    """比較不同重疊裁切得到的骨架，排除只在單一視窗出現的雜訊候選。"""
    first_pose = _canonicalize_pose(first[0], first[1])
    second_pose = _canonicalize_pose(second[0], second[1])
    if first_pose is None or second_pose is None:
        return float("inf")
    first_pts, first_cfs = first_pose
    second_pts, second_cfs = second_pose
    first_pts = _align_shoulder_yaw(first_pts, first_cfs)
    second_pts = _align_shoulder_yaw(second_pts, second_cfs)
    joints = np.asarray(UPPER_JOINTS + LOWER_JOINTS, dtype=np.intp)
    weights = np.sqrt(first_cfs[joints] * second_cfs[joints])
    distances = np.linalg.norm(first_pts[joints] - second_pts[joints], axis=1)
    total_weight = float(weights.sum())
    if total_weight < 0.1:
        return float("inf")
    return float(np.dot(distances, weights) / total_weight)


def _search_crops(
    rgb: np.ndarray,
    threshold: float,
    windows: list[tuple[str, tuple[int, int, int, int]]],
    source: str,
) -> tuple[Optional[tuple[np.ndarray, np.ndarray]], str]:
    detector = _build_landmarker(threshold)
    candidates: list[tuple[np.ndarray, np.ndarray, str, int, tuple[int, int, int, int]]] = []
    for label, box in windows:
        left, top, right, bottom = box
        crop = np.ascontiguousarray(rgb[top:bottom, left:right])
        # 全圖路徑已測過四向旋轉；裁切階段優先保留原方向以降低成本與文字誤判。
        candidate = _detect_array(crop, detector, rotations=(0,))
        if candidate is None:
            continue
        pts, confs, rot_k = candidate
        candidates.append((pts, confs, label, rot_k, box))

    # 裁切圖較容易把文字或裝飾誤認成人體；近乎重複的視窗不能重複計票。
    best_group: list[int] = []
    best_group_score = -1.0
    poses = [(item[0], item[1]) for item in candidates]
    for pts, confs, _, _, _ in candidates:
        similar = [
            other_index
            for other_index, other_pose in enumerate(poses)
            if _pose_distance_for_consensus((pts, confs), other_pose) <= 0.45
        ]
        similar.sort(key=lambda i: float(candidates[i][1][11:].sum()), reverse=True)
        group: list[int] = []
        for other_index in similar:
            if all(
                _box_iou(candidates[other_index][4], candidates[chosen][4]) <= 0.70
                for chosen in group
            ):
                group.append(other_index)
        group_score = sum(float(candidates[i][1][11:].sum()) for i in group)
        if len(group) >= 5 and (len(group) > len(best_group) or group_score > best_group_score):
            best_group = group
            best_group_score = group_score

    if not best_group:
        return None, ""
    selected = max(best_group, key=lambda i: float(candidates[i][1][11:].sum()))
    pts, confs, label, rot_k, _ = candidates[selected]
    method = f"{source}_consensus{len(best_group)}:{label}:rot{rot_k}:conf{threshold:.2f}"
    return (pts, confs), method


def _detect_3d_pose_with_method(
    image_path: str | Path,
) -> tuple[Optional[tuple[np.ndarray, np.ndarray]], str]:
    with Image.open(image_path) as im:
        pil_image = ImageOps.exif_transpose(im).convert("RGB")
    rgb = np.asarray(pil_image, dtype=np.uint8)
    if rgb.size == 0:
        return None, "not_detected"

    # 先以原圖偵測，保持原本最快且較保守的路徑。
    primary = _detect_array(rgb, _build_landmarker(PRIMARY_CONF), rotations=(0,))
    if primary is not None:
        pts, confs, _ = primary
        return (pts, confs), "full_primary"

    retry = _detect_array(rgb, _build_landmarker(RETRY_CONF))
    if retry is not None:
        pts, confs, _ = retry
        return (pts, confs), "full_retry"

    # 全圖失敗時，從上、下、左、右及不同尺度的重疊區塊重試。
    windows = _crop_windows(pil_image.width, pil_image.height)
    for threshold in (RETRY_CONF, 0.20, 0.15):
        detected, method = _search_crops(rgb, threshold, windows, "crop")
        if detected is not None:
            return detected, method

    # 最後對裁切視窗做對比增強與灰階測試，不改動原始檔案。
    image_variants = (
        ("crop_contrast", np.asarray(ImageOps.autocontrast(pil_image), dtype=np.uint8)),
        ("crop_grayscale", np.asarray(pil_image.convert("L").convert("RGB"), dtype=np.uint8)),
    )
    broad_windows = [
        item for item in windows
        if any(f"w{fraction:.2f}" in item[0] for fraction in (1.00, 0.90, 0.80, 0.70))
    ]
    for source, variant in image_variants:
        detected, method = _search_crops(variant, 0.15, broad_windows, source)
        if detected is not None:
            return detected, method

    return None, "not_detected"


def _detect_3d_pose(image_path: str | Path) -> Optional[tuple[np.ndarray, np.ndarray]]:
    return _detect_3d_pose_with_method(image_path)[0]


def get_pose_with_status(image_path: str | Path) -> tuple[list[float], str]:
    """回傳 132 維骨架向量與偵測路徑，供批次前處理統計使用。"""
    detected, method = _detect_3d_pose_with_method(image_path)
    if detected is None:
        return [], method
    pts, confs = detected
    return pts.reshape(-1).tolist() + confs.tolist(), method


def get_pose(image_path: str | Path) -> list[float]:
    return get_pose_with_status(image_path)[0]


def _canonicalize_pose(coords: np.ndarray, confs: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    pts = np.asarray(coords, dtype=np.float32).reshape(NUM_KEYPOINTS, 3).copy()
    cfs = np.clip(np.nan_to_num(np.asarray(confs, dtype=np.float32).reshape(NUM_KEYPOINTS)), 0.0, 1.0)
    if not np.isfinite(pts).all():
        return None

    def w_mid(idxs):
        w = cfs[list(idxs)]
        return None if float(w.sum()) < 0.15 else np.average(pts[list(idxs)], axis=0, weights=w)

    hip_mid = w_mid((23, 24))
    sh_mid = w_mid((11, 12))
    origin = hip_mid if hip_mid is not None else sh_mid
    if origin is None:
        w = cfs[11:]
        if float(w.sum()) < 1.0:
            return None
        origin = np.average(pts[11:], axis=0, weights=w)

    scale = 0.0
    if hip_mid is not None and sh_mid is not None:
        scale = float(np.linalg.norm(sh_mid - hip_mid))

    if scale < 0.04:
        segs = []
        for a, b in LIMB_LINKS[:8]:
            if cfs[a] >= 0.2 and cfs[b] >= 0.2:
                d = float(np.linalg.norm(pts[a] - pts[b]))
                if d > 0.015:
                    segs.append(d)
        if segs:
            scale = float(np.median(segs)) * 1.6

    if scale < 0.04:
        return None

    normed = (pts - origin) / scale
    return normed.astype(np.float32), cfs


def _yaw_rotate(pts: np.ndarray, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    out = pts.copy()
    x, z = out[:, 0].copy(), out[:, 2].copy()
    out[:, 0] = c * x + s * z
    out[:, 2] = -s * x + c * z
    return out


def _align_shoulder_yaw(pts: np.ndarray, cfs: np.ndarray) -> np.ndarray:
    if cfs[11] < 0.2 or cfs[12] < 0.2:
        return pts
    vec = pts[11] - pts[12]
    yaw = np.degrees(np.arctan2(vec[2], vec[0]))
    return _yaw_rotate(pts, -yaw)


def _compute_angles(pts: np.ndarray, cfs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = JOINT_ANGLES.T
    v1 = pts[a] - pts[b]
    v2 = pts[c] - pts[b]
    denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    ok = denom > 1e-6
    cos_val = np.zeros(len(JOINT_ANGLES), dtype=np.float32)
    cos_val[ok] = np.sum(v1[ok] * v2[ok], axis=1) / denom[ok]
    deg = np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))).astype(np.float32)
    ang_cf = np.minimum.reduce([cfs[a], cfs[b], cfs[c]]).astype(np.float32)
    ang_cf[~ok] = 0.0
    return deg, ang_cf


def _flip_pose(pts: np.ndarray, cfs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m_pts = pts[FLIP_MAP].copy()
    m_pts[:, 0] *= -1.0
    return m_pts, cfs[FLIP_MAP].copy()


def _limb_cosine_distance(q_vecs: np.ndarray, b_vecs: np.ndarray, w_limb: np.ndarray):
    denom = np.linalg.norm(b_vecs, axis=2) * np.linalg.norm(q_vecs, axis=1)[None, :]
    ok = denom > 1e-6
    cos_sim = np.divide(
        np.sum(b_vecs * q_vecs[None, :, :], axis=2),
        denom,
        out=np.zeros_like(denom, dtype=np.float32),
        where=ok,
    )
    err = 0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0))
    w = w_limb * ok
    w_sum = w.sum(axis=1)
    dist = np.divide(
        (err * w).sum(axis=1),
        w_sum,
        out=np.full(len(b_vecs), np.inf, dtype=np.float32),
        where=w_sum > 0.1,
    )
    return dist, w_sum > 0.1


def _cross_pair_distance(
    q_pts: np.ndarray, q_cfs: np.ndarray,
    b_pts: np.ndarray, b_cfs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """計算全域關節對相對距離差（含 3D 與 2D XY 混合，捕捉交疊與收攏）。"""
    p1, p2 = CROSS_PAIRS.T
    q_d3 = np.linalg.norm(q_pts[p1] - q_pts[p2], axis=1)
    b_d3 = np.linalg.norm(b_pts[:, p1] - b_pts[:, p2], axis=2)
    err3 = np.minimum(np.abs(b_d3 - q_d3[None, :]), 2.5) / 2.5

    q_d2 = np.linalg.norm(q_pts[p1, :2] - q_pts[p2, :2], axis=1)
    b_d2 = np.linalg.norm(b_pts[:, p1, :2] - b_pts[:, p2, :2], axis=2)
    err2 = np.minimum(np.abs(b_d2 - q_d2[None, :]), 2.5) / 2.5

    err = 0.5 * (err3 + err2)
    w = np.sqrt(
        np.clip(b_cfs[:, p1] * b_cfs[:, p2], 0.0, 1.0) *
        np.clip(q_cfs[p1] * q_cfs[p2], 0.0, 1.0)[None, :]
    ) * CROSS_WEIGHTS[None, :]
    w_sum = w.sum(axis=1)
    dist = np.divide(
        (err * w).sum(axis=1),
        w_sum,
        out=np.full(len(b_pts), np.inf, dtype=np.float32),
        where=w_sum > 0.1,
    )
    return dist, w_sum > 0.1


def _signed_order_error(q_delta: np.ndarray, bank_delta: np.ndarray) -> np.ndarray:
    """保留關節對的正負順序；明確反轉時給予最低方向差異懲罰。"""
    magnitude_error = np.minimum(
        np.abs(bank_delta - q_delta[None, :]), ORDER_DELTA_CAP
    ) / ORDER_DELTA_CAP
    q_reliable = np.abs(q_delta)[None, :] >= ORDER_SIGN_MARGIN
    bank_reliable = np.abs(bank_delta) >= ORDER_SIGN_MARGIN
    sign_reversed = (q_delta[None, :] * bank_delta < 0.0) & q_reliable & bank_reliable
    return np.maximum(magnitude_error, sign_reversed.astype(np.float32) * 0.5)


def _limb_order_distance(
    q_pts: np.ndarray,
    q_cfs: np.ndarray,
    bank_pts: np.ndarray,
    bank_cfs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """比較腕、踝等關節的上下順序；只在投影重疊時加入深度順序。"""
    first, second = ORDER_PAIRS.T
    q_pair_conf = np.sqrt(np.clip(q_cfs[first] * q_cfs[second], 0.0, 1.0))
    bank_pair_conf = np.sqrt(
        np.clip(bank_cfs[:, first] * bank_cfs[:, second], 0.0, 1.0)
    )
    weights = (
        np.sqrt(np.clip(bank_pair_conf * q_pair_conf[None, :], 0.0, 1.0))
        * ORDER_IMPORTANCE[None, :]
    )

    # MediaPipe world-landmark y 軸的正負在同一資料集中一致；比較帶符號差值，
    # 因此可分辨哪一側的腕／踝較高，而不只比較兩點距離。
    q_vertical = q_pts[first, 1] - q_pts[second, 1]
    bank_vertical = bank_pts[:, first, 1] - bank_pts[:, second, 1]
    vertical_error = _signed_order_error(q_vertical, bank_vertical)
    numerator = (vertical_error * weights).sum(axis=1)
    denominator = weights.sum(axis=1)

    # 深度順序只用於投影上彼此接近的關節對，避免懲罰正常分離的肢體。
    q_projection_distance = np.linalg.norm(
        q_pts[first, :2] - q_pts[second, :2], axis=1
    )
    bank_projection_distance = np.linalg.norm(
        bank_pts[:, first, :2] - bank_pts[:, second, :2], axis=2
    )
    overlapping = (
        (q_projection_distance[None, :] <= ORDER_OVERLAP_DISTANCE)
        & (bank_projection_distance <= ORDER_OVERLAP_DISTANCE)
    )
    q_depth = q_pts[first, 2] - q_pts[second, 2]
    bank_depth = bank_pts[:, first, 2] - bank_pts[:, second, 2]
    depth_error = _signed_order_error(q_depth, bank_depth)
    depth_weights = weights * overlapping
    numerator += (depth_error * depth_weights).sum(axis=1)
    denominator += depth_weights.sum(axis=1)

    distance = np.divide(
        numerator,
        denominator,
        out=np.full(len(bank_pts), np.inf, dtype=np.float32),
        where=denominator > 0.1,
    )
    return distance, denominator > 0.1


def _part_coord_distance(q_pts, q_cfs, b_pts, b_cfs, joint_idxs):
    idx = list(joint_idxs)
    diff = np.linalg.norm(b_pts[:, idx, :] - q_pts[None, idx, :], axis=2)
    err = np.minimum(diff, 2.8)
    w = np.sqrt(np.clip(b_cfs[:, idx] * q_cfs[None, idx], 0.0, 1.0)) * KP_WEIGHTS[None, idx]
    w_sum = w.sum(axis=1)
    dist = np.divide(
        (err * w).sum(axis=1),
        w_sum,
        out=np.full(len(b_pts), np.inf, dtype=np.float32),
        where=w_sum > 0.1,
    )
    return dist, w_sum > 0.1


def compute_hybrid_breakdown(
    q_pts: np.ndarray, q_cfs: np.ndarray, q_ang: np.ndarray, q_ang_cf: np.ndarray,
    b_pts: np.ndarray, b_cfs: np.ndarray, b_ang: np.ndarray, b_ang_cf: np.ndarray,
    balance_alpha: float = BALANCE_ALPHA,
    min_lower_conf: float = MIN_LOWER_CONF,
) -> dict[str, np.ndarray]:
    # 1. 3D 座標距離
    diff = np.linalg.norm(b_pts - q_pts[None, :, :], axis=2)
    coord_err = np.minimum(diff, 2.8)
    w_pt = np.sqrt(np.clip(b_cfs * q_cfs[None, :], 0.0, 1.0)) * KP_WEIGHTS[None, :]
    w_pt_sum = w_pt.sum(axis=1)
    d_coord = np.divide((coord_err * w_pt).sum(axis=1), w_pt_sum,
                        out=np.full(len(b_pts), np.inf, dtype=np.float32), where=w_pt_sum > 0.1)

    # 2. 3D 關節角度差
    w_ang = np.sqrt(np.clip(b_ang_cf * q_ang_cf[None, :], 0.0, 1.0))
    w_ang_sum = w_ang.sum(axis=1)
    ang_err = np.abs(b_ang - q_ang[None, :]) / 180.0
    d_ang = np.divide((ang_err * w_ang).sum(axis=1), w_ang_sum,
                      out=np.zeros(len(b_pts), dtype=np.float32), where=w_ang_sum > 0.1)

    # 3. 3D 與 2D (XY 投影) 骨段方向餘弦距離
    s, e = LIMB_LINKS.T
    w_limb = np.sqrt(
        np.clip(b_cfs[:, s] * b_cfs[:, e], 0.0, 1.0) *
        np.clip(q_cfs[s] * q_cfs[e], 0.0, 1.0)[None, :]
    ) * LIMB_IMPORTANCE[None, :]
    d_limb_3d, ok_limb_3d = _limb_cosine_distance(q_pts[e] - q_pts[s], b_pts[:, e] - b_pts[:, s], w_limb)
    d_limb_2d, ok_limb_2d = _limb_cosine_distance(
        q_pts[e, :2] - q_pts[s, :2],
        b_pts[:, e, :2] - b_pts[:, s, :2],
        w_limb,
    )

    # 4. 全域關節對交疊距離
    d_cross, ok_cross = _cross_pair_distance(q_pts, q_cfs, b_pts, b_cfs)

    # 5. 手腕／腳踝等關節對的有方向上下順序與局部深度順序
    d_order, ok_order = _limb_order_distance(q_pts, q_cfs, b_pts, b_cfs)

    total = np.zeros(len(b_pts), dtype=np.float32)
    tw = np.zeros(len(b_pts), dtype=np.float32)
    for d, valid, alpha in (
        (d_coord, w_pt_sum > 0.1, W_COORD_3D),
        (d_ang, w_ang_sum > 0.1, W_ANGLE_3D),
        (d_limb_3d, ok_limb_3d, W_LIMB_3D),
        (d_limb_2d, ok_limb_2d, W_LIMB_2D),
        (d_cross, ok_cross, W_CROSS),
        (d_order, ok_order, W_ORDER),
    ):
        if alpha > 0.0:
            total += np.where(valid, d * alpha, 0.0)
            tw += valid.astype(np.float32) * alpha
    base_total = np.divide(total, tw, out=np.full(len(b_pts), np.inf, dtype=np.float32), where=tw > 0.0)

    # 5. 選用上下半身落差懲罰（預設 0.0 停用）
    d_upper, ok_upper = _part_coord_distance(q_pts, q_cfs, b_pts, b_cfs, UPPER_JOINTS)
    d_lower, ok_lower = _part_coord_distance(q_pts, q_cfs, b_pts, b_cfs, LOWER_JOINTS)
    both_valid = ok_upper & ok_lower & np.isfinite(d_upper) & np.isfinite(d_lower)
    mismatch = np.where(both_valid, np.abs(d_upper - d_lower), 0.0).astype(np.float32)

    final_total = base_total.copy()
    q_lower_ok = float(np.mean(q_cfs[list(LOWER_JOINTS)])) >= min_lower_conf
    if balance_alpha > 0.0 and q_lower_ok:
        final_total = np.where(both_valid, base_total + balance_alpha * mismatch, base_total)

    return {
        "total": final_total,
        "base": base_total,
        "coord": d_coord,
        "angle": d_ang,
        "limb": d_limb_3d,
        "limb_2d": d_limb_2d,
        "cross": d_cross,
        "order": d_order,
        "upper": d_upper,
        "lower": d_lower,
        "mismatch": mismatch,
    }


def _hybrid_distance(
    q_pts: np.ndarray, q_cfs: np.ndarray, q_ang: np.ndarray, q_ang_cf: np.ndarray,
    b_pts: np.ndarray, b_cfs: np.ndarray, b_ang: np.ndarray, b_ang_cf: np.ndarray,
) -> np.ndarray:
    return compute_hybrid_breakdown(
        q_pts, q_cfs, q_ang, q_ang_cf, b_pts, b_cfs, b_ang, b_ang_cf
    )["total"]


@lru_cache(maxsize=2)
def load_features(feature_path: str, mtime_ns: int):
    del mtime_ns
    names, pts_list, cfs_list = [], [], []
    with open(feature_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "filename" not in reader.fieldnames:
            raise ValueError("features.csv 缺少 filename 欄位")
        has_v = all(f"v{i}" in reader.fieldnames for i in range(NUM_KEYPOINTS))

        for row in reader:
            fn = (row.get("filename") or "").strip()
            if not fn:
                continue
            raw_pts = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
            raw_cfs = np.ones(NUM_KEYPOINTS, dtype=np.float32)
            ok = True
            for i in range(NUM_KEYPOINTS):
                try:
                    raw_pts[i] = [float(row[f"{ax}{i}"]) for ax in "xyz"]
                    if has_v:
                        raw_cfs[i] = float(row[f"v{i}"])
                except (KeyError, TypeError, ValueError):
                    ok = False
                    break
            if not ok:
                continue
            normed = _canonicalize_pose(raw_pts, raw_cfs)
            if normed is None:
                continue
            np_pts, np_cfs = normed
            aligned = _align_shoulder_yaw(np_pts, np_cfs)
            names.append(fn)
            pts_list.append(aligned)
            cfs_list.append(np_cfs)

    if not pts_list:
        return (
            [],
            np.empty((0, NUM_KEYPOINTS, 3), np.float32),
            np.empty((0, NUM_KEYPOINTS), np.float32),
            np.empty((0, len(JOINT_ANGLES)), np.float32),
            np.empty((0, len(JOINT_ANGLES)), np.float32),
        )

    b_pts = np.asarray(pts_list, dtype=np.float32)
    b_cfs = np.asarray(cfs_list, dtype=np.float32)
    ang_res = [_compute_angles(p, c) for p, c in zip(b_pts, b_cfs)]
    b_ang = np.asarray([x[0] for x in ang_res], dtype=np.float32)
    b_ang_cf = np.asarray([x[1] for x in ang_res], dtype=np.float32)
    return names, b_pts, b_cfs, b_ang, b_ang_cf


def search_pose_with_scores(
    target: list[float],
    feature_path: str | Path,
    top_k: int = TOP_K,
) -> list[tuple[str, float]]:
    """以 features.csv 的骨架向量檢索，回傳檔名與距離分數（越低越相似）。"""
    if not target or len(target) != VECTOR_DIM:
        return []
    arr = np.asarray(target, dtype=np.float32)
    normed = _canonicalize_pose(arr[: NUM_KEYPOINTS * 3].reshape(NUM_KEYPOINTS, 3), arr[NUM_KEYPOINTS * 3 :])
    if normed is None:
        return []
    q_pts, q_cfs = normed

    fp = Path(feature_path).resolve()
    if not fp.is_file():
        return []
    names, b_pts, b_cfs, b_ang, b_ang_cf = load_features(str(fp), fp.stat().st_mtime_ns)
    if not names:
        return []

    best = np.full(len(names), np.inf, dtype=np.float32)
    flip_options = (False, True) if ALLOW_MIRROR_MATCH else (False,)
    for flip in flip_options:
        c_pts, c_cfs = _flip_pose(q_pts, q_cfs) if flip else (q_pts, q_cfs)
        aligned = _align_shoulder_yaw(c_pts, c_cfs)
        c_ang, c_ang_cf = _compute_angles(aligned, c_cfs)
        for offset in (-20.0, 0.0, 20.0):
            rot_pts = aligned if offset == 0.0 else _yaw_rotate(aligned, offset)
            d = _hybrid_distance(rot_pts, c_cfs, c_ang, c_ang_cf, b_pts, b_cfs, b_ang, b_ang_cf)
            np.minimum(best, d, out=best)

    order = np.argsort(best, kind="stable")[:max(0, int(top_k))]
    results: list[tuple[str, float]] = []
    for idx in order:
        val = float(best[idx])
        if not np.isfinite(val):
            continue
        if SCORE_CUTOFF is not None and val > SCORE_CUTOFF:
            continue
        results.append((names[idx], val))
    return results


def search_pose(target: list[float], feature_path: str | Path) -> list[str]:
    """相容原有介面，只回傳相似姿勢檔名。"""
    return [name for name, _ in search_pose_with_scores(target, feature_path)]


def query_with_scores(
    image_path: str | Path,
    feature_path: Optional[str | Path] = None,
    top_k: int = TOP_K,
) -> list[tuple[str, float]]:
    pose = get_pose(image_path)
    if not pose:
        return []
    return search_pose_with_scores(pose, feature_path or BASE_DIR / "features.csv", top_k)


def query(image_path: str | Path, feature_path: Optional[str | Path] = None) -> list[str]:
    pose = get_pose(image_path)
    if not pose:
        return []
    return search_pose(pose, feature_path or BASE_DIR / "features.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PoseRank 3D 姿勢檢索（全域交疊增強版）")
    parser.add_argument("image_path")
    parser.add_argument("feature_path", nargs="?")
    parser.add_argument("--scores", action="store_true", help="同時輸出距離分數（越低越相似）")
    args = parser.parse_args()
    if args.scores:
        for filename, score in query_with_scores(args.image_path, args.feature_path):
            print(f"{filename}\t{score:.6f}")
    else:
        print(query(args.image_path, args.feature_path))
