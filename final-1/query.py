"""PoseRank 3D 姿勢檢索模組

特色：
1. 使用 MediaPipe 3D world landmarks 與關鍵點信心值 (33 * 4 = 133 欄特徵格式)。
2. 採用骨盆中心平移與軀幹中位數尺度正規化，減少人物遠近與身形差異。
3. 透過雙肩主軸解析對齊 (Canonical Yaw Alignment) 搭配 ±20 度微調與左右鏡像，
   取代逐一暴力旋轉，兼顧視角不變性與執行速度。
4. 融合三種幾何距離：加權關節位置 (L1/Smooth-L1)、10 組關節夾角、骨段單位向量餘弦距離。
"""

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
TOP_K = 42
SCORE_CUTOFF: Optional[float] = None  # 若要過濾極不相似的圖可填入例如 0.45

PRIMARY_CONF = 0.50
RETRY_CONF = 0.28

# 左右對稱關節索引映射表
LEFT_RIGHT_PAIRS = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)
FLIP_MAP = np.arange(NUM_KEYPOINTS, dtype=np.intp)
for _l, _r in LEFT_RIGHT_PAIRS:
    FLIP_MAP[_l], FLIP_MAP[_r] = _r, _l

# 10 組關鍵夾角：(端點A, 頂點B, 端點C)
JOINT_ANGLES = np.array([
    (11, 13, 15), (12, 14, 16),  # 左右肘
    (13, 11, 23), (14, 12, 24),  # 左右肩軀幹
    (11, 23, 25), (12, 24, 26),  # 左右髖
    (23, 25, 27), (24, 26, 28),  # 左右膝
    (15, 13, 11), (16, 14, 12),  # 補前臂-上臂對偶檢查（可依需求替換為踝關節）
], dtype=np.intp)

# 主要骨段連線與權重
LIMB_LINKS = np.array([
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (11, 12), (23, 24), (11, 23), (12, 24),
], dtype=np.intp)
LIMB_IMPORTANCE = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.25, 1.25, 1.25, 1.25, 0.85, 0.85, 0.95, 0.95],
    dtype=np.float32,
)

# 關鍵點座標權重（加重四肢與軀幹主關節，弱化臉部與手指雜訊）
KP_WEIGHTS = np.zeros(NUM_KEYPOINTS, dtype=np.float32)
KP_WEIGHTS[[11, 12]] = 1.4
KP_WEIGHTS[[13, 14]] = 1.25
KP_WEIGHTS[[15, 16]] = 1.3
KP_WEIGHTS[[23, 24]] = 1.5
KP_WEIGHTS[[25, 26]] = 1.35
KP_WEIGHTS[[27, 28]] = 1.3
KP_WEIGHTS[[29, 30, 31, 32]] = 0.55
KP_WEIGHTS[[17, 18, 19, 20, 21, 22]] = 0.25


@lru_cache(maxsize=2)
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


def _detect_3d_pose(image_path: str | Path) -> Optional[tuple[np.ndarray, np.ndarray]]:
    with Image.open(image_path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    if rgb.size == 0:
        return None

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hit = _extract_from_result(_build_landmarker(PRIMARY_CONF).detect(mp_img))
    if hit is not None:
        return hit

    # 失敗時啟用較低門檻與四向旋轉備援
    retry_model = _build_landmarker(RETRY_CONF)
    best_pose, best_score = None, -1.0
    for rot_k in range(4):
        arr = rgb if rot_k == 0 else np.ascontiguousarray(np.rot90(rgb, rot_k))
        frame = mp_img if rot_k == 0 else mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
        cand = _extract_from_result(retry_model.detect(frame))
        if cand is not None:
            pts, cfs = cand
            if rot_k:
                pts = _undo_rot90(pts, rot_k)
            score = float(cfs[11:].sum())
            if score > best_score:
                best_pose, best_score = (pts, cfs), score
    return best_pose


def get_pose(image_path: str | Path) -> list[float]:
    """對外介面：回傳 132 維 list（33*xyz + 33*confidence），失敗回傳 []。"""
    detected = _detect_3d_pose(image_path)
    if detected is None:
        return []
    pts, cfs = detected
    return pts.reshape(-1).tolist() + cfs.tolist()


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
    """用雙肩水平向量計算偏航角，讓骨架面向接近正前方，減少暴力旋轉次數。"""
    if cfs[11] < 0.2 or cfs[12] < 0.2:
        return pts
    vec = pts[11] - pts[12]  # 左肩減右肩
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


def _hybrid_distance(
    q_pts: np.ndarray, q_cfs: np.ndarray, q_ang: np.ndarray, q_ang_cf: np.ndarray,
    b_pts: np.ndarray, b_cfs: np.ndarray, b_ang: np.ndarray, b_ang_cf: np.ndarray,
) -> np.ndarray:
    # 1. Smooth-L1 座標距離
    diff = np.linalg.norm(b_pts - q_pts[None, :, :], axis=2)
    coord_err = np.minimum(diff, 2.8)
    w_pt = np.sqrt(np.clip(b_cfs * q_cfs[None, :], 0.0, 1.0)) * KP_WEIGHTS[None, :]
    w_pt_sum = w_pt.sum(axis=1)
    d_coord = np.divide((coord_err * w_pt).sum(axis=1), w_pt_sum,
                        out=np.full(len(b_pts), np.inf, dtype=np.float32), where=w_pt_sum > 0.1)

    # 2. 關節角度差異
    w_ang = np.sqrt(np.clip(b_ang_cf * q_ang_cf[None, :], 0.0, 1.0))
    w_ang_sum = w_ang.sum(axis=1)
    ang_err = np.abs(b_ang - q_ang[None, :]) / 180.0
    d_ang = np.divide((ang_err * w_ang).sum(axis=1), w_ang_sum,
                      out=np.zeros(len(b_pts), dtype=np.float32), where=w_ang_sum > 0.1)

    # 3. 骨段方向餘弦距離
    s, e = LIMB_LINKS.T
    qv = q_pts[e] - q_pts[s]
    bv = b_pts[:, e] - b_pts[:, s]
    denom = np.linalg.norm(bv, axis=2) * np.linalg.norm(qv, axis=1)[None, :]
    ok = denom > 1e-6
    cos_sim = np.divide(np.sum(bv * qv[None, :, :], axis=2), denom,
                        out=np.zeros_like(denom, dtype=np.float32), where=ok)
    limb_err = 0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0))
    w_limb = np.sqrt(
        np.clip(b_cfs[:, s] * b_cfs[:, e], 0.0, 1.0) *
        np.clip(q_cfs[s] * q_cfs[e], 0.0, 1.0)[None, :]
    ) * LIMB_IMPORTANCE[None, :] * ok
    w_limb_sum = w_limb.sum(axis=1)
    d_limb = np.divide((limb_err * w_limb).sum(axis=1), w_limb_sum,
                       out=np.full(len(b_pts), np.inf, dtype=np.float32), where=w_limb_sum > 0.1)

    total = np.zeros(len(b_pts), dtype=np.float32)
    tw = np.zeros(len(b_pts), dtype=np.float32)
    for d, valid, alpha in (
        (d_coord, w_pt_sum > 0.1, 0.35),
        (d_ang, w_ang_sum > 0.1, 0.40),
        (d_limb, w_limb_sum > 0.1, 0.25),
    ):
        total += np.where(valid, d * alpha, 0.0)
        tw += valid.astype(np.float32) * alpha
    return np.divide(total, tw, out=np.full(len(b_pts), np.inf, dtype=np.float32), where=tw > 0.0)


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
        return [], np.empty((0, NUM_KEYPOINTS, 3), np.float32), np.empty((0, NUM_KEYPOINTS), np.float32), np.empty((0, len(JOINT_ANGLES)), np.float32), np.empty((0, len(JOINT_ANGLES)), np.float32)

    b_pts = np.asarray(pts_list, dtype=np.float32)
    b_cfs = np.asarray(cfs_list, dtype=np.float32)
    ang_res = [_compute_angles(p, c) for p, c in zip(b_pts, b_cfs)]
    b_ang = np.asarray([x[0] for x in ang_res], dtype=np.float32)
    b_ang_cf = np.asarray([x[1] for x in ang_res], dtype=np.float32)
    return names, b_pts, b_cfs, b_ang, b_ang_cf


def search_pose(target: list[float], feature_path: str | Path) -> list[str]:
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
    for flip in (False, True):
        c_pts, c_cfs = _flip_pose(q_pts, q_cfs) if flip else (q_pts, q_cfs)
        aligned = _align_shoulder_yaw(c_pts, c_cfs)
        c_ang, c_ang_cf = _compute_angles(aligned, c_cfs)
        for offset in (-20.0, 0.0, 20.0):
            rot_pts = aligned if offset == 0.0 else _yaw_rotate(aligned, offset)
            d = _hybrid_distance(rot_pts, c_cfs, c_ang, c_ang_cf, b_pts, b_cfs, b_ang, b_ang_cf)
            np.minimum(best, d, out=best)

    order = np.argsort(best, kind="stable")[:TOP_K]
    results = []
    for idx in order:
        val = float(best[idx])
        if not np.isfinite(val):
            continue
        if SCORE_CUTOFF is not None and val > SCORE_CUTOFF:
            continue
        results.append(names[idx])
    return results


def query(image_path: str | Path, feature_path: Optional[str | Path] = None) -> list[str]:
    pose = get_pose(image_path)
    if not pose:
        return []
    return search_pose(pose, feature_path or BASE_DIR / "features.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PoseRank 3D 姿勢檢索（獨立重構版）")
    parser.add_argument("image_path")
    parser.add_argument("feature_path", nargs="?")
    args = parser.parse_args()
    print(query(args.image_path, args.feature_path))
