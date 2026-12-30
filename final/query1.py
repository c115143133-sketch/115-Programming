"""33 個點的 2D 座標，直接用歐氏距離比對。"""
import csv
import os
from functools import lru_cache
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def detector():
    # OJ 會提供 POSE_MODEL。在自己的電腦也可以把模型放在程式旁。
    model = Path(os.environ.get("POSE_MODEL", HERE / "pose_landmarker_lite.task"))
    if not model.exists():
        model = HERE.parent.parent / "pose_landmarker_lite.task"
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def _normalize_points(points):
    if points.shape != (33, 2):
        return []

    points = points.copy()
    points -= (points[23] + points[24]) / 2
    scale = np.max(np.ptp(points, axis=0))
    if scale <= np.finfo(float).eps:
        return []
    points /= scale

    vector = points.reshape(-1)
    norm = np.linalg.norm(vector)
    if norm <= np.finfo(float).eps:
        return []
    return (vector / norm).tolist()


def get_pose(image_path):
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    pad_x = max(16, round(width * 0.08))
    pad_y = max(16, round(height * 0.08))
    padded = np.pad(
        rgb,
        ((pad_y, pad_y), (pad_x, pad_x), (0, 0)),
        mode="constant",
        constant_values=127,
    )

    # 依序嘗試原圖、加邊圖、水平鏡像與鏡像加邊圖；結果一律映回原圖座標。
    attempts = [
        (rgb, 0, 0, False),
        (padded, pad_x, pad_y, False),
        (np.ascontiguousarray(rgb[:, ::-1]), 0, 0, True),
        (np.ascontiguousarray(padded[:, ::-1]), pad_x, pad_y, True),
    ]
    for candidate, border_x, border_y, mirrored in attempts:
        result = detector().detect(
            mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(candidate),
            )
        )
        if not result.pose_landmarks:
            continue

        # 順序是 x0, y0, ... x32, y32。鏡像命中時先還原左右方向。
        points = np.array(
            [[point.x, point.y] for point in result.pose_landmarks[0]],
            dtype=float,
        )
        if points.shape != (33, 2):
            continue
        if mirrored:
            points[:, 0] = 1 - points[:, 0]
        if border_x or border_y:
            points[:, 0] = (points[:, 0] * (width + 2 * border_x) - border_x) / width
            points[:, 1] = (points[:, 1] * (height + 2 * border_y) - border_y) / height

        vector = _normalize_points(points)
        if vector:
            return vector
    return []


@lru_cache(maxsize=1)
def load_features(feature_path):
    names, vectors = [], []
    with open(feature_path, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        next(rows)  # 略過標題列
        for row in rows:
            if row[1]:  # 未偵測到人體的圖片不參與比對
                names.append(row[0])
                vectors.append([float(value) for value in row[1:]])
    return names, np.array(vectors)


def query(image_path, feature_path):
    target = get_pose(image_path)
    if not target:
        return []

    names, vectors = load_features(feature_path)
    if not names:
        return []
    distances = np.linalg.norm(vectors - target, axis=1)
    nearest = np.argsort(distances)[:45]
    return [names[i] for i in nearest]


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("請在 query.py 後面加上查詢圖片的路徑")
    print(query(sys.argv[1], HERE / "features.csv"))
