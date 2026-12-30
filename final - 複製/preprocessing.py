"""離線建庫腳本：輸出 133 欄 (filename + 33*xyz + 33*v) 的 features.csv 與 submission.zip。"""
import csv
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from query import get_pose

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGES = BASE_DIR / "student" / "images"


def build_bank(folder: Path):
    images = sorted(folder.glob("*.jpg"))
    if not images:
        raise SystemExit(f"找不到 JPG 圖片：{folder}")

    header = ["filename"]
    for i in range(33):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    for i in range(33):
        header.append(f"v{i}")

    missing = 0
    out_csv = BASE_DIR / "features.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, img in enumerate(images, 1):
            vec = get_pose(img)
            if not vec or len(vec) != 132:
                missing += 1
                row = [""] * 132
            else:
                row = [f"{v:.6f}" for v in vec]
            writer.writerow([img.name] + row)
            if idx % 250 == 0 or idx == len(images):
                print(f"{idx}/{len(images)}，未偵測到人體 {missing} 張", flush=True)

    out_zip = BASE_DIR / "submission.zip"
    with ZipFile(out_zip, "w", ZIP_DEFLATED) as z:
        z.write(BASE_DIR / "query.py", "query.py")
        z.write(out_csv, "features.csv")
    print(f"已完成：{out_csv} 與 {out_zip}", flush=True)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGES
    build_bank(target)
