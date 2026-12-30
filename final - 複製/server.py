"""Local PoseRank HTTP backend; retrieval stays in the existing query.py."""

from __future__ import annotations

import argparse
import base64
import binascii
import csv
import json
import mimetypes
import tempfile
from email import policy
from email.parser import BytesParser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import query


BASE_DIR = Path(__file__).resolve().parent
FEATURES_CSV = BASE_DIR / "features.csv"
STUDENT_IMAGES = BASE_DIR / "student" / "images"
FALLBACK_IMAGES = BASE_DIR / "images"
IMAGE_DIR = STUDENT_IMAGES if STUDENT_IMAGES.is_dir() else FALLBACK_IMAGES
MAX_BODY_BYTES = 24 * 1024 * 1024
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _relative_image_dir() -> str:
    try:
        return IMAGE_DIR.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return IMAGE_DIR.name


@lru_cache(maxsize=4)
def _feature_stats(path: str, mtime_ns: int) -> tuple[int, int, int]:
    """Return CSV rows, columns, and rows accepted by query.py's index loader."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        rows = sum(1 for _ in reader)
    searchable_names, *_ = query.load_features(path, mtime_ns)
    return rows, len(header), len(searchable_names)


@lru_cache(maxsize=8)
def _image_names(directory: str, mtime_ns: int) -> tuple[str, ...]:
    del mtime_ns
    root = Path(directory)
    if not root.is_dir():
        return ()
    return tuple(
        sorted(
            item.name
            for item in root.iterdir()
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        )
    )


def _safe_image_path(raw_name: str) -> Path | None:
    """Resolve one image basename under IMAGE_DIR; reject traversal and symlink escapes."""
    name = unquote(raw_name)
    if (
        not name
        or name in {".", ".."}
        or "\x00" in name
        or "/" in name
        or "\\" in name
        or ":" in name
    ):
        return None
    root = IMAGE_DIR.resolve()
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root):
        return None
    if not candidate.is_file() or candidate.suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    return candidate


class PoseRankHandler(BaseHTTPRequestHandler):
    server_version = "PoseRankLocal/1.0"

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: dict, status: int = 200) -> None:
        self._send_bytes(
            json.dumps(data, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status,
        )

    def _send_error_json(self, message: str, status: int) -> None:
        self._send_json({"ok": False, "error": message}, status)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = unquote(parsed.path)

        if path == "/":
            page = BASE_DIR / "index.html"
            if not page.is_file():
                self._send_error_json("找不到 index.html", 404)
                return
            self._send_bytes(page.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/status":
            exists = FEATURES_CSV.is_file()
            rows = columns = searchable = 0
            if exists:
                stat = FEATURES_CSV.stat()
                try:
                    rows, columns, searchable = _feature_stats(
                        str(FEATURES_CSV.resolve()), stat.st_mtime_ns
                    )
                except (OSError, csv.Error, UnicodeError, ValueError, TypeError):
                    exists = False
            names = _image_names(
                str(IMAGE_DIR), IMAGE_DIR.stat().st_mtime_ns if IMAGE_DIR.is_dir() else 0
            )
            self._send_json(
                {
                    "ok": True,
                    "features_exists": exists,
                    "features_rows": rows,
                    "features_columns": columns,
                    "features_searchable": searchable,
                    "features_unindexed": max(rows - searchable, 0),
                    "images_count": len(names),
                    "images_dir": _relative_image_dir(),
                    "max_top_k": int(query.TOP_K),
                }
            )
            return

        if path == "/api/samples":
            params = parse_qs(parsed.query)
            try:
                limit = int(params.get("limit", ["120"])[0])
            except (TypeError, ValueError):
                limit = 120
            limit = max(1, min(limit, 500))
            names = _image_names(
                str(IMAGE_DIR), IMAGE_DIR.stat().st_mtime_ns if IMAGE_DIR.is_dir() else 0
            )
            self._send_json(
                {
                    "ok": True,
                    "count": len(names),
                    "images_dir": _relative_image_dir(),
                    "samples": list(names[:limit]),
                }
            )
            return

        if path.startswith("/images/"):
            image_path = _safe_image_path(path[len("/images/") :])
            if image_path is None:
                self._send_error_json("圖片不存在或路徑不允許", 404)
                return
            content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
            self._send_bytes(image_path.read_bytes(), content_type)
            return

        self._send_error_json("找不到此路徑", 404)

    def _read_form(self) -> dict[str, tuple[bytes, str | None]]:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Content-Length 格式錯誤") from exc
        if content_length <= 0:
            raise ValueError("請提供查詢圖片")
        if content_length > MAX_BODY_BYTES:
            raise OverflowError("上傳內容超過 24 MB 限制")

        body = self.rfile.read(content_length)
        if len(body) != content_length:
            raise ValueError("請求內容不完整")

        content_type = self.headers.get("Content-Type", "")
        if content_type.lower().startswith("multipart/form-data"):
            envelope = (
                f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii")
                + body
            )
            message = BytesParser(policy=policy.default).parsebytes(envelope)
            if not message.is_multipart():
                raise ValueError("multipart 表單格式錯誤")
            fields: dict[str, tuple[bytes, str | None]] = {}
            for part in message.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if name:
                    fields[str(name)] = (part.get_payload(decode=True) or b"", part.get_filename())
            return fields

        if content_type.lower().startswith("application/json"):
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError("JSON 格式錯誤") from exc
            if not isinstance(payload, dict):
                raise ValueError("JSON 根節點必須是物件")
            fields: dict[str, tuple[bytes, str | None]] = {}
            if payload.get("sample") is not None:
                fields["sample"] = (str(payload["sample"]).encode("utf-8"), None)
            if payload.get("top_k") is not None:
                fields["top_k"] = (str(payload["top_k"]).encode("ascii"), None)
            encoded = payload.get("image_base64", payload.get("image_data"))
            if encoded:
                encoded = str(encoded)
                if encoded.startswith("data:") and "," in encoded:
                    encoded = encoded.split(",", 1)[1]
                try:
                    image_bytes = base64.b64decode(encoded, validate=True)
                except (ValueError, binascii.Error) as exc:
                    raise ValueError("圖片 Base64 格式錯誤") from exc
                fields["image"] = (image_bytes, str(payload.get("filename", "query.jpg")))
            return fields

        raise ValueError("僅支援 multipart/form-data 或 application/json")

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/search":
            self._send_error_json("找不到此 API", 404)
            return
        if not FEATURES_CSV.is_file():
            self._send_error_json("找不到 features.csv，請先建立特徵庫", 503)
            return

        try:
            fields = self._read_form()
        except OverflowError as exc:
            self._send_error_json(str(exc), 413)
            return
        except (ValueError, UnicodeError) as exc:
            self._send_error_json(str(exc), 400)
            return

        image_bytes, client_filename = fields.get("image", (b"", None))
        sample_bytes, _ = fields.get("sample", (b"", None))
        top_k_bytes, _ = fields.get("top_k", (b"42", None))
        try:
            requested_top_k = int(top_k_bytes.decode("ascii").strip())
        except (UnicodeError, ValueError):
            requested_top_k = int(query.TOP_K)
        top_k = max(1, min(requested_top_k, int(query.TOP_K)))

        temp_path: Path | None = None
        query_name = "上傳圖片"
        try:
            if image_bytes:
                if len(image_bytes) > MAX_BODY_BYTES:
                    self._send_error_json("圖片超過 24 MB 限制", 413)
                    return
                suffix = Path((client_filename or "query.jpg").replace("\\", "/")).suffix.lower()
                if suffix not in IMAGE_EXTENSIONS:
                    self._send_error_json("只支援 JPG、PNG 或 WEBP 圖片", 415)
                    return
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                    temp_file.write(image_bytes)
                    temp_path = Path(temp_file.name)
                pose = query.get_pose(temp_path)
            elif sample_bytes:
                try:
                    sample_name = sample_bytes.decode("utf-8").strip()
                except UnicodeError:
                    self._send_error_json("圖庫檔名格式錯誤", 400)
                    return
                image_path = _safe_image_path(sample_name)
                if image_path is None:
                    self._send_error_json("圖庫圖片不存在或路徑不允許", 404)
                    return
                pose = query.get_pose(image_path)
                query_name = image_path.name
            else:
                self._send_error_json("請上傳圖片或選擇圖庫圖片", 400)
                return

            if not pose:
                self._send_error_json("未偵測到人體，請更換圖片後重試", 422)
                return

            results = query.search_pose(pose, FEATURES_CSV)[:top_k]
            feature_names, *_ = query.load_features(
                str(FEATURES_CSV.resolve()), FEATURES_CSV.stat().st_mtime_ns
            )
            self._send_json(
                {
                    "ok": True,
                    "query": query_name,
                    "count": len(results),
                    "feature_bank_size": len(feature_names),
                    "results": [
                        {"rank": index, "filename": name}
                        for index, name in enumerate(results, 1)
                    ],
                }
            )
        except Exception as exc:
            self._send_error_json(f"檢索失敗：{exc}", 500)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="PoseRank 3D 本機 HTTP 介面")
    parser.add_argument("--host", default="127.0.0.1", help="預設只監聽本機")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), PoseRankHandler)
    actual_host, actual_port = server.server_address[:2]
    print(f"PoseRank server: http://{actual_host}:{actual_port}", flush=True)
    print(f"Image directory: {_relative_image_dir()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping PoseRank server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
