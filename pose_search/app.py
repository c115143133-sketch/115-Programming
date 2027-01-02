"""Streamlit Cloud entry point; run the app kept in the course folder."""

from pathlib import Path
import runpy
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE_DIR = REPOSITORY_ROOT / "full text"
sys.path.insert(0, str(APP_SOURCE_DIR))
runpy.run_path(str(APP_SOURCE_DIR / "search_app.py"), run_name="__main__")
