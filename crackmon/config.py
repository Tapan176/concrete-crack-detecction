import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CRACKMON_DATA", ROOT / "var"))
MODEL_PATH = Path(os.environ.get("CRACKMON_MODEL", ROOT / "models" / "crack_resnet50.onnx"))
WEB_DIR = ROOT / "web"
API_KEY = os.environ.get("CRACKMON_API_KEY", "")

MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_VIDEO_BYTES = 600 * 1024 * 1024
MAX_PIXELS = 40_000_000
PROCESS_MAX_SIDE = 1600
