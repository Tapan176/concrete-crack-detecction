import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CRACKMON_DATA", ROOT / "var"))
MODEL_PATH = Path(os.environ.get("CRACKMON_MODEL", ROOT / "models" / "crack_resnet50.onnx"))
WEB_DIR = ROOT / "web"
API_KEY = os.environ.get("CRACKMON_API_KEY", "")
# Optional: use a Roboflow segmentation model instead of the local ONNX classifier.
# ROBOFLOW_API_KEY is read by nothing else and never returned by the API.
ROBOFLOW_MODEL = os.environ.get("CRACKMON_ROBOFLOW_MODEL", "")  # "<project>/<version>"
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "")
ROBOFLOW_CONFIDENCE = float(os.environ.get("CRACKMON_ROBOFLOW_CONFIDENCE", "0.3"))

MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_VIDEO_BYTES = 600 * 1024 * 1024
MAX_PIXELS = 40_000_000
PROCESS_MAX_SIDE = 1600
