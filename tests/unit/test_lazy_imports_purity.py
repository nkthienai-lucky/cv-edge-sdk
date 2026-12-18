"""Unit tests enforcing lazy imports across cv_edge_sdk.reid and cv_edge_sdk.tracking."""

from __future__ import annotations

import subprocess
import sys


def test_reid_and_tracking_imports_are_lazy_regarding_cv2_and_rust() -> None:
    """Verify importing reid/tracking or Python UnifiedTracker avoids eager cv2/Rust loads."""
    code = (
        "import sys\n"
        "import cv_edge_sdk\n"
        "import cv_edge_sdk.reid\n"
        "import cv_edge_sdk.reid.quality_gate\n"
        "import cv_edge_sdk.reid.pooling\n"
        "import cv_edge_sdk.reid.gallery\n"
        "import cv_edge_sdk.tracking\n"
        "from cv_edge_sdk.tracking import UnifiedTracker\n"
        "trk = UnifiedTracker(backend='python')\n"
        "assert trk._backend_name == 'python'\n"
        "assert trk.update([], 0, 0) == []\n"
        "forbidden = {'cv2', 'torch', 'onnxruntime', 'cv_edge_sdk_rs'}\n"
        "loaded = sorted(forbidden.intersection(sys.modules))\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
        "import importlib.util\n"
        "has_rs = importlib.util.find_spec('cv_edge_sdk_rs') is not None\n"
        "from cv_edge_sdk.tracking.tracker import RustMultiCamEngine\n"
        "if has_rs:\n"
        "    assert RustMultiCamEngine is not None\n"
        "else:\n"
        "    assert RustMultiCamEngine is None\n"
        "assert cv_edge_sdk.__version__ == '0.6.2'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
