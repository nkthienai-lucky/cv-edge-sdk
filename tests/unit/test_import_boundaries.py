"""AST boundary and static hygiene tests for cv-edge-sdk."""

from __future__ import annotations

import ast
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ("src", "tests", "eval", "ops")

FORBIDDEN_ANYWHERE = {"ultralytics"}
GPU_ISOLATED_MODULES = {"torch", "torchvision", "tensorrt", "PyNvVideoCodec", "triton"}
QDRANT_ISOLATED_MODULES = {"qdrant_client"}

GPU_ALLOWED_FILES = {
    "src/cv_edge_sdk/inference/trt.py",
    "src/cv_edge_sdk/inference/multi_tensor.py",
    "src/cv_edge_sdk/inference/nv12_triton.py",
    "src/cv_edge_sdk/ingest/nvdec_zero_copy.py",
    "src/cv_edge_sdk/ingest/gpu_motion_gate.py",
    "src/cv_edge_sdk/reid/gpu_zero_copy.py",
    "src/cv_edge_sdk/export/trt_builder.py",
    # Manual real-GPU smoke script (not imported by the package or CI): torch/PyNvVideoCodec
    # are imported lazily inside its functions.
    "eval/smoke_nvdec.py",
}
QDRANT_ALLOWED_FILES = {
    "src/cv_edge_sdk/reid/qdrant_gallery.py",
}


def _iter_python_files() -> list[Path]:
    files: list[Path] = []
    for rel_dir in SCAN_DIRS:
        base = REPO_ROOT / rel_dir
        if not base.exists():
            continue
        files.extend(sorted(base.rglob("*.py")))
    return files


def _top_level_root_name(name: str) -> str:
    return name.split(".", 1)[0]


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _inside_function(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    cur: ast.AST | None = node
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return True
        cur = parents.get(cur)
    return False


def test_ast_import_and_api_boundaries() -> None:
    violations: list[str] = []

    for path in _iter_python_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
        parents = _parent_map(tree)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = _top_level_root_name(alias.name)
                    if root in FORBIDDEN_ANYWHERE:
                        violations.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
                    if root in GPU_ISOLATED_MODULES:
                        if rel not in GPU_ALLOWED_FILES:
                            violations.append(
                                f"{rel}:{node.lineno}: '{root}' only allowed in {GPU_ALLOWED_FILES}"
                            )
                        elif not _inside_function(node, parents):
                            violations.append(
                                f"{rel}:{node.lineno}: '{root}' import must be lazy inside function"
                            )
                    if root in QDRANT_ISOLATED_MODULES:
                        if rel not in QDRANT_ALLOWED_FILES:
                            violations.append(
                                f"{rel}:{node.lineno}: '{root}' only allowed in {QDRANT_ALLOWED_FILES}"  # noqa: E501
                            )
                        elif not _inside_function(node, parents):
                            violations.append(
                                f"{rel}:{node.lineno}: '{root}' import must be lazy inside function"
                            )

            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = _top_level_root_name(mod)
                if root in FORBIDDEN_ANYWHERE:
                    violations.append(f"{rel}:{node.lineno}: forbidden import from '{mod}'")
                if root == "cv2" and any(a.name == "imshow" for a in node.names):
                    violations.append(f"{rel}:{node.lineno}: forbidden 'from cv2 import imshow'")
                if root in GPU_ISOLATED_MODULES:
                    if rel not in GPU_ALLOWED_FILES:
                        violations.append(
                            f"{rel}:{node.lineno}: '{root}' only allowed in {GPU_ALLOWED_FILES}"
                        )
                    elif not _inside_function(node, parents):
                        violations.append(
                            f"{rel}:{node.lineno}: '{root}' import must be lazy inside function"
                        )
                if root in QDRANT_ISOLATED_MODULES:
                    if rel not in QDRANT_ALLOWED_FILES:
                        violations.append(
                            f"{rel}:{node.lineno}: '{root}' only allowed in {QDRANT_ALLOWED_FILES}"
                        )
                    elif not _inside_function(node, parents):
                        violations.append(
                            f"{rel}:{node.lineno}: '{root}' import must be lazy inside function"
                        )

            elif isinstance(node, ast.Attribute):
                if (
                    node.attr == "imshow"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "cv2"
                ):
                    violations.append(f"{rel}:{node.lineno}: forbidden 'cv2.imshow'")

            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id == "__import__":
                    violations.append(f"{rel}:{node.lineno}: forbidden dynamic '__import__'")
                elif isinstance(func, ast.Name) and func.id == "getattr":
                    if (
                        len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and node.args[1].value == "imshow"
                    ):
                        violations.append(f"{rel}:{node.lineno}: forbidden getattr(..., 'imshow')")
                elif isinstance(func, ast.Attribute) and func.attr == "import_module":
                    violations.append(f"{rel}:{node.lineno}: forbidden 'importlib.import_module'")

    assert not violations, "Import/API boundary violations:\n" + "\n".join(violations)


def test_cargo_lock_has_no_openssl_sys() -> None:
    cargo_lock = REPO_ROOT / "crates" / "cv-edge-sdk-rs" / "Cargo.lock"
    if not cargo_lock.exists():
        return
    text = cargo_lock.read_text(encoding="utf-8")
    assert 'name = "openssl-sys"' not in text


def test_ffmpeg_capture_options_set_on_import() -> None:
    import cv_edge_sdk  # noqa: F401

    opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
    assert "rtsp_transport;tcp" in opts
