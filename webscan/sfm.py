"""COLMAP process boundary: its OpenMP runtime must not share a process with Torch."""

import argparse
import json
from pathlib import Path

from .reconstruction import estimate_scene
from .store import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--single-camera-reason", default=None)
    args = parser.parse_args()
    store = Store(args.data)

    def progress(stage, fraction, message):
        store.update(args.job, stage=stage, progress=fraction, message=message)

    error_path = args.work / "error.txt"
    error_path.unlink(missing_ok=True)
    try:
        scene = estimate_scene(
            args.images,
            args.work,
            progress,
            store.job(args.job)["config"].get("camera_mode", "auto"),
            auto_single_camera_reason=args.single_camera_reason,
        )
    except (RuntimeError, ValueError) as exc:
        args.work.mkdir(parents=True, exist_ok=True)
        error_path.write_text(str(exc), encoding="utf-8")
        raise
    result = {
        **scene,
        "points": scene["points"].tolist(),
        "colors": scene["colors"].tolist(),
    }
    (args.work / "scene.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
