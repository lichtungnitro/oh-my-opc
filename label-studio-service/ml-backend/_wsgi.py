from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from label_studio_ml.api import init_app
from label_studio_ml.model import JobManager
from model import MODEL_DIR, OpenRouterTextClassifier


def get_previous_job_result(
    self: JobManager, model_version: str | None = None
) -> dict[str, Any]:
    result = read_previous_job_result(self, model_version)
    return result or {}


def get_last_job_result(
    self: JobManager, skip_empty_results: bool = True
) -> dict[str, Any] | None:
    return read_previous_job_result(self)


def read_previous_job_result(
    self: JobManager, model_version: str | None = None
) -> dict[str, Any] | None:
    if not hasattr(self, "_job_dir"):
        return None

    if model_version:
        return read_job_result(self, str(model_version))

    try:
        job_ids = self.iter_finished_jobs()
        for job_id in job_ids:
            result = read_job_result(self, str(job_id))
            if result:
                return result
    except Exception:
        return None

    return None


def read_job_result(self: JobManager, job_id: str) -> dict[str, Any] | None:
    job_dir = Path(self._job_dir(job_id))  # type: ignore[attr-defined]
    result_file = job_dir / getattr(self, "JOB_RESULT", "job_result.json")
    if not result_file.exists():
        return None

    try:
        result = self.get_result_from_job_id(job_id)
    except Exception:
        return None

    return result if isinstance(result, dict) else None


JobManager.get_result = get_previous_job_result
JobManager.get_result_from_last_job = get_last_job_result

app: Any = init_app(model_class=OpenRouterTextClassifier, model_dir=str(MODEL_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=9090, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app.run(host=args.host, port=args.port)
