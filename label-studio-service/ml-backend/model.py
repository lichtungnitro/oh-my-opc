from __future__ import annotations

import json
import os
import requests
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from label_studio_ml.model import LabelStudioMLBase
from requests.adapters import HTTPAdapter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from urllib3.util.retry import Retry


OPENROUTER_URL: str = "https://openrouter.ai/api/v1/chat/completions"
MODEL_DIR: Path = Path(os.getenv("LOCAL_MODEL_DIR", "/app/models"))

Task = dict[str, Any]
Prediction = dict[str, Any]
TrainingExample = tuple[str, str]


class OpenRouterTextClassifier(LabelStudioMLBase):
    TRAIN_EVENTS = (*LabelStudioMLBase.TRAIN_EVENTS, "START_TRAINING")

    _session: requests.Session

    def setup(self) -> dict[str, str]:
        return {"model_version": self._model_version()}

    def predict(
        self,
        tasks: list[Task],
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[Prediction]:
        predictions: list[Prediction] = []

        for task in tasks:
            text = self._extract_text(task)
            label, score = self._classify(text)

            predictions.append(
                {
                    "result": [
                        {
                            "from_name": os.getenv("LS_FROM_NAME", "sentiment"),
                            "to_name": os.getenv("LS_TO_NAME", "text"),
                            "type": "choices",
                            "value": {"choices": [label]},
                        }
                    ],
                    "score": score,
                    "model_version": self._model_version(),
                }
            )

        return predictions

    def fit(
        self,
        tasks: list[Task],
        workdir: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            return self._fit(tasks, workdir=workdir, **kwargs)
        except Exception as exc:
            return {
                "status": "error",
                "reason": "training_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    def _fit(
        self,
        tasks: list[Task],
        workdir: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        data = kwargs.get("data") or {}
        event = str(kwargs.get("event") or "manual")
        project_id = self._extract_project_id(data)

        if project_id:
            project = self._extract_project(data) or self._get_label_studio_project(
                project_id
            )
            if not self._project_is_ready(project):
                return {
                    "status": "skipped",
                    "reason": "project_not_fully_annotated",
                    "event": event,
                    "project_id": project_id,
                }
            tasks = self._fetch_annotated_tasks(project_id)

        examples = self._extract_training_examples(tasks)
        return self._train_local_classifier(
            examples,
            project_id=project_id,
            event=event,
            workdir=workdir,
        )

    def _extract_text(self, task: Task) -> str:
        data = task.get("data", {})
        value = data.get(os.getenv("LS_TO_NAME", "text"), "")

        if isinstance(value, str) and value.startswith(
            ("http://", "https://", "/data/")
        ):
            local_path = self.get_local_path(value)
            with open(local_path, "r", encoding="utf-8") as f:
                return f.read()

        return str(value)

    def _classify(self, text: str) -> tuple[str, float]:
        labels = [
            x.strip()
            for x in os.getenv("LS_LABELS", "Positive,Negative,Neutral").split(",")
        ]
        model = os.getenv("OPENROUTER_MODEL", "minimax/minimax-m2.5")

        response = self._get_session().post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                "Content-Type": "application/json",
                "Connection": "close",
            },
            json={
                "model": model,
                "temperature": 0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Classify the text into exactly one of these labels: "
                            f"{', '.join(labels)}. Return only the label."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
            },
            timeout=60,
        )
        response.raise_for_status()

        answer = response.json()["choices"][0]["message"]["content"].strip()

        for label in labels:
            if answer.lower() == label.lower():
                return label, 0.8

        return labels[0], 0.3

    def _get_session(self) -> requests.Session:
        if not hasattr(self, "_session"):
            self._session = self._create_session()
        return self._session

    def _model_version(self) -> str:
        return (
            os.getenv("MODEL_VERSION") or os.getenv("OPENROUTER_MODEL") or "openrouter"
        )

    def _create_session(self) -> requests.Session:
        retry = Retry(
            total=int(os.getenv("OPENROUTER_MAX_RETRIES", "3")),
            connect=3,
            read=3,
            backoff_factor=float(os.getenv("OPENROUTER_RETRY_BACKOFF", "1")),
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods={"POST"},
            raise_on_status=False,
        )
        session = requests.Session()
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def _extract_project_id(self, data: dict[str, Any]) -> str | None:
        project = data.get("project")
        if isinstance(project, dict):
            project_id = project.get("id")
            return str(project_id) if project_id is not None else None
        if project is not None:
            return str(project)
        return None

    def _extract_project(self, data: dict[str, Any]) -> dict[str, Any] | None:
        project = data.get("project")
        return project if isinstance(project, dict) else None

    def _get_label_studio_project(self, project_id: str) -> dict[str, Any]:
        response = self._get_session().get(
            f"{self._label_studio_url()}/api/projects/{project_id}",
            headers=self._label_studio_headers(),
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def _project_is_ready(self, project: dict[str, Any]) -> bool:
        if os.getenv("TRAIN_WHEN_PROJECT_COMPLETE", "true").lower() == "false":
            return True

        total = int(project.get("task_number") or 0)
        finished = int(
            project.get("finished_task_number")
            or project.get("num_tasks_with_annotations")
            or 0
        )
        return total > 0 and finished >= total

    def _fetch_annotated_tasks(self, project_id: str) -> list[Task]:
        tasks: list[Task] = []
        next_url: str | None = f"{self._label_studio_url()}/api/tasks/"
        params: dict[str, Any] | None = {
            "project": project_id,
            "fields": "all",
            "only_annotated": "true",
            "page_size": 100,
        }

        while next_url:
            response = self._get_session().get(
                next_url,
                headers=self._label_studio_headers(),
                params=params,
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, list):
                tasks.extend(payload)
                break

            results = payload.get("results") or payload.get("tasks") or []
            tasks.extend(results)
            next_url = payload.get("next")
            params = None

        return tasks

    def _extract_training_examples(self, tasks: list[Task]) -> list[TrainingExample]:
        examples: list[TrainingExample] = []

        for task in tasks:
            text = self._extract_text(task)
            label = self._extract_label(task)
            if text and label:
                examples.append((text, label))

        return examples

    def _extract_label(self, task: Task) -> str | None:
        from_name = os.getenv("LS_FROM_NAME", "sentiment")
        annotations = task.get("annotations") or []

        for annotation in annotations:
            if annotation.get("was_cancelled"):
                continue
            for result in annotation.get("result") or []:
                if result.get("from_name") != from_name:
                    continue
                value = result.get("value") or {}
                choices = value.get("choices") or value.get("labels") or []
                if choices:
                    return str(choices[0])

        return None

    def _train_local_classifier(
        self,
        examples: list[TrainingExample],
        project_id: str | None,
        event: str,
        workdir: str | None,
    ) -> dict[str, Any]:
        label_counts = Counter(label for _, label in examples)

        if len(label_counts) < 2:
            return {
                "status": "skipped",
                "reason": "need_at_least_two_labels",
                "label_counts": dict(label_counts),
            }

        classifier = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )
        texts = [text for text, _ in examples]
        labels = [label for _, label in examples]
        classifier.fit(texts, labels)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        artifact_dir = Path(workdir) if workdir else MODEL_DIR
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model_name = f"classifier_project_{project_id or 'manual'}"
        model_path = MODEL_DIR / f"{model_name}.joblib"
        metadata_path = MODEL_DIR / f"{model_name}.json"
        job_model_path = artifact_dir / "classifier.joblib"
        job_metadata_path = artifact_dir / "metadata.json"
        trained_at = datetime.now(timezone.utc).isoformat()

        joblib.dump(classifier, model_path)
        joblib.dump(classifier, job_model_path)
        metadata = {
            "status": "trained",
            "event": event,
            "project_id": project_id,
            "trained_at": trained_at,
            "num_examples": len(examples),
            "label_counts": dict(label_counts),
            "model_type": "tfidf_logistic_regression",
            "model_path": str(model_path),
            "metadata_path": str(metadata_path),
            "job_model_path": str(job_model_path),
            "job_metadata_path": str(job_metadata_path),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        job_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata

    def _label_studio_url(self) -> str:
        return os.getenv("LABEL_STUDIO_URL", "http://nginx:8085").rstrip("/")

    def _label_studio_headers(self) -> dict[str, str]:
        api_key = os.getenv("LABEL_STUDIO_LEGACY_TOKEN")
        if not api_key:
            raise RuntimeError("LABEL_STUDIO_LEGACY_TOKEN is required for training")
        return {"Authorization": f"Token {api_key}"}
