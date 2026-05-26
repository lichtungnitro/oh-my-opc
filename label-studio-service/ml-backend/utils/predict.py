import joblib

root_dir: Path = Path(__file__).parent.parent
model_path: Path = root_dir / "models" / "classifier.joblib"

model: Pipeline = joblib.load(model_path)
utterances: list[str] = [
    "This is amazing",
    "It's okay, nothing special",
    "I hate it",
]
predictions: list[str] = model.predict(utterances)
print(predictions)
