"""Build the serving bundle's `serving.json` from MLflow and dataset metadata.

The model file itself is the `model.pt2` MLflow logged; it is copied unchanged. Everything the
server needs besides the weights (class names, preprocessing, provenance) goes into serving.json.
"""

from src.deployment.classifier import MODEL_FILE


def serving_info(
    *,
    registered_model: str,
    alias: str,
    version: str,
    model_tags: dict,
    logged_model_id: str,
    run_id: str,
    model_metadata: dict,
    run_params: dict,
    dataset_metadata: dict,
    torch_version: str,
) -> dict:
    classes = list(model_metadata["classes"])
    if classes != list(dataset_metadata["classes"]):
        raise ValueError("the model's classes do not match the dataset metadata")
    norm = dataset_metadata["normalization"]
    return {
        "classes": classes,
        "preprocessing": {
            "crop_size": int(dataset_metadata["image_size"]),
            "input_size": int(run_params["input_size"]),
            "mean": list(norm["mean"]),
            "std": list(norm["std"]),
        },
        "model_file": MODEL_FILE,
        "format": f"torch.export program (pt2), torch {torch_version}",
        "source": {
            "registered_model": registered_model,
            "version": str(version),
            "alias": alias,
            "model_uri": f"models:/{registered_model}/{version}",
            "logged_model_id": logged_model_id,
            "run_id": run_id,
            "val_accuracy": model_metadata.get("val_accuracy"),
            "katib_trial": model_tags.get("katib_trial"),
            "search_algorithm": model_tags.get("search_algorithm"),
        },
    }
