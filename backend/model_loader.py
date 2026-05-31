# backend/model_loader.py
# Mengelola loading model dan prediksi — CPU only

import torch
import pickle
import time
import logging
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger("model_loader")

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
LE_PATH = BASE_DIR/ "label_encoder.pkl"

MODEL_CONFIGS = {
    "DistilBERT": {"path": str(MODELS_DIR / "DistilBERT_final"), "max_len": 256},
    "ModernBERT": {"path": str(MODELS_DIR / "ModernBERT_final"), "max_len": 256},
    "SecureBERT": {"path": str(MODELS_DIR / "SecureBERT_final"), "max_len": 256},
}

DEVICE = torch.device("cpu")

_loaded_models: dict = {}
_label_encoder        = None


def load_label_encoder():
    global _label_encoder
    if _label_encoder is None:
        if not LE_PATH.exists():
            raise FileNotFoundError(
                f"label_encoder.pkl tidak ditemukan di: {LE_PATH}\n"
                "Salin file ini dari hasil training notebook ke root folder proyek."
            )
        with open(LE_PATH, "rb") as f:
            _label_encoder = pickle.load(f)
    return _label_encoder


def load_model(model_name: str):
    if model_name in _loaded_models:
        return _loaded_models[model_name]

    cfg = MODEL_CONFIGS.get(model_name)
    if cfg is None:
        raise ValueError(f"Model '{model_name}' tidak dikenal. Pilihan: {list(MODEL_CONFIGS)}")

    model_path = cfg["path"]
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Folder model tidak ditemukan: {model_path}\n"
            "Salin folder model dari Google Drive ke folder models/."
        )

    logger.info(f"Memuat {model_name} ke CPU...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_path, ignore_mismatched_sizes=True
    ).to(DEVICE)
    model.eval()

    _loaded_models[model_name] = {
        "tokenizer": tokenizer,
        "model":     model,
        "max_len":   cfg["max_len"],
    }
    logger.info(f"{model_name} siap.")
    return _loaded_models[model_name]


def list_available_models() -> list:
    return [n for n, c in MODEL_CONFIGS.items() if Path(c["path"]).exists()]


def predict_single(text: str, model_name: str) -> dict:
    le  = load_label_encoder()
    obj = load_model(model_name)

    tokenizer = obj["tokenizer"]
    model     = obj["model"]
    max_len   = obj["max_len"]

    start = time.perf_counter()

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=max_len,
        padding="max_length",
        return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs    = torch.softmax(logits, dim=-1).numpy()[0]
    pred_idx = int(probs.argmax())
    elapsed  = (time.perf_counter() - start) * 1000

    classes    = le.classes_
    all_scores = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

    return {
        "severity":          le.inverse_transform([pred_idx])[0],
        "confidence":        round(float(probs[pred_idx]), 4),
        "inference_time_ms": round(elapsed, 2),
        "all_scores":        all_scores,
        "model_used":        model_name,
    }
