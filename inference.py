from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from model import LiteAttnRAINet

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "best_model.pth"
IMAGE_SIZE = 128
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

CLASS_DETAILS = {
    "Tomato___Bacterial_spot": {
        "summary": (
            "Bacterial spot usually appears as dark, water-soaked lesions that "
            "expand across leaves and fruit."
        ),
        "recommendation": (
            "Remove badly affected leaves, avoid overhead watering, and keep tools "
            "and hands clean between plants."
        ),
    },
    "Tomato___Early_blight": {
        "summary": (
            "Early blight often shows concentric brown rings and starts on older leaves."
        ),
        "recommendation": (
            "Prune infected foliage, improve airflow, and monitor moisture around the canopy."
        ),
    },
    "Tomato___Late_blight": {
        "summary": (
            "Late blight spreads quickly in humid weather and can create dark, fast-growing patches."
        ),
        "recommendation": (
            "Isolate affected plants quickly and inspect nearby leaves and stems for fresh lesions."
        ),
    },
    "Tomato___Leaf_Mold": {
        "summary": (
            "Leaf mold commonly creates pale yellow spots on top of leaves with mold underneath."
        ),
        "recommendation": (
            "Reduce humidity, increase spacing or ventilation, and avoid keeping leaves wet for long periods."
        ),
    },
    "Tomato___Septoria_leaf_spot": {
        "summary": (
            "Septoria leaf spot usually produces many small circular lesions with darker borders."
        ),
        "recommendation": (
            "Remove lower infected leaves, keep soil splash off foliage, and check sanitation around the bed."
        ),
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "summary": (
            "Spider mite stress can lead to stippling, bronzing, and fine webbing on leaf surfaces."
        ),
        "recommendation": (
            "Inspect the underside of leaves, manage dry conditions, and check surrounding plants for mite activity."
        ),
    },
    "Tomato___Target_Spot": {
        "summary": (
            "Target spot often causes brown lesions with defined margins that enlarge over time."
        ),
        "recommendation": (
            "Remove severely damaged leaves and continue scouting nearby foliage for expanding target-like spots."
        ),
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "summary": (
            "This virus can cause leaf curling, yellowing, and reduced plant vigor."
        ),
        "recommendation": (
            "Separate symptomatic plants when possible and watch for whitefly pressure in the crop."
        ),
    },
    "Tomato___Tomato_mosaic_virus": {
        "summary": (
            "Tomato mosaic virus may create mottled light-dark patterns and distorted growth."
        ),
        "recommendation": (
            "Avoid handling healthy plants after infected ones without cleaning hands, tools, and surfaces."
        ),
    },
    "Tomato___healthy": {
        "summary": (
            "The leaf looks healthy according to the trained checkpoint."
        ),
        "recommendation": (
            "Continue regular monitoring and keep leaf surfaces dry and well ventilated to reduce disease pressure."
        ),
    },
}


def _format_class_name(class_name: str) -> str:
    label = class_name.replace("Tomato___", "").replace("_", " ")
    return " ".join(label.split())


def _build_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@lru_cache(maxsize=1)
def get_predictor() -> tuple[LiteAttnRAINet, list[str]]:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    classes = checkpoint["classes"]
    model = LiteAttnRAINet(
        num_classes=len(classes),
        backbone_weights=None,
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes


def get_available_classes() -> list[dict[str, str]]:
    _, classes = get_predictor()
    return [
        {
            "raw_name": class_name,
            "display_name": _format_class_name(class_name),
        }
        for class_name in classes
    ]


def predict_image_bytes(image_bytes: bytes, top_k: int = 3) -> dict[str, Any]:
    if not image_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("Please upload a valid image file.") from exc

    model, classes = get_predictor()
    transform = _build_transform()
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    limit = min(top_k, len(classes))
    values, indices = torch.topk(probabilities, k=limit)

    top_predictions = []
    for value, index in zip(values.tolist(), indices.tolist()):
        class_name = classes[index]
        top_predictions.append({
            "raw_name": class_name,
            "display_name": _format_class_name(class_name),
            "confidence": round(value, 6),
            "confidence_percent": round(value * 100, 2),
        })

    predicted_class = top_predictions[0]
    details = CLASS_DETAILS[predicted_class["raw_name"]]
    is_healthy = predicted_class["raw_name"].endswith("healthy")

    return {
        "predicted_class": predicted_class["raw_name"],
        "display_name": predicted_class["display_name"],
        "confidence": predicted_class["confidence"],
        "confidence_percent": predicted_class["confidence_percent"],
        "status": "healthy" if is_healthy else "disease",
        "summary": details["summary"],
        "recommendation": details["recommendation"],
        "top_predictions": top_predictions,
        "device": str(DEVICE),
    }
