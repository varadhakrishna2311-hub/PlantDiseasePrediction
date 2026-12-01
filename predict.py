import argparse
import json
import os
from pathlib import Path

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import torch
from PIL import Image

from model import BASE, PlantDiseaseModel, build_transforms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--crop", default="unknown")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--checkpoint", default=str(BASE / "model" / "plant_disease_model.pt"))
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]
    crop_names = checkpoint["crop_names"]
    crop_to_idx = checkpoint["crop_to_idx"]
    config = checkpoint.get("config", {})

    crop = args.crop
    crop_recognized = crop in crop_to_idx
    if not crop_recognized:
        crop_lookup = {name.lower(): name for name in crop_names}
        crop = crop_lookup.get(crop.lower(), "unknown")
        crop_recognized = crop != "unknown"

    model = PlantDiseaseModel(
        num_classes=len(class_names),
        num_crops=len(crop_names),
        pretrained=False,
        embedding_dim=config.get("embedding_dim", 32),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with Image.open(Path(args.image).expanduser()) as source:
        image = source.convert("RGB")
    tensor = build_transforms(train=False)(image).unsqueeze(0)
    crop_tensor = torch.tensor([crop_to_idx[crop]], dtype=torch.long)

    with torch.no_grad():
        logits = model(tensor, crop_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    top_k = min(args.top_k, len(class_names))
    top_probs, top_indices = torch.topk(probabilities, k=top_k)
    predictions = []
    for probability, index in zip(top_probs.tolist(), top_indices.tolist()):
        label = class_names[index]
        crop_part, condition = label.split("___", 1)
        predictions.append(
            {
                "class": label,
                "predicted_crop": crop_part,
                "condition": "healthy" if condition.lower() == "healthy" else condition,
                "confidence": round(probability, 6),
            }
        )

    print(
        json.dumps(
            {
                "supplied_crop": args.crop,
                "crop_recognized": crop_recognized,
                "predictions": predictions,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
