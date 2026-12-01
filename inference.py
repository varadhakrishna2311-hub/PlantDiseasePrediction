import io
import threading
from pathlib import Path

import torch
from PIL import Image

from model import BASE, PlantDiseaseModel, build_transforms

CHECKPOINT_PATH = BASE / "model" / "plant_disease_model.pt"
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def select_device(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ModelRuntime:
    def __init__(self, checkpoint_path=CHECKPOINT_PATH, device_name="auto", top_k=3):
        self.device = select_device(device_name)
        self.top_k = top_k
        self.lock = threading.Lock()
        checkpoint = torch.load(Path(checkpoint_path), map_location=self.device, weights_only=False)
        self.class_names = checkpoint["class_names"]
        self.crop_names = checkpoint["crop_names"]
        self.crop_to_idx = checkpoint["crop_to_idx"]
        self.class_crops = [name.split("___", 1)[0] for name in self.class_names]
        self.crop_allowed_indices = {
            crop: [index for index, class_crop in enumerate(self.class_crops) if class_crop == crop]
            for crop in self.crop_names
            if crop != "unknown"
        }
        config = checkpoint.get("config", {})
        self.model = PlantDiseaseModel(
            num_classes=len(self.class_names),
            num_crops=len(self.crop_names),
            pretrained=False,
            embedding_dim=config.get("embedding_dim", 32),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.transform = build_transforms(train=False)
        torch.set_num_threads(8)

    def resolve_crop(self, crop_value):
        supplied = str(crop_value or "unknown").strip()
        if supplied in self.crop_to_idx:
            return supplied, supplied, True
        lowered = {name.lower(): name for name in self.crop_names}
        resolved = lowered.get(supplied.lower(), "unknown")
        return supplied, resolved, resolved != "unknown"

    def predict(self, image_bytes, crop_value="unknown"):
        with Image.open(io.BytesIO(image_bytes)) as source:
            source_format = source.format
            if source_format not in ALLOWED_FORMATS:
                raise ValueError(f"Unsupported image format: {source_format}")
            width, height = source.size
            image = source.convert("RGB")

        supplied, used_crop, crop_recognized = self.resolve_crop(crop_value)
        allowed_indices = self.crop_allowed_indices.get(used_crop)
        constraint_applied = crop_recognized and bool(allowed_indices)
        tensor = self.transform(image).unsqueeze(0).to(self.device, non_blocking=True)
        crop_tensor = torch.tensor([self.crop_to_idx[used_crop]], dtype=torch.long, device=self.device)

        with self.lock, torch.no_grad():
            logits = self.model(tensor, crop_tensor)[0]
            probabilities = torch.softmax(logits, dim=0)
            unconstrained_index = int(torch.argmax(probabilities).item())

            if constraint_applied:
                allowed_tensor = torch.tensor(allowed_indices, dtype=torch.long, device=self.device)
                allowed_probabilities = probabilities.index_select(0, allowed_tensor)
                within_crop_probabilities = allowed_probabilities / allowed_probabilities.sum().clamp_min(1e-12)
                k = min(self.top_k, len(allowed_indices))
                local_probs, local_indices = torch.topk(allowed_probabilities, k=k)
                selected_probs = local_probs
                selected_within_probs = within_crop_probabilities.index_select(0, local_indices)
                selected_indices = allowed_tensor.index_select(0, local_indices)
            else:
                k = min(self.top_k, len(self.class_names))
                selected_probs, selected_indices = torch.topk(probabilities, k=k)
                selected_within_probs = selected_probs

        predictions = []
        for rank, (probability, within_probability, index_tensor) in enumerate(
            zip(selected_probs.tolist(), selected_within_probs.tolist(), selected_indices.tolist()), start=1
        ):
            index = int(index_tensor)
            label = self.class_names[index]
            crop_part, condition = label.split("___", 1)
            predictions.append(
                {
                    "rank": rank,
                    "class": label,
                    "predicted_crop": crop_part,
                    "condition": "healthy" if condition.lower() == "healthy" else condition,
                    "confidence": round(float(probability), 6),
                    "within_crop_confidence": round(float(within_probability), 6),
                }
            )

        unconstrained_label = self.class_names[unconstrained_index]
        return {
            "status": "ok",
            "supplied_crop": supplied,
            "used_crop": used_crop,
            "crop_recognized": crop_recognized,
            "crop_constraint": {
                "applied": constraint_applied,
                "crop": used_crop if constraint_applied else None,
                "allowed_class_count": len(allowed_indices) if constraint_applied else len(self.class_names),
            },
            "unconstrained_top_class": unconstrained_label,
            "unconstrained_top_crop": unconstrained_label.split("___", 1)[0],
            "unconstrained_top_confidence": round(float(probabilities[unconstrained_index].item()), 6),
            "image_size": {"width": width, "height": height},
            "predictions": predictions,
        }
