import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

BASE = Path(__file__).resolve().parent
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


class PlantDiseaseModel(nn.Module):
    def __init__(self, num_classes, num_crops, pretrained=True, embedding_dim=32):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.crop_embedding = nn.Embedding(num_crops, embedding_dim)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features + embedding_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, images, crop_indices):
        image_features = self.backbone(images)
        crop_features = self.crop_embedding(crop_indices)
        combined = torch.cat((image_features, crop_features), dim=1)
        return self.head(combined)


class PlantDiseaseDataset(Dataset):
    def __init__(
        self,
        records,
        class_to_idx,
        crop_to_idx,
        transform,
        metadata_dropout=0.0,
        force_unknown=False,
    ):
        self.records = records
        self.class_to_idx = class_to_idx
        self.crop_to_idx = crop_to_idx
        self.transform = transform
        self.metadata_dropout = metadata_dropout
        self.force_unknown = force_unknown

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(BASE / record["path"]) as source:
            image = source.convert("RGB")
        image = self.transform(image)
        crop_index = self.crop_to_idx.get(record["crop"], self.crop_to_idx["unknown"])
        if self.force_unknown or (self.metadata_dropout > 0 and random.random() < self.metadata_dropout):
            crop_index = self.crop_to_idx["unknown"]
        label = self.class_to_idx[record["label"]]
        return image, crop_index, label


def build_transforms(train=False):
    interpolation = transforms.InterpolationMode.BICUBIC
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    IMAGE_SIZE,
                    scale=(0.72, 1.0),
                    ratio=(0.9, 1.1),
                    interpolation=interpolation,
                    antialias=True,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=interpolation, antialias=True),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
