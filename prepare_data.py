import csv
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
ZIP_PATH = DATA / "raw" / "data.zip"
TRAIN_SPLIT = DATA / "splits" / "color_train.txt"
TEST_SPLIT = DATA / "splits" / "color_test.txt"
LEAF_MAP = DATA / "leaf_grouping" / "leaf-map.json"
IMAGE_ROOT = DATA / "images"
MANIFEST_DIR = DATA / "manifests"
SEED = 42
VAL_FRACTION = 0.15

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

FIELDS = ["path", "label", "crop", "leaf_id", "split"]


def read_split(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def class_from_path(rel_path):
    return rel_path.split("/")[2]


def crop_from_class(class_name):
    return class_name.split("___")[0]


def leaf_id_from_path(rel_path, leaf_map):
    class_name = class_from_path(rel_path)
    file_name = rel_path.split("/")[-1]
    identifier = file_name.replace("_final_masked", "")
    if "___" in identifier:
        identifier = identifier.split("___")[-1]
    identifier = identifier.split("copy")[0]
    identifier = re.sub(r"\.(jpg|JPG|png|PNG)$", "", identifier).strip()
    key = identifier.lower().strip()
    suggestions = leaf_map.get(key, [])
    if len(suggestions) == 1:
        return suggestions[0]
    if suggestions:
        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion
        return f"fallback_{class_name}_{identifier}"
    return f"fallback_{class_name}_{identifier}"


def output_path_for(rel_path):
    parts = Path(rel_path).parts
    return IMAGE_ROOT / parts[-2] / parts[-1]


def extract_images(rel_paths):
    IMAGE_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive_names = set(archive.namelist())
        present = [path for path in rel_paths if path in archive_names]
        missing = sorted(set(rel_paths) - archive_names)
        for index, rel_path in enumerate(present, start=1):
            out_path = output_path_for(rel_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            expected_size = archive.getinfo(rel_path).file_size
            if out_path.exists() and out_path.stat().st_size == expected_size:
                continue
            with archive.open(rel_path) as source, out_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            if index % 5000 == 0:
                print(f"extracted/verified {index}/{len(present)} images", flush=True)
    return present, missing


def make_records(rel_paths, split, leaf_map):
    records = []
    for rel_path in rel_paths:
        class_name = class_from_path(rel_path)
        out_path = output_path_for(rel_path)
        records.append(
            {
                "path": str(out_path.relative_to(BASE)),
                "label": class_name,
                "crop": crop_from_class(class_name),
                "leaf_id": leaf_id_from_path(rel_path, leaf_map),
                "split": split,
            }
        )
    return records


def split_train_records(records):
    rng = random.Random(SEED)
    by_class = defaultdict(list)
    for record in records:
        by_class[record["label"]].append(record)
    train_records = []
    val_records = []
    for class_name in sorted(by_class):
        class_records = by_class[class_name]
        leaves = sorted({record["leaf_id"] for record in class_records})
        rng.shuffle(leaves)
        val_count = 0
        if len(leaves) > 1:
            val_count = min(len(leaves) - 1, max(1, round(len(leaves) * VAL_FRACTION)))
        val_leaves = set(leaves[:val_count])
        for record in class_records:
            if record["leaf_id"] in val_leaves:
                val_record = dict(record)
                val_record["split"] = "val"
                val_records.append(val_record)
            else:
                train_records.append(record)
    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


def write_manifest(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


def main():
    leaf_map = json.loads(LEAF_MAP.read_text(encoding="utf-8"))
    train_lines = read_split(TRAIN_SPLIT)
    test_lines = read_split(TEST_SPLIT)
    wanted = list(dict.fromkeys(train_lines + test_lines))
    present, missing = extract_images(wanted)
    present_set = set(present)
    train_lines = [line for line in train_lines if line in present_set]
    test_lines = [line for line in test_lines if line in present_set]
    train_records = make_records(train_lines, "train", leaf_map)
    test_records = make_records(test_lines, "test", leaf_map)
    train_records, val_records = split_train_records(train_records)
    train_val_leaves = {record["leaf_id"] for record in train_records + val_records}
    test_records_before_filter = len(test_records)
    test_records = [record for record in test_records if record["leaf_id"] not in train_val_leaves]
    leakage_filtered_test = test_records_before_filter - len(test_records)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    write_manifest(MANIFEST_DIR / "train.csv", train_records)
    write_manifest(MANIFEST_DIR / "val.csv", val_records)
    write_manifest(MANIFEST_DIR / "test.csv", test_records)

    crop_names = sorted({crop_from_class(name) for name in CLASS_NAMES})
    crop_names.append("unknown")
    label_maps = {
        "class_names": CLASS_NAMES,
        "class_to_idx": {name: index for index, name in enumerate(CLASS_NAMES)},
        "crop_names": crop_names,
        "crop_to_idx": {name: index for index, name in enumerate(crop_names)},
    }
    (DATA / "label_maps.json").write_text(json.dumps(label_maps, indent=2), encoding="utf-8")

    train_leaves = {record["leaf_id"] for record in train_records}
    val_leaves = {record["leaf_id"] for record in val_records}
    test_leaves = {record["leaf_id"] for record in test_records}
    overlaps = {
        "train_val": len(train_leaves & val_leaves),
        "train_test": len(train_leaves & test_leaves),
        "val_test": len(val_leaves & test_leaves),
    }
    summary = {
        "source": {
            "dataset": "mohanty/PlantVillage color configuration",
            "url": "https://huggingface.co/datasets/mohanty/PlantVillage",
            "paper_doi": "10.3389/fpls.2016.01419",
            "license": "CC BY-SA 3.0",
        },
        "seed": SEED,
        "val_fraction_of_train": VAL_FRACTION,
        "counts": {
            "archive_images_color": sum(
                1
                for name in zipfile.ZipFile(ZIP_PATH).namelist()
                if name.startswith("raw/color/") and name.lower().endswith((".jpg", ".png"))
            ),
            "split_lines": {"train": len(train_lines) + len(missing), "test": len(test_lines)},
            "missing_from_archive": len(missing),
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
            "leakage_filtered_test": leakage_filtered_test,
        },
        "per_class": {
            split: dict(sorted(Counter(record["label"] for record in records).items()))
            for split, records in {
                "train": train_records,
                "val": val_records,
                "test": test_records,
            }.items()
        },
        "leaf_overlap_counts": overlaps,
        "missing_paths": missing[:20],
    }
    (DATA / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"counts": summary["counts"], "leaf_overlap_counts": overlaps}, indent=2), flush=True)


if __name__ == "__main__":
    main()
