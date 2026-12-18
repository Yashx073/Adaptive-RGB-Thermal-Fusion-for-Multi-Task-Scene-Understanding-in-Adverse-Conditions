import csv
import json
from pathlib import Path

import pytest
import yaml

from src.data.class_mapping import canonical_classes, dataset_mapping, source_classes, taxonomy_version
from src.data.flir_dataset import FLIRDataset
from src.data.kaist_dataset import KAISTDataset
from src.data.m3fd_dataset import M3FDDataset
from src.data.mixed_dataset import MixedPairs


EXPECTED_CLASSES = {
    0: "person", 1: "bike", 2: "car", 3: "motor", 4: "bus",
    5: "train", 6: "truck", 7: "light", 8: "hydrant", 9: "sign",
    10: "dog", 11: "skateboard", 12: "stroller", 13: "scooter",
    14: "other_vehicle",
}
EXPECTED_FLIR = {
    1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 8: 6, 10: 7,
    11: 8, 12: 9, 17: 10, 37: 11, 73: 12, 75: 13, 79: 14,
}


def test_canonical_taxonomy_and_source_mappings_are_stable():
    assert taxonomy_version() == "flir-active-15-v1"
    assert canonical_classes() == EXPECTED_CLASSES
    assert {int(k): int(v) for k, v in dataset_mapping("flir").items()} == EXPECTED_FLIR
    assert dataset_mapping("m3fd") == {
        "People": 0, "Car": 2, "Bus": 4, "Motorcycle": 3, "Truck": 6,
    }
    assert source_classes(dataset_mapping("m3fd")) == [0, 2, 3, 4, 6]
    assert source_classes(dataset_mapping("kaist")) == [0]


def test_every_local_flir_category_is_mapped_or_explicitly_excluded():
    config = yaml.safe_load(Path("configs/class_mappings.yaml").read_text())
    mapping = {int(k): int(v) for k, v in config["flir"]["coco_to_project"].items()}
    observed = set()
    for path in Path("Teledyne FLIR ADAS Dataset").glob("**/coco.json"):
        payload = json.loads(path.read_text())
        observed.update(int(a["category_id"]) for a in payload.get("annotations", []))
    assert observed & set(mapping) == set(mapping)
    assert observed - set(mapping) == {18}
    assert all(0 <= project_id < 15 for project_id in mapping.values())


@pytest.mark.parametrize("dataset, expected", [
    ("flir", list(range(15))),
    ("m3fd", [0, 2, 3, 4, 6]),
    ("kaist", [0]),
])
def test_direct_adapters_publish_source_class_masks(dataset, expected, tmp_path):
    if dataset == "flir":
        adapter = FLIRDataset("Teledyne FLIR ADAS Dataset", mode="paired", split="train",
                              paired_splits_csv=str(tmp_path / "flir.csv"))
    elif dataset == "m3fd":
        adapter = M3FDDataset(split="train", build_manifest=False)
    else:
        adapter = KAISTDataset(split="train", build_manifest=False, partition_train=True)
    assert adapter.annotated_classes == expected
    assert adapter[0]["annotated_classes"] == expected


def test_mixed_adapter_publishes_source_class_masks():
    roots = {
        "flir": "Teledyne FLIR ADAS Dataset",
        "m3fd": "datasets/M3FD_Detection-001",
        "kaist": "datasets/kaist-cvpr15",
    }
    dataset = MixedPairs(roots, "val", 128)
    assert dataset.annotated_classes == {
        "flir": list(range(15)), "m3fd": [0, 2, 3, 4, 6], "kaist": [0],
    }
    assert dataset[0]["annotated_classes"] == dataset.annotated_classes[dataset[0]["dataset"]]


def test_generated_label_sheets_have_complete_split_counts():
    expected = {"flir": 3749, "m3fd": 4200, "kaist": 4752, "llvip": 3463}
    allowed = {
        "flir": set(range(15)), "m3fd": {0, 2, 3, 4, 6},
        "kaist": {0}, "llvip": {0},
    }
    for name, count in expected.items():
        rows = list(csv.DictReader(Path(f"data/labels/{name}.csv").open(newline="")))
        assert len(rows) == count, name
        for row in rows:
            labels = json.loads(row["class_ids"]) if row["class_ids"] else []
            assert set(map(int, labels)) <= allowed[name]


def test_generated_external_manifests_are_not_truncated():
    expected = {
        "data/m3fd_manifest.csv": 630,
        "data/llvip_manifest.csv": 3463,
        "data/kaist_manifest.csv": 2252,
    }
    for filename, count in expected.items():
        path = Path(filename)
        if path.exists():
            assert sum(1 for _ in path.open()) - 1 == count, filename
