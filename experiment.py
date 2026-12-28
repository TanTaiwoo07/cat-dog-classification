"""Evaluate ResNet18 on paired image changes and select an acceptance threshold."""

from __future__ import annotations

import csv
import hashlib
import math
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from compute_device import device_summary
from pet_data import ROOT, load_manifest
from predict import ResNet18Classifier, prepare_canvas, prepare_mask


OCCLUSION_FRACTIONS = (0.10, 0.25, 0.40)
BLUR_RADII = (2, 4, 8)
NOISE_SIGMAS = (10, 20, 40)
BACKGROUND_FRACTIONS = (1 / 3, 2 / 3, 1)
GRAY = 128
BATCH_SIZE = 16
THRESHOLDS = tuple(step / 20 for step in range(21))
COVERAGE_TARGET = 0.80
EVALUATION_SPLITS = ("validation", "test", "side", "cartoon")

ManifestRow = dict[str, str]
ResultRow = dict[str, str | int | float | None]


class PredictionRow(TypedDict):
    split: str
    image_id: str
    label: str
    condition: str
    level: int
    prediction: str
    confidence: float
    imagenet_label: str
    imagenet_confidence: float
    cat_score: float
    dog_score: float
    other_score: float
    correct: int


class ThresholdStats(TypedDict):
    threshold: float
    total: int
    accepted: int
    errors: int
    coverage: float
    selective_risk: float | None


@dataclass(frozen=True)
class Variant:
    condition: str
    level: int
    canvas: Image.Image


def centered_occlusion(canvas: Image.Image, fraction: float) -> Image.Image:
    """Cover a centered rectangle whose area is about fraction of the canvas."""
    width, height = canvas.size
    cover_width = round(width * math.sqrt(fraction))
    cover_height = round(height * math.sqrt(fraction))
    left = (width - cover_width) // 2
    top = (height - cover_height) // 2
    covered = canvas.copy()
    covered.paste((GRAY, GRAY, GRAY), (left, top, left + cover_width, top + cover_height))
    return covered


def sample_variants(sample: ManifestRow) -> Iterator[Variant]:
    with Image.open(ROOT / sample["path"]) as image:
        canvas = prepare_canvas(image)

    split = sample["split"]
    if split in ("side", "cartoon"):
        yield Variant(split, 0, canvas)
        return

    yield Variant("clean", 0, canvas)
    for level, fraction in enumerate(OCCLUSION_FRACTIONS, 1):
        yield Variant("occlusion", level, centered_occlusion(canvas, fraction))
    for level, radius in enumerate(BLUR_RADII, 1):
        yield Variant("blur", level, canvas.filter(ImageFilter.GaussianBlur(radius)))

    pixels = np.asarray(canvas, dtype=np.float32)
    # Reuse the same random noise pattern for every strength of this photo.
    seed = int.from_bytes(hashlib.sha256(sample["image_id"].encode()).digest()[:8], "big")
    noise = np.random.default_rng(seed).standard_normal(pixels.shape, dtype=np.float32)
    for level, sigma in enumerate(NOISE_SIGMAS, 1):
        noisy_pixels = np.clip(np.rint(pixels + sigma * noise), 0, 255).astype(np.uint8)
        yield Variant("noise", level, Image.fromarray(noisy_pixels))

    with Image.open(ROOT / sample["mask_path"]) as mask:
        background = np.asarray(prepare_mask(mask)) == 2

    for level, fraction in enumerate(BACKGROUND_FRACTIONS, 1):
        recolored = pixels.copy()
        recolored[background] = (1 - fraction) * pixels[background] + fraction * GRAY
        blended = Image.fromarray(np.rint(recolored).astype(np.uint8))
        yield Variant("background", level, blended)

    yield Variant("grayscale", 1, ImageOps.grayscale(canvas).convert("RGB"))


def predict_batch(
    classifier: ResNet18Classifier, batch: list[tuple[ManifestRow, Variant]]
) -> Iterator[PredictionRow]:
    answers = classifier.predict_canvases([variant.canvas for _, variant in batch])
    for (sample, variant), answer in zip(batch, answers, strict=True):
        yield {
            "split": sample["split"],
            "image_id": sample["image_id"],
            "label": sample["label"],
            "condition": variant.condition,
            "level": variant.level,
            "prediction": answer.label,
            "confidence": answer.confidence,
            "imagenet_label": answer.imagenet_label,
            "imagenet_confidence": answer.imagenet_confidence,
            "cat_score": answer.scores["cat"],
            "dog_score": answer.scores["dog"],
            "other_score": answer.scores["other"],
            "correct": int(sample["label"] == answer.label),
        }


def evaluate(samples: list[ManifestRow]) -> list[PredictionRow]:
    classifier = ResNet18Classifier()
    batch: list[tuple[ManifestRow, Variant]] = []
    results: list[PredictionRow] = []
    for number, sample in enumerate(samples, 1):
        for variant in sample_variants(sample):
            batch.append((sample, variant))
            if len(batch) == BATCH_SIZE:
                results.extend(predict_batch(classifier, batch))
                batch.clear()
        if number % 40 == 0 and number < len(samples):
            print(f"已生成 {number}/{len(samples)} 张源图的测试版本", flush=True)

    if batch:
        results.extend(predict_batch(classifier, batch))
    print(f"完成 {len(samples)} 张源图的评估", flush=True)
    return results


def summarize(predictions: list[PredictionRow]) -> list[ResultRow]:
    groups: dict[tuple[str, str, int], list[PredictionRow]] = defaultdict(list)
    originals = {
        (row["split"], row["image_id"]): row["confidence"]
        for row in predictions
        if row["condition"] == "clean"
    }
    for row in predictions:
        groups[row["split"], row["condition"], row["level"]].append(row)

    summaries: list[ResultRow] = []
    for (split, condition, level), rows in groups.items():
        count = len(rows)
        correct = sum(row["correct"] for row in rows)
        deltas = [
            row["confidence"] - originals[split, row["image_id"]]
            for row in rows
            if (split, row["image_id"]) in originals
        ]
        summaries.append({
            "split": split,
            "condition": condition,
            "level": level,
            "count": count,
            "correct": correct,
            "accuracy": correct / count,
            "mean_confidence": sum(row["confidence"] for row in rows) / count,
            "mean_confidence_delta": sum(deltas) / len(deltas) if deltas else None,
        })
    return summaries


def threshold_stats(rows: list[PredictionRow], threshold: float) -> ThresholdStats:
    accepted = [
        row for row in rows
        if row["prediction"] in ("cat", "dog") and row["confidence"] >= threshold
    ]
    errors = sum(1 - row["correct"] for row in accepted)
    return {
        "threshold": threshold,
        "total": len(rows),
        "accepted": len(accepted),
        "errors": errors,
        "coverage": len(accepted) / len(rows),
        "selective_risk": errors / len(accepted) if accepted else None,
    }


def risk_coverage(predictions: list[PredictionRow]) -> tuple[float, bool, list[ResultRow]]:
    validation = [row for row in predictions if row["split"] == "validation"]
    test = [row for row in predictions if row["split"] == "test"]
    validation_stats = [threshold_stats(validation, threshold) for threshold in THRESHOLDS]
    eligible = [stats["threshold"] for stats in validation_stats if stats["coverage"] >= COVERAGE_TARGET]
    chosen = max(eligible, default=0.0)
    test_stats = [threshold_stats(test, threshold) for threshold in THRESHOLDS]

    # Both tables mark the same threshold, selected entirely from validation data.
    rows: list[ResultRow] = []
    for split, stats in (("validation", validation_stats), ("test", test_stats)):
        rows.extend(
            {"split": split, **entry, "selected": int(entry["threshold"] == chosen)}
            for entry in stats
        )
    return chosen, bool(eligible), rows


def demo_rank(rows: list[PredictionRow]) -> tuple[bool, bool, float, float]:
    clean = next(row for row in rows if row["condition"] == "clean")
    failures = [row for row in rows if row["condition"] != "clean" and not row["correct"]]
    occlusion_failure = any(row["condition"] == "occlusion" for row in failures)
    peak_wrong_confidence = max((row["confidence"] for row in failures), default=0.0)
    drop = clean["confidence"] - min(row["confidence"] for row in rows)
    return bool(clean["correct"]), occlusion_failure, peak_wrong_confidence, drop


def save_demo_samples(
    samples: list[ManifestRow], predictions: list[PredictionRow], output: Path
) -> list[ResultRow]:
    by_label: dict[str, dict[str, list[PredictionRow]]] = defaultdict(lambda: defaultdict(list))
    for row in predictions:
        if row["split"] == "test":
            by_label[row["label"]][row["image_id"]].append(row)
    chosen_ids = {
        max(group, key=lambda image_id: demo_rank(group[image_id]))
        for group in by_label.values()
    }

    rows: list[ResultRow] = []
    (output / "previews").mkdir()
    for sample in samples:
        split = sample["split"]
        image_id = sample["image_id"]
        if split not in ("side", "cartoon") and (split != "test" or image_id not in chosen_ids):
            continue

        for variant in sample_variants(sample):
            path = f"previews/{split}-{image_id}-{variant.condition}-{variant.level}.png"
            variant.canvas.save(output / path)
            rows.append({
                "split": split,
                "image_id": image_id,
                "condition": variant.condition,
                "level": variant.level,
                "path": path,
            })
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(device_summary(), flush=True)
    try:
        samples = [sample for sample in load_manifest() if sample["split"] in EVALUATION_SPLITS]
    except FileNotFoundError as error:
        raise SystemExit("找不到数据清单。请先运行 ./.venv/bin/python pet_data.py。") from error

    available_splits = {sample["split"] for sample in samples}
    missing_splits = set(EVALUATION_SPLITS) - available_splits
    if missing_splits:
        raise SystemExit(f"数据清单缺少这些划分：{', '.join(sorted(missing_splits))}")

    predictions = evaluate(samples)
    summaries = summarize(predictions)
    chosen, target_reached, risk_rows = risk_coverage(predictions)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "previews").mkdir(exist_ok=True)

    with TemporaryDirectory(prefix=".evaluation-", dir=results) as stage:
        staging = Path(stage)
        demo_rows = save_demo_samples(samples, predictions, staging)
        write_csv(staging / "predictions.csv", predictions)
        write_csv(staging / "metrics.csv", summaries)
        write_csv(staging / "risk_coverage.csv", risk_rows)
        write_csv(staging / "demo_samples.csv", demo_rows)
        for preview in (staging / "previews").iterdir():
            preview.replace(results / "previews" / preview.name)
        for name in ("predictions.csv", "metrics.csv", "risk_coverage.csv", "demo_samples.csv"):
            (staging / name).replace(results / name)

    selected_test = next(row for row in risk_rows if row["split"] == "test" and row["selected"])
    print(f"验证集选出的阈值为 {chosen:.2f}，覆盖率目标{'已达到' if target_reached else '未达到'}。")
    print(f"测试集接受 {selected_test['accepted']}/{selected_test['total']} 条结果，"
          f"接受的结果中有 {selected_test['errors']} 条错判。")
    print(f"已将 {len(predictions)} 条预测写入 {results / 'predictions.csv'}。")


if __name__ == "__main__":
    main()
