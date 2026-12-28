"""Train a small CNN from scratch on two nested subsets of the same dataset."""

import csv
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms

from compute_device import DEVICE, device_summary

SEED = 42
IMAGE_SIZE = 96
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 0.001
TRAIN_SIZES = (200, 600)
CLASS_NAMES = ("cat", "dog")
LABEL_INDEX = {label: index for index, label in enumerate(CLASS_NAMES)}
IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
    ]
)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, len(CLASS_NAMES))

    def forward(self, images):
        features = self.features(images)
        pooled_features = self.pool(features).flatten(start_dim=1)
        return self.classifier(pooled_features)


def split_rows(manifest, split, count_per_class):
    rows = [row for row in manifest if row["split"] == split]
    counts = Counter(row["label"] for row in rows)
    expected = {label: count_per_class for label in CLASS_NAMES}
    if counts != expected:
        raise ValueError(f"{split} 的样本数量应为 {expected}，实际是 {dict(counts)}")
    return rows


def load_images(root, rows):
    # 先把图片预处理一次，训练的每轮就能直接读取张量。
    images = torch.empty((len(rows), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
    labels = torch.empty(len(rows), dtype=torch.long)
    for index, row in enumerate(rows):
        path = root / row["path"]
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            images[index] = IMAGE_TRANSFORM(rgb)
        labels[index] = LABEL_INDEX[row["label"]]
    return TensorDataset(images, labels)


def train_one_epoch(model, batches, optimizer, loss_function):
    model.train()
    device = next(model.parameters()).device
    total_loss = torch.zeros((), device=device)
    total_count = 0
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(labels)
        total_count += len(labels)
    return total_loss.item() / total_count


def predict_probabilities(model, batches):
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        # 只把每张图的两个分数取回 CPU，便于和标签、CSV 记录核对。
        return torch.cat([model(images.to(device)).softmax(dim=1).cpu() for images, _ in batches])


def snapshot_weights(model):
    """在 CPU 上独立保存当前权重，后续优化步骤不能修改已选中的参数。"""
    return {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()}


def train_model(train_data, validation_data, train_indices, train_per_class):
    # 两次训练从相同的初始化出发，各自使用固定的打乱顺序。
    torch.manual_seed(SEED)
    model = SmallCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    train_batches = DataLoader(
        Subset(train_data, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    validation_batches = DataLoader(validation_data, batch_size=BATCH_SIZE)
    validation_labels = validation_data.tensors[1]

    run = f"cnn_{train_per_class}"
    best_accuracy = -1.0
    best_epoch = 0
    best_weights = None
    history = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_batches, optimizer, loss_function)
        probabilities = predict_probabilities(model, validation_batches)
        correct = (probabilities.argmax(dim=1) == validation_labels).sum().item()
        accuracy = correct / len(validation_labels)
        # 只在分数提高时替换，验证成绩相同会保留较早的一轮。
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_weights = snapshot_weights(model)
        history.append(
            {
                "run": run,
                "train_per_class": train_per_class,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_accuracy": accuracy,
                "selected": 0,
            }
        )
        print(f"{run} 第 {epoch}/{EPOCHS} 轮 | 损失 {train_loss:.4f} | 验证准确率 {accuracy:.1%}", flush=True)

    history[best_epoch - 1]["selected"] = 1
    return best_weights, best_epoch, history


def test_model(model, test_rows, test_data, run):
    batches = DataLoader(test_data, batch_size=BATCH_SIZE)
    probabilities = predict_probabilities(model, batches)
    confidence, predicted = probabilities.max(dim=1)
    predictions = []
    for row, label_index, score in zip(test_rows, predicted.tolist(), confidence.tolist(), strict=True):
        prediction = CLASS_NAMES[label_index]
        predictions.append(
            {
                "run": run,
                "image_id": row["image_id"],
                "label": row["label"],
                "prediction": prediction,
                "confidence": score,
                "correct": int(prediction == row["label"]),
            }
        )
    return predictions


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from pet_data import ROOT, load_manifest

    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(device_summary(), flush=True)
    manifest = load_manifest()
    train_rows = split_rows(manifest, "train", max(TRAIN_SIZES))
    validation_rows = split_rows(manifest, "validation", 60)
    test_rows = split_rows(manifest, "test", 100)
    all_ids = [row["image_id"] for row in train_rows + validation_rows + test_rows]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("训练、验证和测试集的原图 ID 有重复")

    print("正在准备 CNN 的训练图片和验证图片…", flush=True)
    train_data = load_images(ROOT, train_rows)
    validation_data = load_images(ROOT, validation_rows)
    indices_by_class = {label: [] for label in CLASS_NAMES}
    for index, row in enumerate(train_rows):
        indices_by_class[row["label"]].append(index)

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    selected_models = []
    history = []
    for train_per_class in TRAIN_SIZES:
        train_indices = [index for group in indices_by_class.values() for index in group[:train_per_class]]
        best_weights, best_epoch, run_history = train_model(
            train_data, validation_data, train_indices, train_per_class
        )
        history.extend(run_history)
        selected_models.append((train_per_class, best_weights, best_epoch))

    # 两组都根据验证集选好轮次后，再读取测试图片。
    test_data = load_images(ROOT, test_rows)
    metrics = []
    all_predictions = []
    for train_per_class, best_weights, best_epoch in selected_models:
        run = f"cnn_{train_per_class}"
        best_model = SmallCNN().to(DEVICE)
        best_model.load_state_dict(best_weights)
        predictions = test_model(best_model, test_rows, test_data, run)
        all_predictions.extend(predictions)
        correct = sum(row["correct"] for row in predictions)
        accuracy = correct / len(predictions)
        checkpoint = results / f"cnn_{train_per_class}_per_class.pt"
        torch.save(
            {
                "model_state_dict": best_weights,
                "class_names": CLASS_NAMES,
                "image_size": IMAGE_SIZE,
                "train_per_class": train_per_class,
                "selected_epoch": best_epoch,
                "seed": SEED,
            },
            checkpoint,
        )
        metrics.append(
            {
                "run": run,
                "train_per_class": train_per_class,
                "train_count": train_per_class * len(CLASS_NAMES),
                "validation_count": len(validation_rows),
                "selected_epoch": best_epoch,
                "test_count": len(predictions),
                "test_correct": correct,
                "test_accuracy": accuracy,
                "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            }
        )
        print(f"{run} 最佳验证轮次 {best_epoch} | 测试正确 {correct}/{len(predictions)} ({accuracy:.1%})", flush=True)

    write_csv(results / "training_history.csv", history)
    write_csv(results / "cnn_test_metrics.csv", metrics)
    write_csv(results / "cnn_test_predictions.csv", all_predictions)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"CNN 训练失败：{error}") from error
