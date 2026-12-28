"""从零训练改进版 CNN，复用原实验的数据划分和评测方式。"""

import os
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from compute_device import DEVICE, device_summary
from pet_data import ROOT, load_manifest
from train_cnn import (
    BATCH_SIZE, CLASS_NAMES, IMAGE_SIZE, SEED, TRAIN_SIZES,
    load_images, snapshot_weights, split_rows, test_model, write_csv,
)

EPOCHS = 40
MAX_LR = 0.003
PADDING = 8


def conv_block(in_channels, out_channels):
    """每次缩小画面前，先做两次特征提取。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 192),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(192, len(CLASS_NAMES)),
        )

    def forward(self, images):
        # 原项目的 load_images 输出 [0, 1]。训练和推理都使用同一缩放。
        return self.classifier(self.features((images - 0.5) / 0.5))


def augment(images):
    """每张训练图独立随机翻转、平移，验证与测试时跳过。"""
    flip = torch.rand(len(images), 1, 1, 1) < 0.5
    images = torch.where(flip, images.flip(-1), images)
    padded = F.pad(images, (PADDING,) * 4, mode="reflect")
    offsets = torch.randint(0, 2 * PADDING + 1, (len(images), 2))
    return torch.stack([
        image[:, y:y + IMAGE_SIZE, x:x + IMAGE_SIZE]
        for image, (y, x) in zip(padded, offsets.tolist(), strict=True)
    ])


def train_one_epoch(model, batches, optimizer, scheduler):
    model.train()
    device = next(model.parameters()).device
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    for images, labels in batches:
        images = augment(images).to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_sum += loss.detach() * len(labels)
        correct += (logits.detach().argmax(1) == labels).sum()
    count = len(batches.dataset)
    return loss_sum.item() / count, correct.item() / count


@torch.inference_mode()
def validate(model, batches):
    model.eval()
    device = next(model.parameters()).device
    scores = torch.cat([model(images.to(device)).cpu() for images, _ in batches])
    labels = batches.dataset.tensors[1]
    correct = (scores.argmax(1) == labels).sum().item()
    return correct / len(labels), F.cross_entropy(scores, labels).item()


def train_model(train_data, validation_data, count):
    torch.manual_seed(SEED)
    model = ImprovedCNN().to(DEVICE)
    # 和原版选取同一批照片，400 张组是 1200 张组的子集。
    labels = train_data.tensors[1]
    indices = []
    for label in range(len(CLASS_NAMES)):
        indices.extend(torch.where(labels == label)[0][:count].tolist())
    batches = DataLoader(Subset(train_data, indices), batch_size=BATCH_SIZE,
                         shuffle=True, generator=torch.Generator().manual_seed(SEED))
    validation = DataLoader(validation_data, batch_size=BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=len(batches),
        pct_start=0.15, cycle_momentum=False,
    )
    history = []
    best_score = (-1, float("-inf"))
    for epoch in range(1, EPOCHS + 1):
        loss, accuracy = train_one_epoch(model, batches, optimizer, scheduler)
        val_accuracy, val_loss = validate(model, validation)
        # 先比较验证集答对数。同分时选验证损失更低的一轮。
        score = (val_accuracy, -val_loss)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = snapshot_weights(model)
        history.append(dict(run=f"improved_{count}", train_per_class=count,
                            epoch=epoch, train_loss=loss, train_accuracy=accuracy,
                            validation_loss=val_loss, validation_accuracy=val_accuracy,
                            selected=0))
        print(f"每类 {count} | 第 {epoch:2}/{EPOCHS} 轮 | 训练 {accuracy:.1%} "
              f"损失 {loss:.4f} | 验证 {val_accuracy:.1%} 损失 {val_loss:.4f}", flush=True)
    history[best_epoch - 1]["selected"] = 1
    return best_weights, best_epoch, history


def main():
    torch.set_num_threads(4)
    print(f"{device_summary()}，从零训练，每组 {EPOCHS} 轮", flush=True)
    manifest = load_manifest()
    train_rows = split_rows(manifest, "train", max(TRAIN_SIZES))
    val_rows = split_rows(manifest, "validation", 60)
    test_rows = split_rows(manifest, "test", 100)
    ids = [row["image_id"] for row in train_rows + val_rows + test_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("训练、验证和测试集的原图编号有重复")
    train = load_images(ROOT, train_rows)
    validation = load_images(ROOT, val_rows)
    selected = {}
    history = []
    for count in TRAIN_SIZES:
        weights, epoch, records = train_model(train, validation, count)
        selected[count] = (weights, epoch)
        history.extend(records)

    # 选定两套权重后再打开测试照片，复用原版的评测函数。
    test = load_images(ROOT, test_rows)
    metrics, predictions = [], []
    results = ROOT / "results" / "improved"
    results.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=results) as temp:
        staging = Path(temp)
        for count, (weights, epoch) in selected.items():
            model = ImprovedCNN().to(DEVICE)
            model.load_state_dict(weights)
            run = f"improved_{count}"
            rows = test_model(model, test_rows, test, run)
            predictions.extend(rows)
            correct = sum(row["correct"] for row in rows)
            filename = f"cnn_{count}_per_class.pt"
            torch.save(dict(model_state_dict=weights, architecture="ImprovedCNN",
                            class_names=CLASS_NAMES, image_size=IMAGE_SIZE, seed=SEED,
                            train_per_class=count, selected_epoch=epoch), staging / filename)
            metrics.append(dict(run=run, train_per_class=count, train_count=count * 2,
                                validation_count=len(val_rows), selected_epoch=epoch,
                                test_count=len(rows), test_correct=correct,
                                test_accuracy=correct / len(rows),
                                checkpoint=(results / filename).relative_to(ROOT).as_posix()))
            print(f"每类 {count}，选中第 {epoch} 轮，测试 {correct}/{len(rows)} "
                  f"({correct/len(rows):.1%})", flush=True)
        write_csv(staging / "training_history.csv", history)
        write_csv(staging / "cnn_test_predictions.csv", predictions)
        write_csv(staging / "cnn_test_metrics.csv", metrics)
        for path in staging.iterdir():
            os.replace(path, results / path.name)


if __name__ == "__main__":
    main()
