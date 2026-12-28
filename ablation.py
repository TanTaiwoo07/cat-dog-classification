"""默认评估 25 份归档权重。使用 --retrain 在独立目录训练或续跑。"""
import argparse
import hashlib
import os
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from compute_device import DEVICE, device_summary
from pet_data import ROOT, load_manifest
from train_cnn import (BATCH_SIZE, CLASS_NAMES, IMAGE_SIZE, SmallCNN, load_images,
                       snapshot_weights, split_rows, test_model, write_csv)
from train_cnn_optimized import EPOCHS, MAX_LR, ImprovedCNN, train_one_epoch, validate

SEEDS = (42, 43, 44, 45, 46)
VARIANTS = ("small", "improved", "residual", "se", "residual_se")
ARCHIVE = ROOT / "results" / "ablation"
OUTPUT = ARCHIVE  # 保留原先通过 ablation.OUTPUT 指定训练目录的用法。


class ChannelAttention(nn.Module):
    """每个通道先取空间平均，再根据整张图学习一个 0 到 1 之间的权重。"""
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 8
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, hidden), nn.ReLU(),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, features):
        weights = self.gate(features)[:, :, None, None]
        return features * weights


class FeatureBlock(nn.Module):
    """复用八层网络的原始卷积参数，在第二次激活前加入可选分支。"""
    def __init__(self, block, residual, use_se):
        super().__init__()
        self.convs = block[:5]
        channels = block[3].out_channels
        self.attention = ChannelAttention(channels) if use_se else nn.Identity()
        self.residual = residual
        self.pool = block[6]

    def forward(self, x):
        out = self.attention(self.convs(x))
        if self.residual:
            # 每个块的输出通道更多，用零补齐通道，保留原来的高和宽。
            shortcut = F.pad(x, (0, 0, 0, 0, 0, out.size(1) - x.size(1)))
            out = out + shortcut
        return self.pool(F.relu(out))


class NormalizedSmallCNN(SmallCNN):
    def forward(self, images):
        return super().forward((images - 0.5) / 0.5)


def build_model(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == "small":
        return NormalizedSmallCNN()
    model = ImprovedCNN()
    if variant != "improved":
        model.features = nn.Sequential(*[
            FeatureBlock(block, variant in ("residual", "residual_se"),
                         variant in ("se", "residual_se"))
            for block in model.features
        ])
    return model


def fit(variant, seed, train, validation):
    torch.manual_seed(seed)
    model = build_model(variant).to(DEVICE)
    # SE 的额外参数会消耗随机数。重新设种子使成对实验使用相同的增强序列。
    torch.manual_seed(seed)
    batches = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=len(batches),
        pct_start=0.15, cycle_momentum=False,
    )
    history = []
    best = (-1, float("-inf"))
    for epoch in range(1, EPOCHS + 1):
        loss, accuracy = train_one_epoch(model, batches, optimizer, scheduler)
        val_accuracy, val_loss = validate(model, validation)
        score = (val_accuracy, -val_loss)
        if score > best:
            best = score
            best_epoch = epoch
            weights = snapshot_weights(model)
        history.append(dict(variant=variant, seed=seed, epoch=epoch, train_loss=loss,
                            train_accuracy=accuracy, validation_loss=val_loss,
                            validation_accuracy=val_accuracy, selected=0))
        if epoch % 10 == 0:
            print(f"{variant} seed={seed} 轮次 {epoch} 验证 {val_accuracy:.1%} 最佳 {best[0]:.1%}", flush=True)
    history[best_epoch-1]["selected"] = 1
    return dict(variant=variant, seed=seed, selected_epoch=best_epoch, history=history,
                model_state_dict=weights, class_names=CLASS_NAMES, image_size=IMAGE_SIZE)


def summarize(metrics):
    summary = []
    for variant in VARIANTS:
        records = [row for row in metrics if row["variant"] == variant]
        scores = [row["test_accuracy"] for row in records]
        summary.append(dict(variant=variant, runs=len(scores), parameters=records[0]["parameters"],
                            mean_validation=statistics.mean(r["validation_accuracy"] for r in records),
                            mean_test=statistics.mean(scores), sample_std=statistics.stdev(scores),
                            min_test=min(scores), max_test=max(scores)))
        print(f"{variant}: {statistics.mean(scores):.1%} ± {statistics.stdev(scores):.1%}")
    return summary


def evaluate(paths, test_rows, staging):
    test = load_images(ROOT, test_rows)
    metrics, predictions, history = [], [], []
    for path in paths:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        variant, seed = saved["variant"], saved["seed"]
        if (path.stem != f"{variant}_{seed}" or tuple(saved["class_names"]) != CLASS_NAMES
                or saved["image_size"] != IMAGE_SIZE):
            raise ValueError(f"权重文件的模型、种子、类别或尺寸不匹配：{path.name}")
        model = build_model(variant)
        model.load_state_dict(saved["model_state_dict"])
        model.to(DEVICE)
        rows = test_model(model, test_rows, test, path.stem)
        predictions.extend(dict(variant=variant, seed=seed, **r) for r in rows)
        history.extend(saved["history"])
        epoch = saved["selected_epoch"]
        correct = sum(r["correct"] for r in rows)
        cats = sum(r["correct"] for r in rows if r["label"] == "cat")
        metrics.append(dict(variant=variant, seed=seed, selected_epoch=epoch,
                            parameters=sum(p.numel() for p in model.parameters()),
                            validation_accuracy=saved["history"][epoch-1]["validation_accuracy"],
                            test_correct=correct, test_count=len(rows), cat_correct=cats,
                            dog_correct=correct-cats, test_accuracy=correct/len(rows),
                            checkpoint=path.relative_to(ROOT).as_posix()))
    write_csv(staging / "training_history.csv", history)
    write_csv(staging / "predictions.csv", predictions)
    write_csv(staging / "runs.csv", metrics)
    write_csv(staging / "summary.csv", summarize(metrics))


def training_id():
    """只对新训练做续跑判断，避免把不同后端的训练混到同一组。"""
    fingerprint = hashlib.sha256()
    fingerprint.update(DEVICE.type.encode())
    for source in (Path(__file__), ROOT / "compute_device.py", ROOT / "train_cnn.py",
                   ROOT / "train_cnn_optimized.py", ROOT / "data" / "manifest.csv"):
        fingerprint.update(source.read_bytes())
    return fingerprint.hexdigest()


def train_variants(paths, train_rows, val_rows, staging):
    run_id = training_id()
    train = load_images(ROOT, train_rows)
    validation = DataLoader(load_images(ROOT, val_rows), batch_size=BATCH_SIZE)
    for index, ((variant, seed), path) in enumerate(paths.items(), start=1):
        if path.exists():
            previous = torch.load(path, map_location="cpu", weights_only=True)
            if (previous.get("run_id") == run_id and previous.get("variant") == variant
                    and previous.get("seed") == seed):
                print("复用已完成训练", path.name, flush=True)
                continue
        saved = fit(variant, seed, train, validation)
        torch.save(dict(run_id=run_id, **saved), staging / path.name)
        os.replace(staging / path.name, path)
        print(f"已完成 {index}/{len(paths)}，{path.stem} 选中第 {saved['selected_epoch']} 轮", flush=True)


def main(*, retrain=False):
    torch.set_num_threads(4)
    output = ROOT / "results" / "retrain" if retrain else OUTPUT
    # 归档权重来自原始实验。新设备的评估结果另存，避免覆盖答辩的数据。
    archived = output == ARCHIVE
    reports = ROOT / "results" / "evaluation" if archived else output
    folder = output / "checkpoints"
    paths = {(v, s): folder / f"{v}_{s}.pt" for s in SEEDS for v in VARIANTS}
    print(device_summary(), "· 评估归档权重" if archived else f"· 训练 {len(paths)} 组，每组 {EPOCHS} 轮",
          flush=True)
    manifest = load_manifest()
    train_rows = split_rows(manifest, "train", 600)
    val_rows = split_rows(manifest, "validation", 60)
    test_rows = split_rows(manifest, "test", 100)
    all_rows = train_rows + val_rows + test_rows
    if len({r["image_id"] for r in all_rows}) != len(all_rows):
        raise ValueError("数据集有重复图片编号")
    if archived:
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"缺少 {path.name}，请恢复归档权重或使用 --retrain 重新训练。")
    else:
        folder.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=reports) as tmp:
        staging = Path(tmp)
        if not archived:
            train_variants(paths, train_rows, val_rows, staging)
        evaluate(paths.values(), test_rows, staging)
        for path in staging.glob("*.csv"):
            os.replace(path, reports / path.name)
    print("结果目录", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="在 results/retrain 下训练，复用已完成的同配置权重")
    main(retrain=parser.parse_args().retrain)
