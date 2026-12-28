import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from compute_device import DEVICE, device_summary

ROOT = Path(__file__).resolve().parent
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
TRANSFORM = WEIGHTS.transforms()
CAT_CLASSES = slice(281, 286)
DOG_CLASSES = slice(151, 269)
LABEL_NAMES = {"cat": "猫", "dog": "狗", "other": "其他"}


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    imagenet_label: str
    imagenet_confidence: float
    scores: dict[str, float]


def prepare_canvas(image: Image.Image) -> Image.Image:
    """裁出与官方预处理相同的画面，供配对实验修改像素。"""
    rgb = image.convert("RGB")
    resized = TF.resize(rgb, TRANSFORM.resize_size, TRANSFORM.interpolation)
    return TF.center_crop(resized, TRANSFORM.crop_size)


def prepare_mask(mask: Image.Image) -> Image.Image:
    """让分割掩膜与照片对齐，使用最近邻保留整数标签。"""
    resized = TF.resize(mask, TRANSFORM.resize_size, InterpolationMode.NEAREST)
    return TF.center_crop(resized, TRANSFORM.crop_size)


def encode_canvas(canvas: Image.Image) -> torch.Tensor:
    """把已裁好的 RGB 图转成归一化的 float32 张量 [3, 224, 224]。"""
    tensor = TF.pil_to_tensor(canvas)
    tensor = TF.convert_image_dtype(tensor, torch.float32)
    return TF.normalize(tensor, TRANSFORM.mean, TRANSFORM.std)


def group_scores(probabilities: torch.Tensor) -> dict[str, torch.Tensor]:
    """在最后一维按家猫、家犬、其余类别分别求和。"""
    return {
        "cat": probabilities[..., CAT_CLASSES].sum(dim=-1),
        "dog": probabilities[..., DOG_CLASSES].sum(dim=-1),
        "other": (
            probabilities[..., :DOG_CLASSES.start].sum(dim=-1)
            + probabilities[..., DOG_CLASSES.stop:CAT_CLASSES.start].sum(dim=-1)
            + probabilities[..., CAT_CLASSES.stop:].sum(dim=-1)
        ),
    }


def decode_predictions(logits: torch.Tensor) -> list[Prediction]:
    # 用双精度做概率计算，避免归并后的舍入误差跨过阈值边界。
    probabilities = logits.cpu().softmax(dim=1, dtype=torch.float64)
    scores_by_group = group_scores(probabilities)
    best_scores, best_indices = probabilities.max(dim=1)
    categories = WEIGHTS.meta["categories"]
    predictions = []

    for row, (best_score, best_index) in enumerate(zip(best_scores, best_indices)):
        scores = {label: values[row].item() for label, values in scores_by_group.items()}
        label = max(scores, key=scores.__getitem__)
        predictions.append(
            Prediction(label, scores[label], categories[best_index.item()], best_score.item(), scores)
        )

    return predictions


class ResNet18Classifier:
    def __init__(self) -> None:
        self.model = resnet18(weights=WEIGHTS).to(DEVICE).eval()

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.model(batch.to(DEVICE))

    def predict_canvases(self, canvases: list[Image.Image]) -> list[Prediction]:
        batch = torch.stack([encode_canvas(canvas) for canvas in canvases])
        return decode_predictions(self.forward(batch))


def main() -> None:
    parser = argparse.ArgumentParser(description="用预训练 ResNet18 预测一张猫狗图片。")
    parser.add_argument("image", type=Path, nargs="?", default=ROOT / "cat.png")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(device_summary())

    try:
        with Image.open(args.image) as image:
            print("宽和高", image.size)
            print("颜色模式", image.mode)
            tensor = encode_canvas(prepare_canvas(image))
    except OSError as error:
        parser.error(f"无法读取图片 {args.image}（{error}）")

    print("单张图的形状", tensor.shape)
    print("数据类型", tensor.dtype)
    batch = tensor.unsqueeze(0)
    print("模型输入的形状", batch.shape)

    classifier = ResNet18Classifier()
    logits = classifier.forward(batch)
    print("模型输出的形状", logits.shape)
    prediction = decode_predictions(logits)[0]
    print("模型首选", prediction.imagenet_label)
    print(f"该类别的置信度 {prediction.imagenet_confidence:.1%}")
    for label, score in prediction.scores.items():
        print(f"{LABEL_NAMES[label]}组得分 {score:.1%}")
    print(f"基础预测 {LABEL_NAMES[prediction.label]}（{prediction.confidence:.1%}）")


if __name__ == "__main__":
    main()
