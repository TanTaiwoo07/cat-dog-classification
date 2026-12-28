"""用消融实验中选出的 CNN 权重预测一张照片，无需下载模型或训练集。"""
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from ablation import ARCHIVE, SEEDS, VARIANTS, build_model
from compute_device import DEVICE, device_summary
from pet_data import ROOT
from train_cnn import CLASS_NAMES, IMAGE_SIZE, IMAGE_TRANSFORM


def predict(image_path, variant, seed):
    path = ARCHIVE / "checkpoints" / f"{variant}_{seed}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["variant"], saved["seed"]) != (variant, seed):
        raise ValueError(f"权重文件与模型或种子不匹配：{path.name}")
    if tuple(saved["class_names"]) != CLASS_NAMES or saved["image_size"] != IMAGE_SIZE:
        raise ValueError(f"权重文件与类别顺序或输入尺寸不匹配：{path.name}")

    model = build_model(variant)
    model.load_state_dict(saved["model_state_dict"])
    model.to(DEVICE).eval()
    # 与训练时的 load_images 一致。模型内部会进行归一化。
    with Image.open(image_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        batch = IMAGE_TRANSFORM(rgb).unsqueeze(0)
    with torch.inference_mode():
        probabilities = model(batch.to(DEVICE)).softmax(dim=1)[0].cpu()
    return dict(zip(CLASS_NAMES, probabilities.tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=ROOT / "cat.png",
                        help="图片路径，默认使用项目里的 cat.png")
    parser.add_argument("--variant", choices=VARIANTS, default="improved", help="模型结构")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42, help="训练时使用的随机种子")
    args = parser.parse_args()
    print(device_summary())
    try:
        scores = predict(args.image, args.variant, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{args.image.name}  {args.variant}_{args.seed}.pt")
    print(f"预测为 {max(scores, key=scores.get)}  猫 {scores['cat']:.2%}  狗 {scores['dog']:.2%}")


if __name__ == "__main__":
    main()
