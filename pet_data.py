import csv
import hashlib
import shutil
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.csv"
OXFORD = DATA / "oxford"
OXFORD_SOURCE = "https://www.robots.ox.ac.uk/~vgg/data/pets/"
OXFORD_DOWNLOAD = "https://thor.robots.ox.ac.uk/pets/"
ARCHIVES = {
    "images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
    "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f",
}
SIDE_IDS = {
    "cat": ("Sphynx_59", "Abyssinian_57", "Bengal_22", "Siamese_20"),
    "dog": ("miniature_pinscher_52", "leonberger_99", "english_setter_67", "scottish_terrier_28"),
}
EMOJIS = {"cat": ("1f408", "1f431"), "dog": ("1f415", "1f436")}
EMOJI_URL = "https://raw.githubusercontent.com/twitter/twemoji/v14.0.2/assets/72x72/"
LABELS = {"1": "cat", "2": "dog"}
FIELDS = ("image_id", "split", "label", "path", "mask_path", "source")
SEED = 42


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"下载 {url}", flush=True)
    with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)
    temporary.replace(destination)


def md5(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def prepare_oxford() -> None:
    OXFORD.mkdir(parents=True, exist_ok=True)
    for name, checksum in ARCHIVES.items():
        if (OXFORD / f".{name}.extracted").exists():
            continue

        archive = DATA / "downloads" / name
        if not archive.exists() or md5(archive) != checksum:
            download(OXFORD_DOWNLOAD + name, archive)
            if md5(archive) != checksum:
                raise RuntimeError(f"下载文件的校验值不对：{archive}")

        print(f"解压 {name}", flush=True)
        with tarfile.open(archive) as compressed:
            compressed.extractall(OXFORD, filter="data")
        (OXFORD / f".{name}.extracted").touch()


def annotations(official_split: str) -> dict[str, str]:
    result = {}
    for line in (OXFORD / "annotations" / f"{official_split}.txt").read_text().splitlines():
        image_id, _, species, _ = line.split()
        result[image_id] = LABELS[species]
    return result


def oxford_row(image_id: str, split: str, label: str) -> dict[str, str]:
    image = OXFORD / "images" / f"{image_id}.jpg"
    mask = OXFORD / "annotations" / "trimaps" / f"{image_id}.png"
    with Image.open(image) as original, Image.open(mask) as trimap:
        original.load()
        trimap.load()
        if original.size != trimap.size:
            raise ValueError(f"图片和掩膜尺寸不同：{image_id}")

    return {
        "image_id": image_id,
        "split": split,
        "label": label,
        "path": image.relative_to(ROOT).as_posix(),
        "mask_path": mask.relative_to(ROOT).as_posix(),
        "source": OXFORD_SOURCE,
    }


def select_oxford(
    ids: dict[str, str], label: str, split: str, count: int, excluded: set[str]
) -> list[dict[str, str]]:
    eligible = [image_id for image_id, species in ids.items() if species == label and image_id not in excluded]
    ordered = sorted(eligible, key=lambda image_id: hashlib.sha256(f"{SEED}:{image_id}".encode()).digest())
    rows = []
    for image_id in ordered:
        try:
            row = oxford_row(image_id, split, label)
        except (OSError, ValueError) as error:
            print(f"跳过无法配对的图像 {image_id}：{error}", flush=True)
            continue
        rows.append(row)
        excluded.add(image_id)
        if len(rows) == count:
            return rows
    raise RuntimeError(f"{split} 中能读取的 {label} 图片不足 {count} 张")


def cartoon_rows() -> list[dict[str, str]]:
    rows = []
    for label, icons in EMOJIS.items():
        for icon in icons:
            name = f"twemoji-{icon}"
            url = f"{EMOJI_URL}{icon}.png"
            original_path = DATA / "downloads" / f"{name}.png"
            image_path = DATA / "cartoons" / f"{name}.png"
            if not original_path.exists():
                download(url, original_path)
            if not image_path.exists():
                image_path.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(original_path) as original:
                    rgba = original.convert("RGBA")
                    canvas = Image.new("RGB", (rgba.width + 24, rgba.height + 24), "white")
                    canvas.paste(rgba, (12, 12), rgba.getchannel("A"))
                    canvas.save(image_path)
            rows.append({
                "image_id": name, "split": "cartoon", "label": label,
                "path": image_path.relative_to(ROOT).as_posix(), "mask_path": "", "source": url,
            })
    return rows


def prepare_manifest() -> list[dict[str, str]]:
    prepare_oxford()
    trainval = annotations("trainval")
    test = annotations("test")
    if trainval.keys() & test.keys():
        raise RuntimeError("官方训练和测试清单中存在相同图片 ID")

    seen = {image_id for ids in SIDE_IDS.values() for image_id in ids}
    rows = []
    for label, side_ids in SIDE_IDS.items():
        for image_id in side_ids:
            if test.get(image_id) != label:
                raise RuntimeError(f"侧脸图片的测试集标签不符：{image_id}")
            rows.append(oxford_row(image_id, "side", label))
        rows.extend(select_oxford(trainval, label, "validation", 60, seen))
        rows.extend(select_oxford(trainval, label, "train", 600, seen))
        rows.extend(select_oxford(test, label, "test", 100, seen))
    rows.extend(cartoon_rows())

    temporary = MANIFEST.with_suffix(".csv.part")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(MANIFEST)
    return rows


def load_manifest() -> list[dict[str, str]]:
    if not MANIFEST.exists():
        raise FileNotFoundError(f"缺少 {MANIFEST}。请先运行 ./.venv/bin/python pet_data.py")
    with MANIFEST.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


if __name__ == "__main__":
    rows = prepare_manifest()
    counts = Counter((row["split"], row["label"]) for row in rows)
    print("数据划分：训练 / 验证 / 原图测试 / 侧脸 / 卡通")
    for split in ("train", "validation", "test", "side", "cartoon"):
        print(f"{split:<11} 猫 {counts[split, 'cat']:>3} 张   狗 {counts[split, 'dog']:>3} 张")
    print(f"保存 {len(rows)} 条素材记录到 {MANIFEST.relative_to(ROOT)}")
