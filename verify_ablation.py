"""核对答辩第 2 至 9 页。只读项目数据，在 CPU 上计算，不训练、不保存权重。

在 cat-dog-classification 目录里，使用项目的 .venv/bin/python 运行此文件。
也可以把项目根目录作为唯一参数传入。
"""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
if not (ROOT / 'ablation.py').is_file():
    raise SystemExit('请把 cat-dog-classification 的完整路径作为参数传入。')
sys.path.insert(0, str(ROOT))
from ablation import SEEDS, VARIANTS, build_model
from pet_data import load_manifest
from train_cnn import BATCH_SIZE, IMAGE_TRANSFORM, load_images
from train_cnn_optimized import augment

RESULTS = ROOT / 'results/ablation'
BASE, BOTH = 'improved', 'residual_se'


def read_csv(name):
    with (RESULTS / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def trace_gate():
    """第 3、4 页。跟踪同一条 SE 通道，并对它的偏置做中央差分。"""
    saved = torch.load(RESULTS / 'checkpoints/residual_se_42.pt',
                       map_location='cpu', weights_only=True)
    model = build_model(BOTH)
    model.load_state_dict(saved['model_state_dict'])
    model = model.double().eval()   # 固定 BN 和 Dropout 的行为，仍然可以求导
    with Image.open(ROOT / 'cat.png') as im:
        batch = IMAGE_TRANSFORM(im.convert('RGB')).unsqueeze(0).double()
    x = (batch - 0.5) / 0.5
    block = model.features[0]
    gate = block.attention.gate
    # 通道从 0 开始编号。捷径分支的第 2 号通道保留了归一化后的蓝色分量。
    pos = (0, 2, 48, 48)
    with torch.no_grad():
        features = block.convs(x)
        weights = gate(features)[:, :, None, None]
        shortcut = F.pad(x, (0, 0, 0, 0, 0, features.size(1) - x.size(1)))
        scaled = features * weights
        joined = scaled + shortcut
        torch.testing.assert_close(block(x), block.pool(F.relu(joined)))
        print('第 3 页   卷积响应、SE 系数、乘积、捷径、相加结果')
        print([round(v.item(), 7) for v in [features[pos], weights[0, 2, 0, 0],
              scaled[pos], shortcut[pos], joined[pos]]])

    def loss_on_cat():
        return F.cross_entropy(model(batch), torch.tensor([0]))

    # gate[4] 是第二个全连接层，后面紧跟 Sigmoid。
    bias = gate[4].bias
    loss = loss_on_cat()
    loss.backward()
    auto = bias.grad[2].item()
    h = 0.0001
    with torch.no_grad():
        b = bias[2].item()
        try:
            bias[2] = b + h
            hi = loss_on_cat().item()
            bias[2] = b - h
            lo = loss_on_cat().item()
        finally:
            bias[2] = b
    numeric = (hi - lo) / (2 * h)
    print(f'第 4 页   损失 L(b-h)={lo:.13f}  L(b)={loss.item():.13f}  L(b+h)={hi:.13f}')
    print(f'自动求导 {auto:+.10f}   中央差分 {numeric:+.10f}')
    assert abs(auto - numeric) < 1e-8
    assert abs(bias[2].item() - b) < 1e-12


def check_first_batch():
    """第 5 页。固定打乱次序，只比较建模后是否重置增强的随机序列。"""
    train = [r for r in load_manifest() if r['split'] == 'train']
    assert len(train) == 1200
    seed = 42

    def first_batch(variant, reset):
        torch.manual_seed(seed)
        build_model(variant)
        if reset:
            torch.manual_seed(seed)
        # 和 fit() 一样，让 DataLoader 使用独立的随机数生成器。
        batches = DataLoader(range(len(train)), batch_size=BATCH_SIZE, shuffle=True,
                             generator=torch.Generator().manual_seed(seed))
        ids = next(iter(batches)).tolist()
        images = load_images(ROOT, [train[i] for i in ids]).tensors[0]
        return ids, augment(images)

    for reset in [False, True]:
        ids_a, a = first_batch(BASE, reset)
        ids_b, b = first_batch(BOTH, reset)
        assert ids_a == ids_b
        # 只在一张图的所有 RGB 数值相等时记作一次匹配。
        matched = int((a == b).flatten(1).all(1).sum())
        print('第 5 页  ', '重设种子' if reset else '不重设种子',
              f'增强后完全相同 {matched}/{len(ids_a)} 张')
        if reset:
            assert torch.equal(a, b)


def compare_runs():
    """第 2、6、7、9 页。按种子一一配对，所有差值的单位均为百分点。"""
    runs = {(r['variant'], int(r['seed'])): r for r in read_csv('runs.csv')}
    history = read_csv('training_history.csv')
    assert len(runs) == 25 and len(history) == 1000
    for key, r in runs.items():
        records = [h for h in history if (h['variant'], int(h['seed'])) == key]
        assert len(records) == 40 and int(r['test_count']) == 200
        best = max(records, key=lambda h: (float(h['validation_accuracy']),
                                           -float(h['validation_loss'])))
        assert best['epoch'] == r['selected_epoch']

    def score(variant, seed):
        return int(runs[variant, seed]['test_correct']) / 2  # 200 张图，每张占 0.5 个百分点

    for v in VARIANTS:
        scores = [score(v, s) for s in SEEDS]
        print(v, '参数量', runs[v, 42]['parameters'], scores, '平均', mean(scores))
    diffs = [score(BOTH, s) - score(BASE, s) for s in SEEDS]
    print('第 6 页   组合版减普通八层', diffs, '平均差', mean(diffs))
    # 固定残差开关，分别比较有无 SE 的准确率。
    no_skip = [score('se', s) - score(BASE, s) for s in SEEDS]
    with_skip = [score(BOTH, s) - score('residual', s) for s in SEEDS]
    interaction = [y - x for x, y in zip(no_skip, with_skip)]
    print('第 7 页   不接残差时加 SE', mean(no_skip), '接残差时加 SE', mean(with_skip))
    print('逐种子的交互差', interaction, '平均', mean(interaction))
    without_one = [mean(diffs[:i] + diffs[i+1:]) for i in range(len(diffs))]
    print('第 9 页   依次排除种子 42 到 46 后的均值差', without_one)
    return runs


def pair_photos(runs):
    """第 8 页。先按种子和图片编号对齐，再统计哪一类的答对次数发生变化。"""
    rows = read_csv('predictions.csv')
    pair = {(r['variant'], int(r['seed']), r['image_id']): r for r in rows}
    assert len(rows) == len(pair) == 5000
    ids = {r['image_id'] for r in rows}
    assert len(ids) == 200
    for (v, s), record in runs.items():
        assert sum(int(pair[v, s, i]['correct']) for i in ids) == int(record['test_correct'])
    for label in ['cat', 'dog']:
        counts = Counter()
        for s in SEEDS:
            for i in ids:
                a, b = pair[BASE, s, i], pair[BOTH, s, i]
                assert a['label'] == b['label']
                if a['label'] == label:
                    counts[int(a['correct']), int(b['correct'])] += 1
        assert sum(counts.values()) == 500
        gain, lost = counts[0, 1], counts[1, 0]
        print(f'第 8 页   {label}  改对 {gain} 次，改错 {lost} 次，净变动 {gain-lost:+d} 次')
    for v in [BASE, BOTH]:
        r = pair[v, 44, 'samoyed_84']
        print(v, r['image_id'], r['prediction'], f"{float(r['confidence']):.2%}")


if __name__ == '__main__':
    torch.set_num_threads(2)
    trace_gate()
    check_first_batch()
    pair_photos(compare_runs())
