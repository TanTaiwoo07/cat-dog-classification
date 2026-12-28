"""把实验生成的表格和图像打包成可以离线打开的演示页。"""

import base64
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONDITIONS = ("clean", "occlusion", "blur", "noise", "background", "grayscale", "side", "cartoon")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def row_key(row):
    return row["split"], row["image_id"], row["condition"], int(row["level"])


def number(value):
    return float(value) if value else None


def load_results(results):
    predictions = {row_key(row): row for row in read_csv(results / "predictions.csv")}
    gallery = {}
    for preview in read_csv(results / "demo_samples.csv"):
        split, image_id, condition, level = row_key(preview)
        raw = predictions[split, image_id, condition, level]
        sample = gallery.setdefault((split, image_id), {"id": image_id, "split": split, "label": raw["label"], "variants": []})
        image = base64.b64encode((results / preview["path"]).read_bytes()).decode("ascii")
        sample["variants"].append({
            "condition": condition,
            "level": level,
            "image": f"data:image/png;base64,{image}",
            "prediction": raw["prediction"],
            "confidence": float(raw["confidence"]),
            "imagenetLabel": raw["imagenet_label"],
            "imagenetConfidence": float(raw["imagenet_confidence"]),
            "scores": {name: float(raw[f"{name}_score"]) for name in ("cat", "dog", "other")},
        })

    metrics = [
        {
            "split": row["split"], "condition": row["condition"], "level": int(row["level"]),
            "count": int(row["count"]), "correct": int(row["correct"]), "accuracy": float(row["accuracy"]),
            "confidence": float(row["mean_confidence"]), "delta": number(row["mean_confidence_delta"]),
        }
        for row in read_csv(results / "metrics.csv")
        if row["split"] != "validation"
    ]
    metrics.sort(key=lambda row: (CONDITIONS.index(row["condition"]), row["level"]))
    threshold_rows = read_csv(results / "risk_coverage.csv")
    chosen_validation = next(
        row for row in threshold_rows if row["split"] == "validation" and row["selected"] in {"1", "true", "True"}
    )
    risk = [
        {
            "threshold": float(row["threshold"]), "total": int(row["total"]), "accepted": int(row["accepted"]),
            "errors": int(row["errors"]), "coverage": number(row["coverage"]), "risk": number(row["selective_risk"]),
            "selected": row["selected"].strip().lower() in {"1", "true"},
        }
        for row in threshold_rows
        if row["split"] == "test"
    ]
    if not gallery or not risk:
        raise ValueError("请先完成实验并生成预览图片和阈值评估结果。")

    cnn = []
    for version, folder in (("原版", results), ("改进版", results / "improved")):
        cnn_path = folder / "cnn_test_metrics.csv"
        if not cnn_path.is_file():
            continue
        for row in read_csv(cnn_path):
            cnn.append({
                "version": version,
                "perClass": int(row["train_per_class"]), "epoch": int(row["selected_epoch"]),
                "correct": int(row["test_correct"]), "count": int(row["test_count"]),
                "accuracy": float(row["test_accuracy"]),
            })
    cnn.sort(key=lambda row: row["perClass"])
    summary_path = results / "ablation" / "summary.csv"
    comparisons = []
    if summary_path.is_file():
        names = {"small": "三层 CNN", "improved": "八层 CNN", "residual": "八层＋残差",
                 "se": "八层＋SE", "residual_se": "八层＋残差＋SE"}
        for row in read_csv(summary_path):
            comparisons.append({
                "model": names[row["variant"]], "runs": int(row["runs"]),
                "mean": float(row["mean_test"]), "sd": float(row["sample_std"]),
                "low": float(row["min_test"]), "high": float(row["max_test"]),
            })
    ordered_gallery = sorted(gallery.values(), key=lambda sample: sample["split"] != "test")
    return {
        "gallery": ordered_gallery,
        "metrics": metrics,
        "risk": risk,
        "validationCoverage": float(chosen_validation["coverage"]),
        "cnn": cnn,
        "comparisons": comparisons,
    }


def render(results=RESULTS):
    data = load_results(results)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    destination = results / "demo.html"
    with TemporaryDirectory(prefix=".demo-", dir=results) as staging:
        rendered = Path(staging) / destination.name
        rendered.write_text(HTML.replace("__RESULTS_JSON__", payload), encoding="utf-8")
        rendered.replace(destination)
    return destination


def main():
    try:
        print(f"离线演示已生成 {render()}")
    except (OSError, KeyError, ValueError, StopIteration) as error:
        raise SystemExit(f"无法生成演示。请先运行 experiment.py。{error}") from error


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>猫狗分类与困难样本实验</title>
<style>
:root {
  color-scheme: light;
  --paper: #f5f1e9;
  --surface: #fffcf5;
  --ink: #1b2c31;
  --muted: #526362;
  --line: #dfdbcf;
  --accent: #9e462f;
  --navy: #20353a;
  --green: #22665b;
  --radius: 18px;
  font: 16px/1.55 "Instrument Sans", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  color: var(--ink);
  background: var(--paper);
}
* { box-sizing: border-box; }
body { margin: 0; }
h1, h2, h3, p, figure { margin: 0; }
h1 { font-size: clamp(2rem, 5vw, 3.35rem); line-height: 1.13; letter-spacing: -.055em; }
h2 { font-size: 1.3rem; letter-spacing: -.035em; }
h3 { font-size: 1.02rem; }
header.hero { background: var(--navy); color: #fffef1; }
.hero-inner, main { width: min(1200px, calc(100% - 44px)); margin-inline: auto; }
.hero-inner { padding: 28px 0 32px; }
.hero p { color: #c9d7d1; margin-top: 10px; font-size: .94rem; }
main { margin-block: 20px 32px; display: grid; gap: 16px; }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 18px; min-width: 0; }
.summary { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.stat { padding: 12px 15px; border-radius: 13px; background: #efe9db; min-width: 0; }
.stat strong { display: block; font-size: clamp(1.2rem, 2.6vw, 1.75rem); font-variant-numeric: tabular-nums; line-height: 1.2; }
.stat span { font-size: .82rem; color: var(--muted); }
.stat small { display: block; color: var(--accent); font-size: .76rem; }
.section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 8px 18px; flex-wrap: wrap; margin-bottom: 12px; }
.hint, .label, figcaption { color: var(--muted); font-size: .83rem; }
.controls { display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 10px; margin-bottom: 14px; }
.controls label { display: grid; gap: 4px; font-size: .86rem; font-weight: 650; }
select { width: 100%; padding: 8px 10px; border: 1px solid #c8cfc5; border-radius: 8px; color: var(--ink); background: #fffefa; font: inherit; }
select:disabled { color: var(--muted); background: #f2eee5; }
:focus-visible { outline: 3px solid #ae512e; outline-offset: 2px; }
.comparison { display: grid; grid-template-columns: 1fr 1fr minmax(235px, 1.02fr); gap: 13px; }
.comparison[data-paired="false"] { grid-template-columns: 1fr minmax(235px, 1fr); }
.photo[hidden] { display: none; }
.photo { display: grid; align-content: start; gap: 7px; min-width: 0; }
.photo img { display: block; width: 100%; aspect-ratio: 1; object-fit: contain; background: #eee9db; border-radius: 11px; }
.photo figcaption { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }
.photo figcaption strong { color: var(--ink); }
.decision { border: 1px solid #ebdfcb; background: #f7f0e2; border-radius: 12px; padding: 13px; align-self: start; display: grid; gap: 9px; }
.decision h3 { display: flex; justify-content: space-between; gap: 3px 8px; flex-wrap: wrap; align-items: center; }
.status { padding: 1px 7px; border-radius: 8px; font-size: .76rem; color: #fff; background: var(--green); }
.status[data-accept="false"] { background: var(--accent); }
.score { display: grid; grid-template-columns: 2.2rem 1fr 3.9rem; align-items: center; gap: 7px; font-size: .81rem; }
.score output { text-align: right; font-variant-numeric: tabular-nums; }
.score-track { height: 7px; border-radius: 20px; background: #e1ded1; overflow: hidden; }
.score-track span { display: block; height: 100%; border-radius: 20px; background: var(--green); }
.score[data-label="dog"] .score-track span { background: var(--accent); }
.score[data-label="other"] .score-track span { background: #536c79; }
.threshold { display: grid; gap: 2px; padding-top: 7px; border-top: 1px solid var(--line); }
.threshold label { display: flex; justify-content: space-between; font-size: .82rem; }
input[type="range"] { width: 100%; accent-color: var(--accent); }
.charts { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.chart-wrap canvas { width: 100%; height: 205px; display: block; }
.legend { display: flex; gap: 6px 14px; flex-wrap: wrap; color: var(--muted); font-size: .79rem; margin-bottom: 5px; }
.legend span { display: flex; gap: 4px; align-items: center; }
.legend i { width: .75rem; height: .16rem; display: inline-block; background: currentColor; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: .87rem; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--muted); font-weight: 650; }
tr:last-child td { border-bottom: 0; }
#cnn-section[hidden] { display: none; }
.credits { width: min(1200px, calc(100% - 44px)); margin: 0 auto 24px; color: var(--muted); font-size: .78rem; }
.credits p + p { margin-top: 3px; }
.credits a { color: var(--green); }
@media (max-width: 795px) {
  .comparison { grid-template-columns: 1fr 1fr; }
  .comparison[data-paired="false"] { grid-template-columns: 1fr; }
  .decision { grid-column: 1 / -1; }
}
@media (max-width: 555px) {
  .hero-inner, main, .credits { width: calc(100% - 20px); }
  .hero-inner { padding-block: 22px; }
  .panel { padding: 12px; }
  .controls, .charts { grid-template-columns: 1fr; }
  .summary { gap: 5px; }
  .stat { padding: 9px 7px; }
  .stat span { font-size: .74rem; }
}
</style>
</head>
<body>
<header class="hero"><div class="hero-inner">
  <h1>猫狗分类与困难样本实验</h1>
  <p>ResNet18 · 原图与扰动对照 · 置信度阈值</p>
</div></header>
<main>
  <section class="summary" aria-label="测试集摘要">
    <div class="stat"><strong id="summary-count">—</strong><span>原图测试张数</span></div>
    <div class="stat"><strong id="summary-accuracy">—</strong><span>原图基础准确率</span></div>
    <div class="stat"><strong id="summary-threshold">—</strong><span id="threshold-heading">验证集选定阈值</span><small id="validation-coverage"></small></div>
  </section>
  <section class="panel" aria-labelledby="photo-heading">
    <div class="section-head"><h2 id="photo-heading">单张图像</h2><p class="hint">选择图片和条件，比较模型实际看到的画面。</p></div>
    <div class="controls">
      <label>图片 <select id="sample"></select></label>
      <label>条件 <select id="condition"></select></label>
      <label>强度 <select id="level"></select></label>
    </div>
    <div class="comparison" id="comparison">
      <figure class="photo" id="before-figure">
        <img id="before-image" alt="参考图像">
        <figcaption><strong>参考图</strong><span id="before-label"></span></figcaption>
      </figure>
      <figure class="photo">
        <img id="after-image" alt="当前模型输入">
        <figcaption><strong>当前输入</strong><span id="after-label"></span></figcaption>
      </figure>
      <div class="decision">
        <h3><span id="prediction">—</span><span id="decision-status" class="status" role="status">—</span></h3>
        <p class="label" id="truth"></p>
        <div class="score" data-label="cat"><span>猫</span><div class="score-track"><span></span></div><output></output></div>
        <div class="score" data-label="dog"><span>狗</span><div class="score-track"><span></span></div><output></output></div>
        <div class="score" data-label="other"><span>其他</span><div class="score-track"><span></span></div><output></output></div>
        <p class="label" id="imagenet"></p>
        <div class="threshold">
          <label for="threshold">接受阈值 <output id="threshold-output"></output></label>
          <input id="threshold" type="range" min="0" max="100" step="5">
          <p class="label" id="coverage-at-threshold"></p>
          <p class="label" id="counts-at-threshold"></p>
        </div>
      </div>
    </div>
  </section>
  <div class="charts">
    <section class="panel" aria-labelledby="disturbance-heading">
      <div class="section-head"><h2 id="disturbance-heading">扰动强度与准确率</h2><p class="hint">同一批原图的配对结果</p></div>
      <div id="perturbation-legend" class="legend"></div>
      <div class="chart-wrap"><canvas id="perturbation-chart" role="img" aria-label="四种扰动从原图到重度的测试准确率，数据见下方结果表"></canvas></div>
    </section>
    <section class="panel" aria-labelledby="coverage-heading">
      <div class="section-head"><h2 id="coverage-heading">覆盖率与接受后错误率</h2><p class="hint">测试曲线供比较，正式结果使用验证集决策。</p></div>
      <div class="legend"><span id="risk-legend"></span></div>
      <div class="chart-wrap"><canvas id="risk-chart" role="img" aria-label="测试集覆盖率与接受后错误率，随阈值变化"></canvas></div>
    </section>
  </div>
  <section class="panel" aria-labelledby="results-heading">
    <div class="section-head"><h2 id="results-heading">分条件测试结果</h2><p class="hint">分数变化与同一张原图相比。</p></div>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">条件</th><th scope="col">正确 / 样本</th><th scope="col">准确率</th><th scope="col">平均最高组分数</th><th scope="col">平均分数变化</th></tr></thead>
      <tbody id="metrics-body"></tbody>
    </table></div>
  </section>
  <section id="cnn-section" class="panel" aria-labelledby="cnn-heading" hidden>
    <div class="section-head"><h2 id="cnn-heading">早期单次训练对照</h2><p class="hint">原版训练 8 轮，改进版训练 40 轮。两版使用同一批 200 张测试图。</p></div>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">模型版本</th><th scope="col">每类训练张数</th><th scope="col">选中轮次</th><th scope="col">正确 / 样本</th><th scope="col">测试准确率</th></tr></thead>
      <tbody id="cnn-body"></tbody>
    </table></div>
  </section>
  <section id="comparison-section" class="panel" aria-labelledby="comparison-title" hidden>
    <div class="section-head"><h2 id="comparison-title">五种 CNN 结构的重复实验</h2>
    <p class="hint">每次用 1,200 张图从零训练 40 轮，按验证成绩选权重，在相同的 200 张原图上测试。</p></div>
    <div class="table-wrap"><table>
      <thead><tr><th scope="col">网络结构</th><th scope="col">训练次数</th><th scope="col">平均准确率</th><th scope="col">样本标准差（百分点）</th><th scope="col">最低准确率</th><th scope="col">最高准确率</th></tr></thead>
      <tbody id="comparison-body"></tbody>
    </table></div>
    <p class="hint">种子 42 至 46。标准差反映不同随机初始化和训练顺序下的成绩波动。残差连接把输入加回卷积结果，SE 根据每张图调节通道权重。</p>
  </section>
</main>
<footer class="credits" aria-label="图片来源和许可">
  <p>Oxford-IIIT Pet 照片来自 O. M. Parkhi、A. Vedaldi、A. Zisserman、C. V. Jawahar 的数据集，原图版权归原权利人。图像经缩放、裁剪与标注所示扰动，改编使用同一许可。<br><a href="https://www.robots.ox.ac.uk/~vgg/data/pets/">原始数据</a> · <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a></p>
  <p>卡通图标来自 Twitter, Inc. 和其他贡献者的 Twemoji v14.0.2。图标加白底和边距后缩放裁剪。<br><a href="https://raw.githubusercontent.com/twitter/twemoji/v14.0.2/README.md">Twemoji 来源</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></p>
</footer>
<script id="results" type="application/json">__RESULTS_JSON__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("results").textContent);
const conditions = {clean:"原图", occlusion:"遮挡", blur:"模糊", noise:"噪声", background:"背景灰化", grayscale:"黑白", side:"侧脸", cartoon:"卡通"};
const labels = {cat:"猫", dog:"狗", other:"其他"};
const colors = {occlusion:"#9e462f", blur:"#22665b", noise:"#566a98", background:"#79612c"};
const strengths = {0:"原图", 1:"轻", 2:"中", 3:"重"};
const byId = id => document.getElementById(id);
const pct = value => value == null ? "无定义" : `${(100 * value).toFixed(1)}%`;
function signedPoints(value) {
  if (value == null) return "–";
  const points = (value * 100).toFixed(1);
  if (Number(points) === 0) return "0.0 个百分点";
  return `${value > 0 ? "+" : ""}${points} 个百分点`;
}
const selected = data.risk.find(row => row.selected) || data.risk[0];
const targetMet = data.validationCoverage >= .8;
const baseline = data.metrics.find(row => row.split === "test" && row.condition === "clean");
const samplePicker = byId("sample");
const conditionPicker = byId("condition");
const levelPicker = byId("level");
const threshold = byId("threshold");
const conditionText = (condition, level) => colors[condition] ? `${conditions[condition]} · ${strengths[level]}` : conditions[condition];

function options(element, values, enabled = true) {
  const previous = element.value;
  element.replaceChildren(...values.map(([value, label]) => new Option(label, value)));
  if (values.some(([value]) => String(value) === previous)) element.value = previous;
  element.disabled = !enabled || values.length === 1;
}

function activeSample() {
  return data.gallery[Number(samplePicker.value)];
}

function updateConditions() {
  const choices = [...new Set(activeSample().variants.map(item => item.condition))];
  options(conditionPicker, choices.map(value => [value, conditions[value]]));
  updateLevels();
}

function updateLevels() {
  const choices = activeSample().variants.filter(item => item.condition === conditionPicker.value);
  options(levelPicker, choices.map(item => [item.level, colors[item.condition] ? strengths[item.level] : "—"]));
  updatePhoto();
}

function updatePhoto() {
  const sample = activeSample();
  const current = sample.variants.find(item => item.condition === conditionPicker.value && item.level === Number(levelPicker.value));
  const before = sample.variants.find(item => item.condition === "clean");
  byId("comparison").dataset.paired = Boolean(before);
  byId("before-figure").hidden = !before;
  const value = Number(threshold.value) / 100;
  const accepted = ["cat", "dog"].includes(current.prediction) && current.confidence >= value;
  if (before) {
    byId("before-image").src = before.image;
    byId("before-label").textContent = `${conditions[before.condition]} · ${labels[before.prediction]} ${pct(before.confidence)}`;
  }
  byId("after-image").src = current.image;
  byId("after-label").textContent = conditionText(current.condition, current.level);
  byId("prediction").textContent = `基础预测 ${labels[current.prediction]}`;
  byId("truth").textContent = `实际标签 ${labels[sample.label]}`;
  byId("decision-status").textContent = accepted ? "接受" : "人工复核";
  byId("decision-status").dataset.accept = accepted;
  byId("imagenet").textContent = `ImageNet 首选 ${current.imagenetLabel} · ${pct(current.imagenetConfidence)}`;
  for (const node of document.querySelectorAll("[data-label]")) {
    const score = current.scores[node.dataset.label];
    node.querySelector(".score-track span").style.width = `${100 * score}%`;
    node.querySelector("output").textContent = pct(score);
  }
  byId("threshold-output").textContent = `${threshold.value}%`;
  const row = data.risk.find(item => Math.abs(item.threshold - value) < 1e-9);
  byId("coverage-at-threshold").textContent = row ? `测试覆盖率 ${pct(row.coverage)} · 接受后错误率 ${pct(row.risk)}` : "";
  byId("counts-at-threshold").textContent = row ? `接受 ${row.accepted} / ${row.total}，其中错判 ${row.errors}` : "";
}

function appendRows(id, rows) {
  const body = byId(id);
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }
}

function axes(canvas, xValues, xText, yMax, xAxisLabel) {
  const bounds = canvas.getBoundingClientRect();
  const density = window.devicePixelRatio || 1;
  const width = bounds.width;
  const height = bounds.height;
  canvas.width = Math.max(1, Math.round(width * density));
  canvas.height = Math.max(1, Math.round(height * density));
  const ctx = canvas.getContext("2d");
  ctx.scale(density, density);
  ctx.font = '11px "PingFang SC", sans-serif';
  const left = 41, right = width - 13, top = 10, bottom = height - 35;
  const x = value => left + (right - left) * value;
  const y = value => bottom - (bottom - top) * value / yMax;
  ctx.strokeStyle = "#dfdbcf";
  ctx.fillStyle = "#526362";
  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i += 1) {
    const value = i * yMax / 4;
    const py = y(value);
    ctx.beginPath();
    ctx.moveTo(left, py);
    ctx.lineTo(right, py);
    ctx.stroke();
    ctx.fillText(`${Math.round(value * 100)}%`, left - 7, py + 4);
  }
  ctx.textAlign = "center";
  xValues.forEach((value, index) => ctx.fillText(xText[index], x(value), height - 19));
  if (xAxisLabel) ctx.fillText(xAxisLabel, (left + right) / 2, height - 4);
  return {ctx, x, y};
}

function line(chart, points, color, highlighted) {
  const {ctx, x, y} = chart;
  if (!points.length) return;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  points.forEach(([horizontal, vertical], i) => {
    if (i === 0) ctx.moveTo(x(horizontal), y(vertical));
    else ctx.lineTo(x(horizontal), y(vertical));
  });
  ctx.stroke();
  for (const [horizontal, vertical] of points) {
    ctx.beginPath();
    ctx.arc(x(horizontal), y(vertical), 2.7, 0, Math.PI * 2);
    ctx.fill();
  }
  if (highlighted) {
    ctx.beginPath();
    ctx.arc(x(highlighted[0]), y(highlighted[1]), 6, 0, Math.PI * 2);
    ctx.fillStyle = "#fffcf5";
    ctx.fill();
    ctx.stroke();
  }
}

function draw() {
  const perturbation = axes(byId("perturbation-chart"), [0, 1/3, 2/3, 1], ["原图", "轻", "中", "重"], 1);
  for (const [condition, color] of Object.entries(colors)) {
    const points = data.metrics.filter(item => item.split === "test" && item.condition === condition).sort((a, b) => a.level - b.level);
    const original = baseline ? [[0, baseline.accuracy]] : [];
    line(perturbation, original.concat(points.map(item => [item.level / 3, item.accuracy])), color);
  }
  const points = data.risk.filter(item => item.risk != null);
  const maxRisk = Math.max(.2, Math.ceil(Math.max(0, ...points.map(item => item.risk)) * 5) / 5);
  const risk = axes(byId("risk-chart"), [0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"], maxRisk, "覆盖率");
  line(risk, points.map(item => [item.coverage, item.risk]), "#9e462f", selected.risk == null ? null : [selected.coverage, selected.risk]);
}

if (baseline) {
  byId("summary-count").textContent = baseline.count;
  byId("summary-accuracy").textContent = pct(baseline.accuracy);
}
byId("summary-threshold").textContent = pct(selected.threshold);
const thresholdName = targetMet ? "验证集选定阈值" : "验证未达标后的回退阈值";
byId("threshold-heading").textContent = thresholdName;
byId("validation-coverage").textContent = `验证覆盖 ${pct(data.validationCoverage)} · ${targetMet ? "达到" : "未达"} 80%`;
byId("risk-legend").textContent = selected.risk == null ? "正式阈值下没有接受结果" : `空心圆标记${thresholdName}`;
for (const [condition, color] of Object.entries(colors)) {
  const item = document.createElement("span");
  const key = document.createElement("i");
  key.style.color = color;
  item.append(key, conditions[condition]);
  byId("perturbation-legend").append(item);
}
appendRows("metrics-body", data.metrics.map(row => [
  conditionText(row.condition, row.level), `${row.correct} / ${row.count}`, pct(row.accuracy), pct(row.confidence), signedPoints(row.delta),
]));
if (data.cnn.length) {
  byId("cnn-section").hidden = false;
  appendRows("cnn-body", data.cnn.map(row => [row.version, row.perClass, row.epoch, `${row.correct} / ${row.count}`, pct(row.accuracy)]));
}
if (data.comparisons.length) {
  byId("comparison-section").hidden = false;
  appendRows("comparison-body", data.comparisons.map(row => [
    row.model, row.runs, pct(row.mean), (100 * row.sd).toFixed(1), pct(row.low), pct(row.high),
  ]));
}
options(samplePicker, data.gallery.map((sample, i) => [i, `${labels[sample.label]} · ${sample.id}${sample.split === "test" ? "" : ` · ${conditions[sample.split]}`}`]));
threshold.value = Math.round(selected.threshold * 100);
samplePicker.addEventListener("change", updateConditions);
conditionPicker.addEventListener("change", updateLevels);
levelPicker.addEventListener("change", updatePhoto);
threshold.addEventListener("input", updatePhoto);
updateConditions();
const initial = activeSample().variants.find(item => item.condition === "occlusion" && item.prediction !== activeSample().label);
if (initial) {
  conditionPicker.value = initial.condition;
  updateLevels();
  levelPicker.value = initial.level;
  updatePhoto();
}
new ResizeObserver(draw).observe(document.querySelector(".charts"));
</script>
</body>
</html>
'''


if __name__ == "__main__":
    main()
