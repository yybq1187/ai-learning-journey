"""训练一个小型、透明的 PyTorch 阶段一主题分类器。

这是学习实验，不是基准测试。字符 Bag-of-Words 模型让每个输入特征都可以检查，
训练循环也足够短，便于我在接触更大的语言模型之前逐步理解完整流程。
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "derived" / "topic_classification_splits.jsonl"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "topic_classifier.json"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "topic_classifier"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "topic_classifier"
UNK_TOKEN = "<UNK>"
SPLIT_NAMES = ("train", "validation", "test")


def load_split_records(path: Path) -> list[dict[str, Any]]:
    """读取生成后的划分文件，并在数据约定改变时尽早报错。"""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != 100 or {record.get("split") for record in records} != {"train", "validation", "test"}:
        raise ValueError("Expected the 100-record Stage 1 split file. Run split_tasks.py first.")
    return records


def tokenize(text: str) -> list[str]:
    """逐个保留中文字符，同时把连续英文、数字和下划线作为一个词块。"""
    return re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", text.lower())


def build_vocabulary(train_records: list[dict[str, Any]], minimum_frequency: int = 1) -> dict[str, int]:
    """只从训练题目建立词表，并过滤低频 token，防止验证集和测试集词汇泄漏。"""
    if minimum_frequency < 1:
        raise ValueError("minimum_character_frequency must be at least 1.")
    counter = Counter(token for record in train_records for token in tokenize(record["question"]))
    # Bag-of-Words 输入不需要补齐序列，因此这里只保留真正会使用的 UNK 特征。
    vocabulary = {UNK_TOKEN: 0}
    for token in sorted(token for token, count in counter.items() if count >= minimum_frequency):
        vocabulary[token] = len(vocabulary)
    return vocabulary


def vectorize(records: list[dict[str, Any]], vocabulary: dict[str, int], label_to_index: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """构造固定长度的计数向量；重复字符会贡献重复的特征计数。"""
    features = torch.zeros((len(records), len(vocabulary)), dtype=torch.float32)
    labels = torch.empty(len(records), dtype=torch.long)
    for row, record in enumerate(records):
        for token in tokenize(record["question"]):
            # 验证集和测试集会出现训练集中没见过的 token。把它们映射到同一个 UNK 特征，
            # 才能保持输入向量维度不变，同时不让测试集词汇泄漏进训练词表。
            features[row, vocabulary.get(token, vocabulary[UNK_TOKEN])] += 1
        labels[row] = label_to_index[record["topic"]]
    return features, labels


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """把每行最高 logit 对应的类别作为预测，并计算平均正确率。"""
    return float((logits.argmax(dim=1) == labels).float().mean().item())


def evaluate(model: nn.Module, features: torch.Tensor, labels: torch.Tensor, loss_function: nn.Module) -> tuple[float, float, torch.Tensor]:
    """在关闭梯度后评估，保证验证与测试过程不会更新模型。"""
    model.eval()
    with torch.no_grad():
        logits = model(features)
        return float(loss_function(logits, labels).item()), accuracy(logits, labels), logits


def save_figures(history: list[dict[str, float]], confusion: list[list[int]], labels: list[str], report_dir: Path) -> None:
    """保存学习曲线与测试集混淆矩阵，供报告和 notebook 复用。"""
    report_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    epochs = [item["epoch"] for item in history]
    train_losses = [item["train_loss"] for item in history]
    validation_losses = [item["validation_loss"] for item in history]
    axis.plot(epochs, train_losses, label="train loss")
    axis.plot(epochs, validation_losses, label="validation loss")
    axis.set_xlabel("epoch")
    axis.set_ylabel("cross-entropy loss")
    axis.set_title("Stage 1 learning curve")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(report_dir / "learning_curve.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis, label="task count")
    axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("predicted topic")
    axis.set_ylabel("true topic")
    axis.set_title("Stage 1 test confusion matrix")
    for row, values in enumerate(confusion):
        for column, value in enumerate(values):
            axis.text(column, row, str(value), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(report_dir / "test_confusion_matrix.png", dpi=160)
    plt.close(figure)


def train(records: list[dict[str, Any]], config: dict[str, Any], report_dir: Path, artifact_dir: Path) -> dict[str, Any]:
    """运行完整 CPU 实验并返回已经写入报告的汇总结果。"""
    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    by_split = {name: [record for record in records if record["split"] == name] for name in SPLIT_NAMES}
    labels = sorted({record["topic"] for record in records})
    label_to_index = {label: index for index, label in enumerate(labels)}
    minimum_frequency = int(config.get("minimum_character_frequency", 1))
    vocabulary = build_vocabulary(by_split["train"], minimum_frequency)
    train_x, train_y = vectorize(by_split["train"], vocabulary, label_to_index)
    validation_x, validation_y = vectorize(by_split["validation"], vocabulary, label_to_index)
    test_x, test_y = vectorize(by_split["test"], vocabulary, label_to_index)

    # 单层线性模型刻意保留最少结构，让我能直接看到特征、损失、梯度和优化器各自的作用。
    model = nn.Linear(len(vocabulary), len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    loss_function = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=int(config["batch_size"]), shuffle=True)
    best_state: dict[str, torch.Tensor] | None = None
    best_validation_accuracy = -1.0
    best_epoch = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        train_loss, train_accuracy, _ = evaluate(model, train_x, train_y, loss_function)
        validation_loss, validation_accuracy, _ = evaluate(model, validation_x, validation_y, loss_function)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "validation_loss": validation_loss, "validation_accuracy": validation_accuracy})
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch
            # 必须复制张量：后续 epoch 仍会修改模型参数，不能只保存一个会被继续改动的引用。
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    test_loss, test_accuracy, test_logits = evaluate(model, test_x, test_y, loss_function)
    probabilities = torch.softmax(test_logits, dim=1)
    predictions = probabilities.argmax(dim=1)
    confusion = [[0 for _ in labels] for _ in labels]
    prediction_rows: list[dict[str, Any]] = []
    for record, truth, prediction, probability in zip(by_split["test"], test_y.tolist(), predictions.tolist(), probabilities.tolist(), strict=True):
        confusion[truth][prediction] += 1
        prediction_rows.append({"id": record["id"], "question": record["question"], "true_topic": labels[truth],
                                "predicted_topic": labels[prediction], "confidence": round(float(probability[prediction]), 6),
                                "correct": truth == prediction, "template_family": record["template_family"]})

    report_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    # 本地权重便于重新载入，但会被 Git 忽略；公开报告保留了复现实验所需的配置和指标。
    checkpoint = {"model_state": best_state, "vocabulary": vocabulary, "labels": labels, "config": config}
    torch.save(checkpoint, artifact_dir / "best_model.pt")
    save_figures(history, confusion, labels, report_dir)
    summary = {"scope_note": "Small self-authored learning sample; results are not benchmark claims.", "config": config,
               "dataset_sizes": {name: len(items) for name, items in by_split.items()}, "vocabulary_size": len(vocabulary),
               "best_epoch": best_epoch, "best_validation_accuracy": best_validation_accuracy,
               "final_validation_accuracy": history[-1]["validation_accuracy"],
               "test_loss": test_loss, "test_accuracy": test_accuracy,
               "labels": labels, "confusion_matrix": confusion, "history": history, "predictions": prediction_rows}
    (report_dir / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    errors = [row for row in prediction_rows if not row["correct"]]
    error_text = ["# 阶段一主题分类误差分析", "", "这份记录只分析 20 条测试学习样例，不将结果解释为通用能力。", "",
                  f"- 最佳验证准确率：{best_validation_accuracy:.3f}（第 {best_epoch} 个 epoch）",
                  f"- 最后一个 epoch 的验证准确率：{history[-1]['validation_accuracy']:.3f}",
                  f"- 测试准确率：{test_accuracy:.3f}", f"- 错误数：{len(errors)}", ""]
    if errors:
        error_text.extend(["## 当前错误样例", "", "| ID | 题目 | 真实主题 | 预测主题 | 置信度 |", "| --- | --- | --- | --- | ---: |"])
        for row in errors:
            question = row["question"].replace("|", "\\|")
            error_text.append(f"| `{row['id']}` | {question} | `{row['true_topic']}` | `{row['predicted_topic']}` | {row['confidence']:.3f} |")
        family_notes = {
            "linear-eigenvalue": "特征值家族整体位于测试集，字符计数没有把“对角矩阵、特征值”等组合稳定归到线性代数。",
            "probability-coin": "硬币家族整体位于测试集，“枚、公平、正面”等新表述没有形成稳定的概率主题证据。",
        }
        error_text.extend(["", "## 我对当前错误的初步观察", ""])
        for family in sorted({row["template_family"] for row in errors}):
            note = family_notes.get(family, "这个测试家族在训练集中没有同家族样例，需要进一步检查哪些字符主导了预测。")
            count = sum(row["template_family"] == family for row in errors)
            error_text.append(f"- `{family}`（{count} 条）：{note}")
        error_text.extend(["", "这些只是由当前划分和预测现象得到的待验证解释。置信度都不高，也说明五类分数较接近；下一步需要检查特征权重或增加对照数据，而不能把初步观察当成确定因果。"])
    else:
        error_text.extend(["## 当前结果", "", "这一次固定划分中没有错误样例。由于样本来自有限模板，这不表示模型具有通用数学理解能力。"])
    (report_dir / "error_analysis.md").write_text("\n".join(error_text) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> int:
    """解析命令行参数，运行训练并输出最重要的验证与测试结果。"""
    parser = argparse.ArgumentParser(description="Train the Stage 1 PyTorch topic classifier on CPU.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--epochs", type=int, help="Optional smaller value for a quick smoke run.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["epochs"] = args.epochs
    summary = train(load_split_records(args.data), config, args.report_dir, args.artifact_dir)
    print(f"Completed CPU training: validation={summary['best_validation_accuracy']:.3f}, test={summary['test_accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
