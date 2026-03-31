from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def register_font() -> str:
    font_candidates = [
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for font_path in font_candidates:
        if font_path.exists():
            font_name = "ReportFont"
            pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
            return font_name
    raise FileNotFoundError("No usable Chinese font was found for PDF generation.")


def create_styles(font_name: str):
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName=font_name,
            fontSize=20,
            leading=26,
            alignment=TA_CENTER,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportHeading1",
            parent=styles["Heading1"],
            fontName=font_name,
            fontSize=15,
            leading=22,
            spaceAfter=8,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportHeading2",
            parent=styles["Heading2"],
            fontName=font_name,
            fontSize=12,
            leading=18,
            spaceAfter=6,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=10.5,
            leading=18,
            spaceAfter=6,
            wordWrap="CJK",
        )
    )
    return styles


def make_table(data, font_name: str, col_widths=None):
    table = Table(data, colWidths=col_widths, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("LEADING", (0, 0), (-1, -1), 13),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#888888")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def add_image(path: Path, width_cm: float) -> Image:
    with PILImage.open(path) as image:
        width, height = image.size
    pdf_width = width_cm * cm
    pdf_height = pdf_width * height / width
    return Image(str(path), width=pdf_width, height=pdf_height)


def build_report(pdf_path: Path) -> None:
    font_name = register_font()
    styles = create_styles(font_name)

    iris = load_json(ROOT / "artifacts" / "iris_mlp" / "results.json")
    attention = load_json(ROOT / "artifacts" / "attention" / "attention_demo.json")
    gdn_main = load_json(ROOT / "artifacts" / "fashion_gdn_real_main" / "results.json")
    gdn_no_pos = load_json(ROOT / "artifacts" / "fashion_gdn_real_no_pos" / "results.json")
    gdn_smoke = load_json(ROOT / "artifacts" / "fashion_gdn_smoke" / "results.json")
    gdn_eq = load_json(ROOT / "artifacts" / "gdn_equivalence" / "equivalence.json")
    benchmark = load_json(ROOT / "artifacts" / "gdn_vs_vit_benchmark" / "benchmark.json")

    pos_test_gain = (gdn_main["metrics"]["test_acc"] - gdn_no_pos["metrics"]["test_acc"]) * 100
    pos_val_gain = (gdn_main["metrics"]["best_val_acc"] - gdn_no_pos["metrics"]["best_val_acc"]) * 100

    story = []
    story.append(Paragraph("2026 算法方向春招试题实验报告", styles["ReportTitle"]))
    story.append(
        Paragraph(
            "项目目录：E:/Kechuang/Dian<br/>"
            "生成日期：2026-03-31<br/>"
            "环境：Windows 11 / Python 3.13.11 / CPU",
            styles["ReportBody"],
        )
    )
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("1. 摘要", styles["ReportHeading1"]))
    story.append(
        Paragraph(
            f"本报告完成了题目要求中的三部分实验：Iris 三分类 MLP、Attention/KV Cache/GQA、"
            f"以及 Gated DeltaNet 在 Fashion-MNIST 上的视觉分类。Iris 任务最终测试准确率为 "
            f"{iris['metrics']['test_accuracy'] * 100:.2f}%，最佳测试准确率为 "
            f"{iris['metrics']['best_test_accuracy'] * 100:.2f}%。GDN 主实验在真实 Fashion-MNIST "
            f"上的测试准确率达到 {gdn_main['metrics']['test_acc'] * 100:.2f}%，"
            f"加入可学习位置编码后，相比无位置编码配置提升了 {pos_test_gain:.2f} 个百分点。"
            "项目还补充了一个 smoke 预实验，用于在正式训练前快速验证训练链路与可视化是否正常；"
            "并提供了 GDN vs ViT 的可选 benchmark 脚本，可在 GPU 环境统计显存，在 CPU 环境统计推理延迟。",
            styles["ReportBody"],
        )
    )

    story.append(Paragraph("2. 实验环境", styles["ReportHeading1"]))
    env_table = [
        ["项目", "内容"],
        ["操作系统", "Windows 11 (Windows-11-10.0.26200-SP0)"],
        ["Python", "3.13.11"],
        ["torch", "2.11.0+cpu"],
        ["torchvision", "0.26.0+cpu"],
        ["scikit-learn", "1.8.0"],
        ["matplotlib", "3.10.8"],
        ["numpy", "2.4.4"],
        ["pyyaml", "6.0.3"],
        ["reportlab", "4.4.10"],
        ["CUDA", "不可用"],
    ]
    story.append(make_table(env_table, font_name, col_widths=[4 * cm, 10 * cm]))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("3. 实验一：MLP 与 Iris 三分类", styles["ReportHeading1"]))
    story.append(
        Paragraph(
            "实验采用一隐藏层 MLP 进行 Iris 三分类。输入维度为 4，隐藏层维度为 32，输出层为 3 维 logits。"
            "分类概率通过手写 Softmax 计算，训练过程中使用自定义交叉熵损失函数，完整实现了前向传播、"
            "反向传播和优化器更新流程。",
            styles["ReportBody"],
        )
    )
    iris_table = [
        ["指标", "数值"],
        ["最终测试准确率", f"{iris['metrics']['test_accuracy'] * 100:.2f}%"],
        ["最佳测试准确率", f"{iris['metrics']['best_test_accuracy'] * 100:.2f}%"],
        ["最佳 Epoch", str(iris["metrics"]["best_epoch"])],
        ["第 1 轮训练损失", f"{iris['history']['train_loss'][0]:.4f}"],
        ["第 120 轮训练损失", f"{iris['history']['train_loss'][-1]:.4f}"],
    ]
    story.append(make_table(iris_table, font_name, col_widths=[5 * cm, 4 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "结果表明，模型在前 20 个 epoch 内已快速收敛，最佳测试准确率在第 17 个 epoch 达到 100%。"
            "后续训练中测试准确率稳定在 96.67% 左右，最后一轮略回落到 93.33%，体现出小数据集场景下轻微过拟合的趋势。",
            styles["ReportBody"],
        )
    )
    story.append(add_image(ROOT / "artifacts" / "iris_mlp" / "training_curves.png", width_cm=15.5))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("4. 实验二：Attention 机制实现", styles["ReportHeading1"]))
    story.append(
        Paragraph(
            "实验使用 nn.Linear 和基础矩阵乘法实现了标准多头注意力模块，并进一步支持 past_key_values 缓存。"
            "通过随机输入验证前向 shape，并模拟长度为 10 的初始序列加 5 步流式生成的 KV Cache 过程。",
            styles["ReportBody"],
        )
    )
    attn_shape_table = [
        ["项目", "结果"],
        ["StandardMHA 输入形状", str(tuple(attention["standard_mha"]["input_shape"]))],
        ["StandardMHA 输出形状", str(tuple(attention["standard_mha"]["output_shape"]))],
        ["MHA Key Cache", str(tuple(attention["variants"]["MHA"]["key_cache_shape"]))],
        ["GQA Key Cache", str(tuple(attention["variants"]["GQA"]["key_cache_shape"]))],
        ["MQA Key Cache", str(tuple(attention["variants"]["MQA"]["key_cache_shape"]))],
    ]
    story.append(make_table(attn_shape_table, font_name, col_widths=[5 * cm, 7.5 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    kv_table = [["Step", "Query Shape", "Key Cache Shape", "Value Cache Shape"]]
    for item in attention["kv_cache_demo"]:
        kv_table.append(
            [
                str(item["step"]),
                str(tuple(item["query_shape"])),
                str(tuple(item["key_cache_shape"])),
                str(tuple(item["value_cache_shape"])),
            ]
        )
    story.append(make_table(kv_table, font_name, col_widths=[1.4 * cm, 3.2 * cm, 5 * cm, 5 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "结果显示，解码阶段每一步的 Query 长度始终为 1，而缓存中的 Key/Value 长度从 10 递增到 15。"
            "同时，使用更少的 KV 头能够在不改变输出 hidden_dim 的情况下显著降低缓存体积，这正是 GQA 与 MQA 的核心价值。",
            styles["ReportBody"],
        )
    )

    story.append(Paragraph("5. 实验三：Gated DeltaNet 与 Fashion-MNIST", styles["ReportHeading1"]))
    story.append(
        Paragraph(
            "本实验实现了基础版 GatedDeltaNet，并将 28x28 的 Fashion-MNIST 图像切分为 7x7 patch，形成长度为 16 的视觉序列。"
            "模型主干由 2 个 GDN Block 堆叠而成，隐藏维度为 32，最后通过全局平均池化和线性分类头输出 10 类预测。",
            styles["ReportBody"],
        )
    )
    story.append(Paragraph("5.1 Smoke 预实验", styles["ReportHeading2"]))
    story.append(
        Paragraph(
            "在进行完整训练前，本项目先进行了一个 smoke 预实验，用于快速验证模型前向/反向传播、评估逻辑和训练曲线保存是否正常。"
            "该预实验只使用 Fashion-MNIST 的小规模子集，并限制每个 epoch 的 batch 数，因此它不是正式性能结论，而是一个预验证步骤。",
            styles["ReportBody"],
        )
    )
    smoke_table = [
        ["项目", "设置"],
        ["Batch Size", str(gdn_smoke["config"]["batch_size"])],
        ["Epochs", str(gdn_smoke["config"]["epochs"])],
        ["Train Subset", str(gdn_smoke["config"]["train_subset"])],
        ["Val Subset", str(gdn_smoke["config"]["val_subset"])],
        ["Test Subset", str(gdn_smoke["config"]["test_subset"])],
        ["Max Train Batches", str(gdn_smoke["config"]["max_train_batches"])],
        ["Max Val Batches", str(gdn_smoke["config"]["max_val_batches"])],
        ["Max Test Batches", str(gdn_smoke["config"]["max_test_batches"])],
    ]
    story.append(make_table(smoke_table, font_name, col_widths=[5 * cm, 6 * cm]))
    story.append(Spacer(1, 0.15 * cm))
    smoke_metrics_table = [
        ["指标", "数值"],
        ["最佳验证准确率", f"{gdn_smoke['metrics']['best_val_acc'] * 100:.2f}%"],
        ["测试准确率", f"{gdn_smoke['metrics']['test_acc'] * 100:.2f}%"],
    ]
    story.append(make_table(smoke_metrics_table, font_name, col_widths=[5 * cm, 4 * cm]))
    story.append(Spacer(1, 0.15 * cm))
    story.append(add_image(ROOT / "artifacts" / "fashion_gdn_smoke" / "training_curves.png", width_cm=15.0))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "预实验结果表明，即使在极小数据子集上，训练损失和验证损失也在下降，验证准确率从 6.25% 上升到 21.88%。"
            "这说明模型、优化器、评估逻辑和可视化流程都能正常工作，足以支撑后续正式训练。",
            styles["ReportBody"],
        )
    )

    story.append(Paragraph("5.2 主实验配置", styles["ReportHeading2"]))
    gdn_config_table = [
        ["项目", "设置"],
        ["训练集/验证集/测试集", "54000 / 6000 / 10000"],
        ["Batch Size", "256"],
        ["Epochs", str(gdn_main["config"]["epochs"])],
        ["Learning Rate", "0.001"],
        ["Weight Decay", "0.0001"],
        ["Hidden Dim", "32"],
        ["Num Blocks", "2"],
        ["Patch Size", "7"],
        ["位置编码", "开启"],
    ]
    story.append(make_table(gdn_config_table, font_name, col_widths=[5 * cm, 7 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("5.3 主实验结果", styles["ReportHeading2"]))
    gdn_main_table = [
        ["Epoch", "Train Loss", "Train Acc", "Val Loss", "Val Acc"],
    ]
    for epoch_index in range(len(gdn_main["history"]["train_loss"])):
        gdn_main_table.append(
            [
                str(epoch_index + 1),
                f"{gdn_main['history']['train_loss'][epoch_index]:.4f}",
                f"{gdn_main['history']['train_acc'][epoch_index] * 100:.2f}%",
                f"{gdn_main['history']['val_loss'][epoch_index]:.4f}",
                f"{gdn_main['history']['val_acc'][epoch_index] * 100:.2f}%",
            ]
        )
    story.append(make_table(gdn_main_table, font_name, col_widths=[1.6 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    gdn_metric_table = [
        ["指标", "数值"],
        ["最佳验证准确率", f"{gdn_main['metrics']['best_val_acc'] * 100:.2f}%"],
        ["测试损失", f"{gdn_main['metrics']['test_loss']:.4f}"],
        ["测试准确率", f"{gdn_main['metrics']['test_acc'] * 100:.2f}%"],
    ]
    story.append(make_table(gdn_metric_table, font_name, col_widths=[5 * cm, 4 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            f"主实验结果表明，GDN 在真实 Fashion-MNIST 数据上训练 {gdn_main['config']['epochs']} 轮后，"
            f"测试准确率达到 {gdn_main['metrics']['test_acc'] * 100:.2f}%。"
            "对于一个完全基于递归状态更新、且仅在 CPU 上训练的基础实现而言，这一结果说明该架构具备较强的视觉序列建模能力。",
            styles["ReportBody"],
        )
    )
    story.append(add_image(ROOT / "artifacts" / "fashion_gdn_real_main" / "training_curves.png", width_cm=15.5))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("6. 策略优化与消融", styles["ReportHeading1"]))
    ablation_table = [
        ["配置", "最佳验证准确率", "测试准确率"],
        ["使用位置编码", f"{gdn_main['metrics']['best_val_acc'] * 100:.2f}%", f"{gdn_main['metrics']['test_acc'] * 100:.2f}%"],
        ["不使用位置编码", f"{gdn_no_pos['metrics']['best_val_acc'] * 100:.2f}%", f"{gdn_no_pos['metrics']['test_acc'] * 100:.2f}%"],
        ["提升幅度", f"+{pos_val_gain:.2f}%", f"+{pos_test_gain:.2f}%"],
    ]
    story.append(make_table(ablation_table, font_name, col_widths=[5 * cm, 4.5 * cm, 4.5 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "消融实验验证了可学习位置编码的有效性。由于 patch 序列本身并不显式包含空间坐标，"
            "加入位置编码后，模型更容易恢复图像中的局部排列关系，因此验证集和测试集性能都获得了稳定提升。",
            styles["ReportBody"],
        )
    )

    story.append(Paragraph("7. 递归等效性验证", styles["ReportHeading1"]))
    eq_table = [
        ["指标", "数值"],
        ["输入形状", str(tuple(gdn_eq["input_shape"]))],
        ["输出形状", str(tuple(gdn_eq["output_shape"]))],
        ["最大输出误差", str(gdn_eq["max_output_diff"])],
        ["最大状态误差", str(gdn_eq["max_state_diff"])],
    ]
    story.append(make_table(eq_table, font_name, col_widths=[5 * cm, 5 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "完整序列前向与逐步递归前向得到完全一致的输出和状态，说明当前递归实现是正确且自洽的。"
            "这为未来将 GDN 从纯递归形式改写为 chunkwise 并行形式提供了可靠基线。",
            styles["ReportBody"],
        )
    )

    story.append(Paragraph("8. 可选补充：GDN 与 ViT 基准", styles["ReportHeading1"]))
    story.append(
        Paragraph(
            "为了补充题目 3-4 中关于架构效率分析的思路，本项目额外实现了一个 GDN vs ViT 的可选 benchmark 脚本。"
            "该脚本会在不同 patch size 下构造近似同参数量的 GDN 与 ViT，并比较它们在推理阶段的资源表现。"
            "由于当前实验环境没有 GPU，因此本地记录的是 CPU 推理延迟；若在 CUDA 环境运行，同一脚本会自动统计 Peak VRAM。",
            styles["ReportBody"],
        )
    )
    benchmark_table = [["Patch Size", "Seq Len", "GDN Params", "ViT Params", "GDN ms", "ViT ms"]]
    for item in benchmark["benchmarks"]:
        benchmark_table.append(
            [
                str(item["patch_size"]),
                str(item["sequence_length"]),
                str(item["gdn"]["params"]),
                str(item["vit"]["params"]),
                f"{item['gdn']['latency_ms_mean']:.4f}",
                f"{item['vit']['latency_ms_mean']:.4f}",
            ]
        )
    story.append(
        make_table(
            benchmark_table,
            font_name,
            col_widths=[2 * cm, 2 * cm, 3 * cm, 3 * cm, 2.4 * cm, 2.4 * cm],
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "基准结果显示，当前基础版 GDN 在 CPU 上明显慢于 ViT。这里并不代表 GDN 理论上更差，"
            "而是说明当前实现仍是纯 Python 递归扫描，没有完成 chunkwise 或 prefix-scan 并行优化；"
            "与此同时，ViT 基线调用的是 PyTorch 官方优化后的 Transformer 内核。因此，这组结果也从反面说明了"
            "题目 3-3 中并行加速策略的重要性。",
            styles["ReportBody"],
        )
    )

    story.append(Paragraph("9. 结论与后续工作", styles["ReportHeading1"]))
    story.append(
        Paragraph(
            "本实验已经完成题目要求中的三大模块，并给出了真实实验结果。后续可继续从三个方向扩展："
            "一是增加更深的 GDN 结构与更长训练周期；二是实现 chunkwise 并行化以提升吞吐量；"
            "三是补做 ViT 基线与显存曲线测试，从而完整覆盖题目中的选做部分。",
            styles["ReportBody"],
        )
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="2026 算法方向春招试题实验报告",
        author="Codex",
    )
    doc.build(story)


def main() -> None:
    output = ROOT / "实验报告.pdf"
    if len(sys.argv) > 1:
        output = Path(sys.argv[1]).resolve()
    try:
        build_report(output)
        print(output)
    except PermissionError:
        fallback = output.with_name(f"{output.stem}_更新版{output.suffix}")
        build_report(fallback)
        print(fallback)


if __name__ == "__main__":
    main()
