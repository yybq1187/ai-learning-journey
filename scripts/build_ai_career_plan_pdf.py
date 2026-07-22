from pathlib import Path
from datetime import date

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, KeepTogether, Flowable, ListFlowable, ListItem,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pdf"
OUT_FILE = OUT_DIR / "2027_math_postgraduate_ai_career_action_plan.pdf"


# Microsoft YaHei is present in standard Chinese Windows installations.  The font
# is embedded in the PDF so that it remains readable on another computer.
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
pdfmetrics.registerFont(TTFont("YaHei", FONT_REGULAR, subfontIndex=0))
pdfmetrics.registerFont(TTFont("YaHeiBold", FONT_BOLD, subfontIndex=0))

NAVY = HexColor("#102A43")
BLUE = HexColor("#1976D2")
TEAL = HexColor("#00897B")
ORANGE = HexColor("#EF6C00")
RED = HexColor("#C62828")
INK = HexColor("#243B53")
MUTED = HexColor("#627D98")
PALE_BLUE = HexColor("#EAF3FF")
PALE_TEAL = HexColor("#E6F5F2")
PALE_ORANGE = HexColor("#FFF3E6")
RULE = HexColor("#D9E2EC")
WHITE = colors.white


def para(text, style):
    """Create a ReportLab paragraph, accepting plain text with lightweight tags."""
    return Paragraph(text, style)


class AccentRule(Flowable):
    def __init__(self, width=48 * mm, height=2.1 * mm, color=BLUE):
        super().__init__()
        self.width = width
        self.height = height
        self.color = color

    def wrap(self, avail_width, avail_height):
        return self.width, self.height

    def draw(self):
        self.canv.setFillColor(self.color)
        self.canv.roundRect(0, 0, self.width, self.height, self.height / 2, fill=1, stroke=0)


def dot_list(items, styles, color=BLUE, level=0):
    result = []
    for item in items:
        result.append(ListItem(para(item, styles["body"]), leftIndent=5 * mm))
    return ListFlowable(
        result,
        bulletType="bullet",
        start="circle",
        leftIndent=(6 + level * 4) * mm,
        bulletFontName="YaHei",
        bulletFontSize=7.5,
        bulletColor=color,
        spaceBefore=1.5 * mm,
        spaceAfter=2.5 * mm,
    )


def card(title, body, title_style, body_style, background=PALE_BLUE, accent=BLUE):
    t = Table(
        [[para(title, title_style)], [para(body, body_style)]],
        colWidths=[166 * mm],
        hAlign="LEFT",
    )
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), background),
        ("LINEBEFORE", (0, 0), (0, -1), 1.8 * mm, accent),
        ("BOX", (0, 0), (-1, -1), 0.3, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 5 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5 * mm),
        ("TOPPADDING", (0, 0), (-1, 0), 3 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3 * mm),
    ]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.35)
    canvas.line(18 * mm, 12.5 * mm, width - 18 * mm, 12.5 * mm)
    canvas.setFont("YaHei", 7.3)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 8.1 * mm, "2027 届数学研究生转向 AI：项目驱动行动手册")
    canvas.drawRightString(width - 18 * mm, 8.1 * mm, f"第 {doc.page} 页")
    canvas.restoreState()


def build():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    styles_base = getSampleStyleSheet()
    styles = {
        "cover_kicker": ParagraphStyle(
            "cover_kicker", parent=styles_base["Normal"], fontName="YaHeiBold", fontSize=10,
            leading=14, textColor=TEAL, alignment=TA_CENTER, spaceAfter=5 * mm,
        ),
        "cover_title": ParagraphStyle(
            "cover_title", parent=styles_base["Title"], fontName="YaHeiBold", fontSize=26,
            leading=36, textColor=NAVY, alignment=TA_CENTER, spaceAfter=5 * mm,
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle", parent=styles_base["Normal"], fontName="YaHei", fontSize=12,
            leading=20, textColor=INK, alignment=TA_CENTER, spaceAfter=8 * mm,
        ),
        "cover_meta": ParagraphStyle(
            "cover_meta", parent=styles_base["Normal"], fontName="YaHei", fontSize=8.8,
            leading=14, textColor=MUTED, alignment=TA_CENTER,
        ),
        "h1": ParagraphStyle(
            "h1", parent=styles_base["Heading1"], fontName="YaHeiBold", fontSize=17,
            leading=25, textColor=NAVY, spaceBefore=1 * mm, spaceAfter=4 * mm,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "h2", parent=styles_base["Heading2"], fontName="YaHeiBold", fontSize=12.5,
            leading=19, textColor=BLUE, spaceBefore=5.5 * mm, spaceAfter=2.5 * mm,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "h3", parent=styles_base["Heading3"], fontName="YaHeiBold", fontSize=10.5,
            leading=16, textColor=INK, spaceBefore=3.5 * mm, spaceAfter=1.5 * mm,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body", parent=styles_base["BodyText"], fontName="YaHei", fontSize=9.1,
            leading=15.3, textColor=INK, spaceAfter=2.1 * mm,
        ),
        "small": ParagraphStyle(
            "small", parent=styles_base["Normal"], fontName="YaHei", fontSize=7.7,
            leading=12.2, textColor=MUTED,
        ),
        "card_title": ParagraphStyle(
            "card_title", parent=styles_base["Normal"], fontName="YaHeiBold", fontSize=10.1,
            leading=15, textColor=NAVY,
        ),
        "card_body": ParagraphStyle(
            "card_body", parent=styles_base["Normal"], fontName="YaHei", fontSize=8.8,
            leading=14, textColor=INK,
        ),
        "table_head": ParagraphStyle(
            "table_head", parent=styles_base["Normal"], fontName="YaHeiBold", fontSize=8.1,
            leading=11.5, textColor=WHITE,
        ),
        "table_cell": ParagraphStyle(
            "table_cell", parent=styles_base["Normal"], fontName="YaHei", fontSize=7.75,
            leading=11.3, textColor=INK,
        ),
        "table_cell_bold": ParagraphStyle(
            "table_cell_bold", parent=styles_base["Normal"], fontName="YaHeiBold", fontSize=7.8,
            leading=11.3, textColor=INK,
        ),
        "quote": ParagraphStyle(
            "quote", parent=styles_base["Normal"], fontName="YaHeiBold", fontSize=10.2,
            leading=17, textColor=NAVY, alignment=TA_LEFT,
        ),
        "link": ParagraphStyle(
            "link", parent=styles_base["Normal"], fontName="YaHei", fontSize=8.2,
            leading=13.3, textColor=INK,
        ),
    }

    page_width, page_height = A4
    doc = BaseDocTemplate(
        str(OUT_FILE), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=17 * mm, bottomMargin=18 * mm,
        title="2027届数学研究生转向AI：项目驱动行动手册",
        author="Codex",
        subject="项目、课程与求职作品集路线",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=footer)])
    story = []

    # Cover
    story += [Spacer(1, 27 * mm)]
    story += [para("面向 2027 届数学研究生", styles["cover_kicker"])]
    story += [para("从数学背景到 AI 求职竞争力", styles["cover_title"])]
    story += [para("一份以项目、评测与可验证作品集为核心的 12 个月行动手册", styles["cover_subtitle"])]
    story += [AccentRule(width=62 * mm, height=2.2 * mm, color=TEAL), Spacer(1, 10 * mm)]
    story += [card(
        "先给结论：可以，而且现在开始正合适。",
        "你的数学训练不是劣势。它在建模、概率统计、优化、严谨验证和抽象表达上有天然优势。真正需要补齐的是：Python 与工程化交付、模型应用能力、评测意识，以及把结果讲清楚的作品集能力。建议主线选择 <b>大模型应用与评测工程</b>，用一个与数学优势高度相关的项目逐层证明这些能力。",
        styles["card_title"], styles["card_body"], background=PALE_TEAL, accent=TEAL,
    )]
    story += [Spacer(1, 16 * mm)]
    story += [para("文档版本：2026 年 7 月 22 日 | 适用周期：现在至 2027 年春招", styles["cover_meta"])]
    story += [para("定位：行动方案，不是泛泛学习清单。每一阶段都要留下可公开、可演示、可在简历中量化的成果。", styles["cover_meta"])]
    story += [PageBreak()]

    # Executive summary
    story += [para("01 你的最佳起点：先选主线，再补能力", styles["h1"]), AccentRule(), Spacer(1, 2 * mm)]
    story += [para("如果你的目标是 2027 年进入 AI 相关岗位，最稳妥的路径不是直接和算法博士竞争“训练基础模型”，而是把数学优势转成企业能看见的交付能力：<b>评测、可靠性、检索增强生成（RAG）、智能体工作流、数据分析与产品化</b>。", styles["body"])]
    story += [card(
        "推荐主线：中文数学推理评测平台 + 可验证学习助手",
        "这是一个很适合数学研究生的作品集主项目：你既做数据集与实验设计，又做多模型评测和误差分析，最后把高质量能力封装为面向真实用户的学习工具。它比“套壳聊天机器人”更能显示你的差异化。",
        styles["card_title"], styles["card_body"], PALE_BLUE, BLUE), Spacer(1, 4 * mm)]

    direction_data = [
        [para("方向", styles["table_head"]), para("适合度", styles["table_head"]), para("你能借力的数学能力", styles["table_head"]), para("建议", styles["table_head"])],
        [para("大模型应用 / 评测工程", styles["table_cell_bold"]), para("最高", styles["table_cell"]), para("实验设计、统计比较、错误分类、严谨验证", styles["table_cell"]), para("作为求职主线", styles["table_cell_bold"])],
        [para("AI for Science / 优化与科学计算", styles["table_cell_bold"]), para("高", styles["table_cell"]), para("数值计算、优化、建模、科研背景", styles["table_cell"]), para("作为第二作品或科研延伸", styles["table_cell"])],
        [para("算法 / 模型研究工程", styles["table_cell_bold"]), para("中", styles["table_cell"]), para("理论基础、论文阅读", styles["table_cell"]), para("可冲刺，不宜只押这一条", styles["table_cell"])],
        [para("AI 解决方案 / 技术产品", styles["table_cell_bold"]), para("中高", styles["table_cell"]), para("抽象、结构化表达、沟通", styles["table_cell"]), para("适合表达和业务理解较强者", styles["table_cell"])],
    ]
    direction_table = Table(direction_data, colWidths=[35 * mm, 17 * mm, 64 * mm, 50 * mm], repeatRows=1)
    direction_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("BACKGROUND", (0, 1), (-1, -1), WHITE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6 * mm),
    ]))
    story += [direction_table, Spacer(1, 4 * mm)]
    story += [para("为什么是这条主线？", styles["h2"])]
    story += [dot_list([
        "AI 岗位越来越需要能把“模型看起来很聪明”变成“有指标、有日志、有失败样本、有改进闭环”的人。评测工程恰好连接了算法、数据、后端与产品。",
        "数学题和证明任务天然适合做精确核验、符号计算、规则评分与人工抽检，能让你的项目有可靠的实验结论，而不是只有漂亮界面。",
        "从简单可组合的工作流开始，再加 RAG 或 Agent，比一开始堆多智能体更接近真正可交付的项目方法。",
    ], styles, color=TEAL)]
    story += [para("一年后的目标画像", styles["h2"])]
    story += [card(
        "不是“我学过 LangChain”，而是“我做过可复现的 AI 系统”。",
        "你能够展示一个 GitHub 仓库、一个在线或本地 Demo、一次 3 至 5 分钟演示视频、一个可读的评测报告、若干真实用户反馈，以及一页写清楚指标、成本、失败案例和改进过程的项目说明。",
        styles["card_title"], styles["card_body"], PALE_ORANGE, ORANGE)]
    story += [PageBreak()]

    # roadmap
    story += [para("02 12 个月推进顺序：每月都产出可见成果", styles["h1"]), AccentRule(color=TEAL), Spacer(1, 2 * mm)]
    story += [para("按“基础 - 最小项目 - 评测 - 产品化 - 求职包装”的顺序走。不要先把所有课程学完；每学一个模块，就把它接到项目中。下面将“月”理解为连续 4 周，可按你的毕业安排平移。", styles["body"])]

    roadmap_data = [
        [para("阶段", styles["table_head"]), para("时间", styles["table_head"]), para("学习与实现重点", styles["table_head"]), para("阶段性可交付物", styles["table_head"])],
        [para("A. 工程基础", styles["table_cell_bold"]), para("第 1 - 2 月", styles["table_cell"]), para("Python、Git、虚拟环境、NumPy/Pandas、SQL、PyTorch 基础；复现一个小型训练实验。", styles["table_cell"]), para("GitHub 主页；2 个可运行 notebook；1 篇复现笔记。", styles["table_cell"])] ,
        [para("B. LLM 应用 MVP", styles["table_cell_bold"]), para("第 3 - 4 月", styles["table_cell"]), para("Prompt、结构化输出、RAG、FastAPI / Streamlit；做一个可问答的数学知识库。", styles["table_cell"]), para("可演示 MVP；README；部署或录屏。", styles["table_cell"])] ,
        [para("C. 评测与数据", styles["table_cell_bold"]), para("第 5 - 6 月", styles["table_cell"]), para("构造题目集；多模型批量评测；SymPy / 规则 / rubric 混合评分；统计与误差分类。", styles["table_cell"]), para("数据集 v1；评测脚本；实验报告 v1。", styles["table_cell"])] ,
        [para("D. 可靠 Agent", styles["table_cell_bold"]), para("第 7 - 8 月", styles["table_cell"]), para("工具调用、工作流状态、失败重试、引用与人工复核；只在需要处引入 Agent。", styles["table_cell"]), para("学习助手 v2；评测回归集；失败案例库。", styles["table_cell"])] ,
        [para("E. 用户验证", styles["table_cell_bold"]), para("第 9 - 10 月", styles["table_cell"]), para("邀请 5 - 15 位同学试用；记录任务完成率、满意度、典型问题与成本。", styles["table_cell"]), para("用户反馈表；迭代日志；项目 demo 视频。", styles["table_cell"])] ,
        [para("F. 求职冲刺", styles["table_cell_bold"]), para("第 11 - 12 月", styles["table_cell"]), para("完善简历与项目讲解；刷 Python / SQL / LLM 面试题；投递并用面试反馈迭代作品集。", styles["table_cell"]), para("中英文简历；项目讲稿；面试题库与投递表。", styles["table_cell"])] ,
    ]
    rt = Table(roadmap_data, colWidths=[26 * mm, 24 * mm, 76 * mm, 40 * mm], repeatRows=1)
    rt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.2 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.2 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3 * mm),
    ]))
    story += [rt]
    story += [para("每周最小节奏（建议 8 - 12 小时）", styles["h2"])]
    weekly = [
        [para("2 小时", styles["table_cell_bold"]), para("课程或文档：只学本周项目会用到的知识。", styles["table_cell"])],
        [para("4 - 6 小时", styles["table_cell_bold"]), para("编码：完成一个可运行的垂直切片，而不是“看完再做”。", styles["table_cell"])],
        [para("1 小时", styles["table_cell_bold"]), para("记录：提交代码、写本周日志、列出一个失败样本和下周假设。", styles["table_cell"])],
        [para("1 - 3 小时", styles["table_cell_bold"]), para("展示：README 截图、短视频、请同学试用，获得外部反馈。", styles["table_cell"])],
    ]
    wt = Table(weekly, colWidths=[30 * mm, 136 * mm])
    wt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), PALE_TEAL),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6 * mm),
    ]))
    story += [wt]
    story += [PageBreak()]

    # Core project
    story += [para("03 主项目蓝图：中文数学推理评测平台 + 学习助手", styles["h1"]), AccentRule(color=ORANGE), Spacer(1, 2 * mm)]
    story += [para("项目名称可以暂定为 <b>MathBench-CN</b>。它不是让模型“再做一道题”这么简单，而是回答：<b>不同模型在中文数学任务上哪里可靠、哪里会错、如何把可靠部分做成学习工具？</b>", styles["body"])]
    story += [para("项目的四层结构", styles["h2"])]
    layers = [
        [para("01 数据", styles["table_head"]), para("02 评测", styles["table_head"]), para("03 分析", styles["table_head"]), para("04 产品", styles["table_head"])],
        [para("50 - 300 道经过标注的题目。覆盖计算、证明、概率统计、线性代数、优化等。每题有难度、知识点、标准答案或评分 rubric。", styles["table_cell"]),
         para("统一调用接口，记录模型、版本、提示词、温度、token、耗时、输出和原始响应。", styles["table_cell"]),
         para("规则核验 + SymPy + LLM 裁判 + 人工抽检。输出准确率、成本、稳定性与错误类型。", styles["table_cell"]),
         para("对学生提供“分步提示、错误定位、引用依据、无法确认时转人工”的学习辅助界面。", styles["table_cell"])],
    ]
    lt = Table(layers, colWidths=[41.5 * mm] * 4)
    lt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("BACKGROUND", (0, 1), (-1, -1), PALE_BLUE),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5 * mm),
    ]))
    story += [lt]
    story += [para("MVP：前 6 周只做这 6 件事", styles["h2"])]
    story += [dot_list([
        "确定一个很窄的切口，例如“本科概率统计简答题”或“高等代数证明题”，不要一开始覆盖所有数学。",
        "手工创建 50 道题：来源、难度、知识点、答案、评分要点、是否可以精确验证。确认版权与引用边界，不直接把受限题库公开。",
        "实现一条 batch_eval.py：读取 JSONL，调用 2 至 3 个模型，记录完整实验元数据并把结果写回 JSONL 或 SQLite。",
        "实现 2 种评分：一个精确规则 / SymPy 验证器，加一个 rubric 评分器；每周人工抽查 20 条，记录评分器分歧。",
        "输出一份最小报告：模型 A/B/C 的正确率、平均成本、平均耗时、置信区间或至少样本量说明。",
        "做一个极简 Streamlit 页面：展示题目、模型答案、验证结果、错误类别和改进建议。",
    ], styles, color=ORANGE)]
    story += [para("建议的仓库结构", styles["h2"])]
    repo = """mathbench-cn/<br/>
&nbsp;&nbsp;data/&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# JSONL、标注规范、数据说明<br/>
&nbsp;&nbsp;src/&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# 调用、评分、统计、服务代码<br/>
&nbsp;&nbsp;configs/&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# 模型与提示词版本<br/>
&nbsp;&nbsp;reports/&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# 可复现实验报告<br/>
&nbsp;&nbsp;app/&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# Streamlit 或 FastAPI 前端<br/>
&nbsp;&nbsp;tests/&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# 验证器与回归样例<br/>
&nbsp;&nbsp;README.md&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# 一页说清问题、结果、复现方式<br/>
&nbsp;&nbsp;demo.mp4&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# 3 - 5 分钟演示"""
    code_style = ParagraphStyle("code", parent=styles["body"], fontName="YaHei", fontSize=8.2, leading=13.2, textColor=INK, backColor=HexColor("#F7FAFC"), borderColor=RULE, borderWidth=0.35, borderPadding=4 * mm)
    story += [para(repo, code_style)]
    story += [para("必须记录的实验字段", styles["h2"])]
    story += [card(
        "让项目从“调用 API”升级为“可复现工程”的关键",
        "任务 ID、数据版本、模型名称与日期、提示词版本、推理参数、输入与输出 token、耗时、成本、自动评分、人工评分、错误类型、是否进入回归测试集。没有这些字段，后续的结论很难被相信，也难以解释“为什么上周能答对、这周不行”。",
        styles["card_title"], styles["card_body"], PALE_ORANGE, ORANGE)]
    story += [PageBreak()]

    # skills roadmap
    story += [para("04 技能地图：先能交付，再逐步加深理论", styles["h1"]), AccentRule(), Spacer(1, 2 * mm)]
    story += [para("把学习拆成四个层次。每一层的“通过标准”不是看完课程，而是留下一个可运行、可解释的小产物。", styles["body"])]
    skills_data = [
        [para("层次", styles["table_head"]), para("需要掌握", styles["table_head"]), para("通过标准", styles["table_head"]), para("对主项目的作用", styles["table_head"])],
        [para("工程底座", styles["table_cell_bold"]), para("Python、Git、Linux 基础、venv / uv、HTTP、JSON、SQLite、pytest", styles["table_cell"]), para("能把项目 clone、安装、测试、运行，并用 README 让别人复现。", styles["table_cell"]), para("保证项目不只在你的电脑上可用。", styles["table_cell"])],
        [para("数据与建模", styles["table_cell_bold"]), para("NumPy、Pandas、可视化、SQL、统计推断；PyTorch 基础", styles["table_cell"]), para("对评测结果做分组、置信分析、异常定位；复现一个训练实验。", styles["table_cell"]), para("让结论有数据依据。", styles["table_cell"])],
        [para("LLM 应用", styles["table_cell_bold"]), para("Prompt、结构化输出、embedding、RAG、工具调用、FastAPI / Streamlit", styles["table_cell"]), para("完成一个带来源或可验证结果的问答系统。", styles["table_cell"]), para("构建 MVP 与交互闭环。", styles["table_cell"])],
        [para("评测与可靠性", styles["table_cell_bold"]), para("benchmark、rubric、错误分类、回归测试、观测与成本控制", styles["table_cell"]), para("能发现模型改版后的退化，并解释退化发生在哪类题。", styles["table_cell"]), para("形成你的核心差异化。", styles["table_cell"])],
    ]
    st = Table(skills_data, colWidths=[25 * mm, 51 * mm, 51 * mm, 39 * mm], repeatRows=1)
    st.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.35 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.35 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3 * mm),
    ]))
    story += [st]
    story += [para("第一个月的可执行清单", styles["h2"])]
    story += [dot_list([
        "第 1 周：安装 Python、VS Code、Git；用 GitHub 建仓库；完成一个 CSV 数据清洗与图表 notebook。",
        "第 2 周：学会 requests / JSON / 环境变量；写一个模型 API 调用脚本，保存每次请求和返回。",
        "第 3 周：学习 pytest 与 SQLite；给调用脚本增加异常处理、重试与日志表。",
        "第 4 周：用 PyTorch 复现一个最小分类实验，写 800 字实验记录：数据、指标、失败原因、下一步。",
    ], styles, color=TEAL)]
    story += [para("数学背景如何变成面试语言", styles["h2"])]
    mapping_data = [
        [para("数学训练", styles["table_head"]), para("AI 项目中的翻译", styles["table_head"]), para("可在面试中这样说", styles["table_head"])],
        [para("严谨证明与推理", styles["table_cell_bold"]), para("定义评分标准、检验结论、构造反例", styles["table_cell"]), para("“我把主观的好坏拆成可核验条件和 rubric，并用抽检校准评分误差。”", styles["table_cell"])],
        [para("概率统计", styles["table_cell_bold"]), para("A/B 比较、抽样、人审一致性、置信解释", styles["table_cell"]), para("“我不只报准确率，也按题型、难度和成本分组，避免小样本结论。”", styles["table_cell"])],
        [para("优化与数值计算", styles["table_cell_bold"]), para("检索参数、提示词、成本-效果权衡", styles["table_cell"]), para("“我把效果、延迟和成本视为联合目标，按业务场景选择折中。”", styles["table_cell"])],
    ]
    mt = Table(mapping_data, colWidths=[35 * mm, 61 * mm, 70 * mm], repeatRows=1)
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5 * mm),
    ]))
    story += [mt, PageBreak()]

    # Resources
    story += [para("05 可跟学的中文课程：按阶段选，不要全部刷完", styles["h1"]), AccentRule(color=TEAL), Spacer(1, 2 * mm)]
    story += [para("下面优先给出可访问的中文视频资源，另配两份开源教材。B 站课程会更新或下架，开始前请先确认其目录、配套代码和发布日期；你只需要按当前阶段挑一门完成即可。", styles["body"])]
    course_data = [
        [para("阶段", styles["table_head"]), para("课程 / 资源", styles["table_head"]), para("适合完成什么", styles["table_head"]), para("使用方式", styles["table_head"])],
        [para("深度学习基础", styles["table_cell_bold"]), para('<link href="https://www.bilibili.com/video/BV1if4y147hS">跟李沐学 AI：动手学深度学习 v2</link><br/>配套教材：<link href="https://d2l.ai/zh/">d2l.ai/zh</link>', styles["table_cell"]), para("建立 PyTorch、训练循环、数据处理和实验记录的基本功。", styles["table_cell"]), para("选与当前项目相关章节，复现 1 个小实验，不必从头刷完。", styles["table_cell"])],
        [para("RAG 与应用", styles["table_cell_bold"]), para('<link href="https://www.bilibili.com/video/BV1yjz5BLEoY">黑马程序员：大模型 RAG 与 Agent 智能体项目实战</link>', styles["table_cell"]), para("理解 Prompt、RAG、向量检索和应用项目结构。", styles["table_cell"]), para("第 3 - 4 月跟做一个章节，然后改造成数学知识库。", styles["table_cell"])],
        [para("工作流与 Agent", styles["table_cell_bold"]), para('<link href="https://www.bilibili.com/video/BV1rv7A6oEeP">尚硅谷：2026 版 LangChain 教程，Agent 与 RAG 项目实战</link>', styles["table_cell"]), para("理解工具调用、工作流、状态与 Agent 的边界。", styles["table_cell"]), para("第 7 - 8 月按需学习；先定义成功标准，再加 Agent。", styles["table_cell"])],
        [para("评测意识", styles["table_cell_bold"]), para('<link href="https://www.bilibili.com/video/BV1fhVm6eEac">一小时从 0 到精通 AI 大模型评测</link><br/><link href="https://www.bilibili.com/video/BV1QwdQBMEBr">大模型 Agent 项目落地评测标准</link>', styles["table_cell"]), para("建立质量、效率、成本、业务价值与数据闭环的评测视角。", styles["table_cell"]), para("第 5 月观看；将其中指标改写为你的 MathBench-CN 指标表。", styles["table_cell"])],
        [para("开源教材", styles["table_cell_bold"]), para('<link href="https://datawhalechina.github.io/happy-llm/">Happy-LLM（Datawhale）</link>', styles["table_cell"]), para("补齐大模型原理、微调、推理与应用概念。", styles["table_cell"]), para("查缺补漏，不把理论阅读替代项目推进。", styles["table_cell"])],
    ]
    ct = Table(course_data, colWidths=[26 * mm, 58 * mm, 42 * mm, 40 * mm], repeatRows=1)
    ct.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.1 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.1 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2 * mm),
    ]))
    story += [ct]
    story += [para("课程跟做的正确姿势", styles["h2"])]
    story += [card(
        "每学完一个模块，必须做一次“脱离原教程的改造”。",
        "例如教程做“企业知识库问答”，你就改成“数学课程资料检索 + 来源引用 + 公式核验”；教程做“旅游 Agent”，你就改成“题目难度分析 + 验证工具调用”。只有改造后的代码和报告，才是你的作品集，而不是课程作业截图。",
        styles["card_title"], styles["card_body"], PALE_TEAL, TEAL)]
    story += [para("补充：一些内容创作者会把“全套资料”放在公众号、社群或付费入口。先检查许可证、代码可运行性和版本日期；无需为来源不明的资料付费。优先使用视频公开部分、官方文档与开源仓库。", styles["small"])]
    story += [PageBreak()]

    # portfolio and job
    story += [para("06 把项目变成求职竞争力：作品集、简历与面试", styles["h1"]), AccentRule(color=ORANGE), Spacer(1, 2 * mm)]
    story += [para("公司并不只看“做过什么”，还会看你能否解释为什么这样设计、如何衡量有效、失败时如何定位。下面这些材料应成为主项目的一部分，而不是最后临时补。", styles["body"])]
    deliverables = [
        [para("材料", styles["table_head"]), para("最低要求", styles["table_head"]), para("面试时它证明什么", styles["table_head"])],
        [para("GitHub README", styles["table_cell_bold"]), para("问题定义、架构图、运行命令、数据说明、核心结果、局限性。", styles["table_cell"]), para("工程习惯与清晰表达。", styles["table_cell"])],
        [para("评测报告", styles["table_cell_bold"]), para("任务分布、指标、模型比较、成本、人工抽检、错误类型、版本差异。", styles["table_cell"]), para("实验设计与严谨性。", styles["table_cell"])],
        [para("3 - 5 分钟 Demo", styles["table_cell_bold"]), para("真实输入、系统过程、验证结果、一次失败与改进。", styles["table_cell"]), para("产品感与沟通能力。", styles["table_cell"])],
        [para("用户反馈", styles["table_cell_bold"]), para("5 - 15 位试用者的使用任务、反馈、改动记录；隐私脱敏。", styles["table_cell"]), para("不是闭门造车。", styles["table_cell"])],
        [para("回归测试集", styles["table_cell_bold"]), para("修过的典型失败样例与自动化测试。", styles["table_cell"]), para("可靠性与持续迭代。", styles["table_cell"])],
    ]
    dt = Table(deliverables, colWidths=[32 * mm, 76 * mm, 58 * mm], repeatRows=1)
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5 * mm),
    ]))
    story += [dt]
    story += [para("简历项目描述模板（用真实数据替换方括号）", styles["h2"])]
    story += [card(
        "MathBench-CN：中文数学推理评测与可验证学习助手",
        "构建含 [N] 道中文数学任务的评测集，设计“规则 / SymPy / rubric / 人工抽检”混合评分流程；对 [N] 个模型进行批量评测，记录成本、延迟和版本信息，将 [某类错误] 定位为主要退化来源。基于评测结果实现带分步提示、证据引用与不确定性提示的学习助手；经 [N] 名试用者验证，完成 [N] 次迭代。技术栈：Python、SQLite、FastAPI / Streamlit、RAG、pytest。",
        styles["card_title"], styles["card_body"], PALE_BLUE, BLUE)]
    story += [para("3 分钟项目讲解结构", styles["h2"])]
    story += [dot_list([
        "30 秒：问题。为什么普通聊天机器人不足以支持数学学习？它会在什么地方“看似正确但实际出错”？",
        "45 秒：方案。数据、模型调用、混合评分和助手界面各解决什么问题？",
        "45 秒：证据。展示一张指标图或一个真实案例，包括模型之间、题型之间的差异。",
        "30 秒：失败与改进。展示一个模型幻觉或评分器误判，并说明如何加入回归样例。",
        "30 秒：影响。用户试用、成本控制、下一步扩展，以及你从中学到的工程决策。",
    ], styles, color=ORANGE)]
    story += [para("投递岗位关键词", styles["h2"])]
    story += [para("大模型应用工程师、AI 应用工程师、LLM 工程师、AI 评测工程师、算法工程师（NLP / 多模态 / 推理）、数据 / 研究工程师、AI for Science 工程师、智能体应用工程师、解决方案工程师。投递时按项目侧重点替换简历标题，避免用同一份简历覆盖所有岗位。", styles["body"])]
    story += [PageBreak()]

    # First 30 days + pitfalls
    story += [para("07 从今天开始：首 30 天行动清单与常见误区", styles["h1"]), AccentRule(color=TEAL), Spacer(1, 2 * mm)]
    story += [para("你不需要等到“把基础学扎实”才开始。下面的四周安排会让你在一个月后拥有第一个公开仓库和一条可展示的实验链路。", styles["body"])]
    day_data = [
        [para("时间", styles["table_head"]), para("本周目标", styles["table_head"]), para("具体动作", styles["table_head"]), para("周末验收", styles["table_head"])],
        [para("第 1 周", styles["table_cell_bold"]), para("搭好工程环境", styles["table_cell"]), para("建 GitHub 账号和 mathbench-cn 仓库；安装 Python / Git / VS Code；写数据清洗 notebook。", styles["table_cell"]), para("他人可按 README 成功运行 notebook。", styles["table_cell"])],
        [para("第 2 周", styles["table_cell_bold"]), para("定义一个窄任务", styles["table_cell"]), para("选择一个数学子领域；写 20 道试题与标注规范；创建 JSONL 格式。", styles["table_cell"]), para("data/README 讲清字段与来源。", styles["table_cell"])],
        [para("第 3 周", styles["table_cell_bold"]), para("跑通模型调用", styles["table_cell"]), para("完成单模型 / 双模型调用、日志与异常处理；不把密钥提交到 Git。", styles["table_cell"]), para("生成一份含模型输出的结果文件。", styles["table_cell"])],
        [para("第 4 周", styles["table_cell_bold"]), para("做第一次评测", styles["table_cell"]), para("至少实现一个规则评分；抽样核对 10 条；写第一篇结果说明。", styles["table_cell"]), para("发布 v0.1 tag；录制 60 秒演示。", styles["table_cell"])],
    ]
    dtab = Table(day_data, colWidths=[21 * mm, 31 * mm, 77 * mm, 37 * mm], repeatRows=1)
    dtab.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.3 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.3 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5 * mm),
    ]))
    story += [dtab]
    story += [para("避免这 6 个常见误区", styles["h2"])]
    story += [dot_list([
        "只囤课程，不提交代码。解决：每周至少 1 次提交，课程的价值只由项目改造来检验。",
        "项目太大。解决：先用 20 - 50 道题、1 个子领域、2 个模型跑通，再扩张。",
        "只展示正确率。解决：同时展示样本结构、成本、延迟、失败类型和人工抽检。",
        "直接做复杂多 Agent。解决：先做确定性的单流程，只有流程确实需要决策与工具调用时才加 Agent。",
        "只做 UI，不留实验依据。解决：界面背后必须有可复现的 benchmark 与原始日志。",
        "等到春招才包装。解决：从第 2 个月开始写 README、积累演示片段和项目日志。",
    ], styles, color=RED)]
    story += [card(
        "最重要的判断标准",
        "一个项目的价值不在于调用了多少模型，而在于是否留下可验证的资产：数据、代码、评测报告、可复现流程、Demo、用户反馈和你自己的决策记录。它们既提升能力，也能成为简历上的证据。",
        styles["card_title"], styles["card_body"], PALE_ORANGE, ORANGE)]
    story += [PageBreak()]

    # Sources
    story += [para("08 信息依据与参考链接", styles["h1"]), AccentRule(), Spacer(1, 2 * mm)]
    story += [para("这份方案不是基于“AI 很火”的泛泛判断。方向选择主要参考了公开行业信号与岗位能力描述；课程链接则来自于本次核验时可访问的 B 站视频页。岗位与课程都会变化，投递和学习前请再次检查链接与版本。", styles["body"])]
    refs = [
        '<b>[1] Stanford HAI, AI Index 2025 - Economy.</b> 组织 AI 使用和生成式 AI 使用上升的宏观信号。<br/><link href="https://hai.stanford.edu/ai-index/2025-ai-index-report/economy">https://hai.stanford.edu/ai-index/2025-ai-index-report/economy</link>',
        '<b>[2] Anthropic Jobs API.</b> 公开岗位中与 Model Evaluations、Computer Use、Applied AI Architect 等相关的职责描述，体现了评测、可靠系统、工程与沟通的组合能力。<br/><link href="https://boards-api.greenhouse.io/v1/boards/anthropic/jobs?content=true">https://boards-api.greenhouse.io/v1/boards/anthropic/jobs?content=true</link>',
        '<b>[3] Anthropic, Building effective agents.</b> 从简单、可组合、有明确成功条件和反馈闭环的工作流起步。<br/><link href="https://www.anthropic.com/research/building-effective-agents">https://www.anthropic.com/research/building-effective-agents</link>',
        '<b>[4] Anthropic Docs, Develop tests and evaluate.</b> 关于测试集与评测实践的官方文档。<br/><link href="https://docs.anthropic.com/en/docs/test-and-evaluate/develop-tests">https://docs.anthropic.com/en/docs/test-and-evaluate/develop-tests</link>',
        '<b>[5] B 站课程链接（2026-07-22 核验）。</b> 跟李沐学 AI：<link href="https://www.bilibili.com/video/BV1if4y147hS">BV1if4y147hS</link>；黑马 RAG 与 Agent：<link href="https://www.bilibili.com/video/BV1yjz5BLEoY">BV1yjz5BLEoY</link>；尚硅谷 LangChain：<link href="https://www.bilibili.com/video/BV1rv7A6oEeP">BV1rv7A6oEeP</link>；大模型评测：<link href="https://www.bilibili.com/video/BV1fhVm6eEac">BV1fhVm6eEac</link>；Agent 项目评测：<link href="https://www.bilibili.com/video/BV1QwdQBMEBr">BV1QwdQBMEBr</link>。',
        '<b>[6] 开源教材。</b> 动手学深度学习：<link href="https://d2l.ai/zh/">https://d2l.ai/zh/</link>；Happy-LLM：<link href="https://datawhalechina.github.io/happy-llm/">https://datawhalechina.github.io/happy-llm/</link>。',
    ]
    for ref in refs:
        story += [para(ref, styles["link"]), Spacer(1, 2.2 * mm)]
    story += [Spacer(1, 4 * mm)]
    story += [card(
        "下一步只需做一件事",
        "今天建立仓库并写下主项目的 10 行 README：你要评测什么数学任务、用什么数据、怎样判断答案可靠。完成后，路线就从“计划”进入“作品集”。",
        styles["card_title"], styles["card_body"], PALE_TEAL, TEAL)]

    doc.build(story)
    print(OUT_FILE)


if __name__ == "__main__":
    build()
