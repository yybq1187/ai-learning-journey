"""生成项目最初的中文 AI 学习行动计划 PDF。

脚本使用 ReportLab 的 Flowable 体系拼装页面。内容、版式和输出路径都写在本文件中，
因此它适合生成固定版本的学习手册，不是通用文档转换器。运行入口是 :func:`build`，
最终文件写入 ``output/pdf/``。
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    ListFlowable,
    ListItem,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_FILE = ROOT / "output" / "pdf" / "2027_math_postgraduate_ai_learning_action_plan.pdf"

# ReportLab 的内置字体不完整覆盖中文，所以显式注册 Windows 微软雅黑。
# 这也意味着当前生成脚本默认面向 Windows；迁移到 Linux 时需要替换字体路径。
pdfmetrics.registerFont(TTFont("YaHei", r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("YaHeiBold", r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0))

NAVY = HexColor("#102A43")
BLUE = HexColor("#1976D2")
TEAL = HexColor("#00897B")
ORANGE = HexColor("#EF6C00")
INK = HexColor("#243B53")
MUTED = HexColor("#627D98")
RULE = HexColor("#D9E2EC")
PALE_BLUE = HexColor("#EAF3FF")
PALE_TEAL = HexColor("#E6F5F2")
PALE_ORANGE = HexColor("#FFF3E6")
WHITE = colors.white


def p(text, style):
    """用统一的简写创建 ReportLab 段落，减少正文定义中的重复样板。"""
    return Paragraph(text, style)


class AccentRule(Flowable):
    """绘制标题下方的圆角强调色短线。"""

    def __init__(self, width=48 * mm, color=BLUE):
        super().__init__()
        self.width = width
        self.height = 2.2 * mm
        self.color = color

    def wrap(self, avail_width, avail_height):
        return self.width, self.height

    def draw(self):
        self.canv.setFillColor(self.color)
        self.canv.roundRect(0, 0, self.width, self.height, self.height / 2, fill=1, stroke=0)


def bullets(items, styles, color=BLUE):
    """把字符串列表转换为使用中文字体的项目符号列表。"""
    return ListFlowable(
        [ListItem(p(item, styles["body"]), leftIndent=4 * mm) for item in items],
        bulletType="bullet",
        leftIndent=6 * mm,
        bulletFontName="YaHei",
        bulletFontSize=7.5,
        bulletColor=color,
        spaceBefore=1.5 * mm,
        spaceAfter=2.8 * mm,
    )


def info_box(title, text, styles, fill=PALE_BLUE, accent=BLUE):
    """构造左侧带强调色的两行信息卡片。"""
    table = Table(
        [[p(title, styles["box_title"])], [p(text, styles["box_body"])]],
        colWidths=[166 * mm],
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), fill),
        ("LINEBEFORE", (0, 0), (0, -1), 1.8 * mm, accent),
        ("BOX", (0, 0), (-1, -1), 0.3, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 5 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5 * mm),
        ("TOPPADDING", (0, 0), (-1, 0), 3 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3 * mm),
    ]))
    return table


def styled_table(rows, widths, styles, alternate=True):
    """生成统一表头、网格和可选隔行底色的表格。"""
    table = Table(rows, colWidths=widths, repeatRows=1)
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4 * mm),
    ]
    if alternate:
        commands.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, HexColor("#F7FAFC")]))
    table.setStyle(TableStyle(commands))
    return table


def footer(canvas, doc):
    """在每页底部绘制分隔线、文档名和当前页码。"""
    canvas.saveState()
    width, _ = A4
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.35)
    canvas.line(18 * mm, 12.5 * mm, width - 18 * mm, 12.5 * mm)
    canvas.setFont("YaHei", 7.3)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 8.1 * mm, "我的 AI 学习与项目实践记录")
    canvas.drawRightString(width - 18 * mm, 8.1 * mm, f"第 {doc.page} 页")
    canvas.restoreState()


def make_styles():
    """集中定义字号、行距、颜色和段落间距，避免正文散落版式常量。"""
    base = getSampleStyleSheet()
    return {
        "cover_label": ParagraphStyle("cover_label", parent=base["Normal"], fontName="YaHeiBold", fontSize=10, leading=15, textColor=TEAL, alignment=TA_CENTER, spaceAfter=5 * mm),
        "cover_title": ParagraphStyle("cover_title", parent=base["Title"], fontName="YaHeiBold", fontSize=26, leading=36, textColor=NAVY, alignment=TA_CENTER, spaceAfter=5 * mm),
        "cover_subtitle": ParagraphStyle("cover_subtitle", parent=base["Normal"], fontName="YaHei", fontSize=12, leading=20, textColor=INK, alignment=TA_CENTER, spaceAfter=8 * mm),
        "cover_meta": ParagraphStyle("cover_meta", parent=base["Normal"], fontName="YaHei", fontSize=8.8, leading=14, textColor=MUTED, alignment=TA_CENTER),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="YaHeiBold", fontSize=17, leading=25, textColor=NAVY, spaceAfter=4 * mm, keepWithNext=True),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="YaHeiBold", fontSize=12.5, leading=19, textColor=BLUE, spaceBefore=5 * mm, spaceAfter=2.5 * mm, keepWithNext=True),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName="YaHei", fontSize=9.1, leading=15.3, textColor=INK, spaceAfter=2.1 * mm),
        "small": ParagraphStyle("small", parent=base["Normal"], fontName="YaHei", fontSize=7.8, leading=12.2, textColor=MUTED),
        "box_title": ParagraphStyle("box_title", parent=base["Normal"], fontName="YaHeiBold", fontSize=10.1, leading=15, textColor=NAVY),
        "box_body": ParagraphStyle("box_body", parent=base["Normal"], fontName="YaHei", fontSize=8.8, leading=14, textColor=INK),
        "head": ParagraphStyle("head", parent=base["Normal"], fontName="YaHeiBold", fontSize=8.1, leading=11.5, textColor=WHITE),
        "cell": ParagraphStyle("cell", parent=base["Normal"], fontName="YaHei", fontSize=7.8, leading=11.4, textColor=INK),
        "cell_bold": ParagraphStyle("cell_bold", parent=base["Normal"], fontName="YaHeiBold", fontSize=7.8, leading=11.4, textColor=INK),
        "link": ParagraphStyle("link", parent=base["Normal"], fontName="YaHei", fontSize=8.3, leading=13.3, textColor=INK),
    }


def build():
    """组装完整 story，创建输出目录并写出最终 PDF。"""
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    styles = make_styles()
    doc = BaseDocTemplate(
        str(OUT_FILE), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=17 * mm, bottomMargin=18 * mm,
        title="我的 AI 学习与项目实践手册", author="yybq1187",
        subject="数学研究生的 AI 学习、实验与项目实践路线",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=footer)])
    story = []

    story += [Spacer(1, 27 * mm)]
    story += [p("一名数学研究生的持续学习记录", styles["cover_label"])]
    story += [p("我的 AI 学习与项目实践手册", styles["cover_title"])]
    story += [p("从基础工具、可复现实验到数学与大模型的交叉探索", styles["cover_subtitle"])]
    story += [AccentRule(62 * mm, TEAL), Spacer(1, 10 * mm)]
    story += [info_box(
        "这份手册记录我准备怎样学习。",
        "我希望把数学训练中的严谨性、建模习惯和问题意识带入 AI 实践。我的目标不是一次性完成很多项目，而是在每一个阶段留下可运行的代码、明确的实验记录、真实的失败样本和下一步问题，让学习过程可以回顾、复现和不断改进。",
        styles, PALE_TEAL, TEAL,
    )]
    story += [Spacer(1, 16 * mm)]
    story += [p("版本：2026 年 7 月 22 日 | 计划周期：未来 12 个月，按实际节奏持续调整", styles["cover_meta"])]
    story += [p("文档口径：第一人称学习记录；项目首先服务于理解、实践与知识沉淀。", styles["cover_meta"]), PageBreak()]

    story += [p("01 我从哪里开始", styles["h1"]), AccentRule(), Spacer(1, 2 * mm)]
    story += [p("我的数学背景让我比较习惯抽象、推导、验证和分析误差。这些习惯可以自然地迁移到 AI 学习中：我会关注一个系统如何被定义、如何被测量、在什么条件下会失败，以及怎样把一次观察变成下一轮实验。", styles["body"])]
    story += [info_box(
        "我给自己的主线",
        "我会从 <b>中文数学推理任务的评测与学习辅助</b> 切入。这个方向让我能同时学习数据整理、Python 工程、大模型调用、评测方法、符号验证和简单产品交互，并且每一部分都可以拆成小实验逐步完成。",
        styles, PALE_BLUE, BLUE,
    )]
    story += [p("我会逐步建立的能力", styles["h2"])]
    ability = [
        [p("模块", styles["head"]), p("我会学习什么", styles["head"]), p("我会留下什么证据", styles["head"])],
        [p("工程基础", styles["cell_bold"]), p("Python、Git、虚拟环境、JSON、SQLite、测试。", styles["cell"]), p("可复现命令、README、最小测试与提交记录。", styles["cell"])],
        [p("数据与实验", styles["cell_bold"]), p("Pandas、统计分析、可视化、PyTorch 的基础训练流程。", styles["cell"]), p("Notebook、数据说明、图表和实验日志。", styles["cell"])],
        [p("大模型应用", styles["cell_bold"]), p("Prompt、结构化输出、RAG、工具调用、FastAPI 或 Streamlit。", styles["cell"]), p("一个可运行的小型应用和它的使用说明。", styles["cell"])],
        [p("评测与验证", styles["cell_bold"]), p("任务集、评分 rubric、规则核验、人工抽检、回归样例。", styles["cell"]), p("评测报告、错误分类和失败样本库。", styles["cell"])],
    ]
    story += [styled_table(ability, [31 * mm, 72 * mm, 63 * mm], styles)]
    story += [p("我会遵守的学习原则", styles["h2"])]
    story += [bullets([
        "我不会等待“所有基础都学完”才动手；每周都让学习内容进入一个小实验。",
        "我会从确定性、可验证的单流程开始，只有确实需要工具调用和决策时才加入 Agent。",
        "我会保留失败样本和不确定结论，并把它们转成下一次实验的输入。",
        "我会把数据来源、提示词版本、模型版本、成本与耗时记录下来，方便之后复现和比较。",
    ], styles, TEAL), PageBreak()]

    story += [p("02 我准备怎样按阶段推进", styles["h1"]), AccentRule(48 * mm, TEAL), Spacer(1, 2 * mm)]
    story += [p("下面的时间仅是一个可调整的节奏。我更看重每一阶段有没有产生真实、可运行的成果，而不是机械地赶进度。", styles["body"])]
    stages = [
        [p("阶段", styles["head"]), p("建议时间", styles["head"]), p("我会重点完成什么", styles["head"]), p("我会留下什么", styles["head"])],
        [p("0. 环境与习惯", styles["cell_bold"]), p("第 1 月", styles["cell"]), p("完成 Python、Git、GitHub、虚拟环境和基础数据处理的配置；学习标准提交循环。", styles["cell"]), p("第一个公开仓库、学习日志、一个小 notebook。", styles["cell"])],
        [p("1. 数据与模型基础", styles["cell_bold"]), p("第 2 - 3 月", styles["cell"]), p("学习 Pandas、SQL、PyTorch 训练循环，并复现一个小实验。", styles["cell"]), p("可复现实验记录与结果图。", styles["cell"])],
        [p("2. LLM 最小应用", styles["cell_bold"]), p("第 4 - 5 月", styles["cell"]), p("学习 Prompt、结构化输出、RAG，完成一个数学资料问答原型。", styles["cell"]), p("MVP、运行说明和演示片段。", styles["cell"])],
        [p("3. 评测与分析", styles["cell_bold"]), p("第 6 - 7 月", styles["cell"]), p("构造小型任务集，比较模型输出，增加规则、SymPy 或人工抽检。", styles["cell"]), p("数据集 v1、评测脚本、错误分类。", styles["cell"])],
        [p("4. 工作流与迭代", styles["cell_bold"]), p("第 8 - 10 月", styles["cell"]), p("学习工具调用、状态管理和回归测试；只为真实问题增加复杂性。", styles["cell"]), p("改进日志、回归集、学习助手 v2。", styles["cell"])],
        [p("5. 回顾与沉淀", styles["cell_bold"]), p("第 11 - 12 月", styles["cell"]), p("整理项目过程，复盘假设、选择、失败和新问题。", styles["cell"]), p("年度总结、项目说明与下一轮计划。", styles["cell"])],
    ]
    story += [styled_table(stages, [29 * mm, 23 * mm, 77 * mm, 37 * mm], styles)]
    story += [p("我每周的最小节奏", styles["h2"])]
    weekly = [
        [p("2 小时", styles["cell_bold"]), p("阅读课程、官方文档或代码；只学习本周实验真正需要的知识。", styles["cell"])],
        [p("4 - 6 小时", styles["cell_bold"]), p("实现一个可运行的最小切片：脚本、notebook、验证器或简单界面。", styles["cell"])],
        [p("1 小时", styles["cell_bold"]), p("写学习日志：我做了什么、观察到什么、哪里失败、下周准备验证什么。", styles["cell"])],
        [p("1 小时", styles["cell_bold"]), p("整理 Git 提交和 README，使本周成果能被未来的我重新运行。", styles["cell"])],
    ]
    wt = Table(weekly, colWidths=[30 * mm, 136 * mm])
    wt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), PALE_TEAL), ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 3 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm), ("TOPPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6 * mm),
    ]))
    story += [wt, PageBreak()]

    story += [p("03 我的核心实践：MathBench-CN", styles["h1"]), AccentRule(48 * mm, ORANGE), Spacer(1, 2 * mm)]
    story += [p("这是我准备长期迭代的学习项目。项目暂定名为 <b>MathBench-CN</b>：我会用小规模、来源清楚的中文数学任务，观察不同模型在推理、计算、证明表达和不确定性提示上的行为。", styles["body"])]
    structure = [
        [p("数据", styles["head"]), p("调用", styles["head"]), p("验证", styles["head"]), p("学习辅助", styles["head"])],
        [p("我先整理 20 - 50 道题，记录知识点、难度、答案和评分要点。", styles["cell"]), p("我统一保存模型、提示词、参数、输出、耗时和成本。", styles["cell"]), p("我会组合规则、SymPy、rubric 和人工抽检，而不盲信单一分数。", styles["cell"]), p("我把已经验证得比较可靠的能力做成提示、解释和资料引用功能。", styles["cell"])],
    ]
    story += [styled_table(structure, [41.5 * mm] * 4, styles, alternate=False)]
    story += [p("我会先完成的最小版本", styles["h2"])]
    story += [bullets([
        "我会先选一个足够窄的数学切口，例如本科概率统计简答题，而不是一开始试图覆盖所有数学。",
        "我会以 JSONL 保存题目和标注规范；涉及公开题目时保留来源，注意版权与使用边界。",
        "我会写一个批量脚本，最初只比较 2 个模型，并把原始输出完整保留。",
        "我会先实现 1 个明确的规则评分或符号验证，再抽样核对评分结果。",
        "我会写一份简短报告，包含样本范围、观察、失败样例和我不确定的地方。",
        "我会最后再做一个简单界面；界面只是展示学习成果，不代替验证流程。",
    ], styles, ORANGE)]
    story += [p("我想记录的实验字段", styles["h2"])]
    story += [info_box(
        "让每一次尝试都能被未来的我理解",
        "任务 ID、数据版本、模型与日期、提示词版本、推理参数、输入输出 token、耗时、成本、自动评分、人工检查、错误类型、是否加入回归样例。它们会让我在结果变化时有线索可查，而不是只能凭印象猜测。",
        styles, PALE_ORANGE, ORANGE,
    )]
    story += [p("建议的起步目录", styles["h2"])]
    story += [info_box(
        "mathbench-cn/ 下面我会逐步增加：data/、src/、configs/、reports/、app/、tests/、README.md 和 demo.mp4。",
        "开始时我不需要把所有目录都建好。每完成一个真实需求，再增加相应目录和说明，避免空架子比实际学习成果更多。",
        styles, PALE_BLUE, BLUE), PageBreak()]

    story += [p("04 我会跟随哪些课程和资料", styles["h1"]), AccentRule(48 * mm, TEAL), Spacer(1, 2 * mm)]
    story += [p("课程只是起点。每学完一个模块，我都会主动把例子改成自己的数学任务，写下改动和结果，这样课程知识才能真正变成我的实践经验。", styles["body"])]
    resources = [
        [p("阶段", styles["head"]), p("课程或资料", styles["head"]), p("我会怎样使用", styles["head"])],
        [p("深度学习基础", styles["cell_bold"]), p('<link href="https://www.bilibili.com/video/BV1if4y147hS">跟李沐学 AI：动手学深度学习 v2</link><br/><link href="https://d2l.ai/zh/">动手学深度学习教材</link>', styles["cell"]), p("我会按需要学习 PyTorch、训练循环和数据处理章节，并复现一个小实验。", styles["cell"])],
        [p("RAG 与应用", styles["cell_bold"]), p('<link href="https://www.bilibili.com/video/BV1yjz5BLEoY">黑马程序员：大模型 RAG 与 Agent 智能体项目实战</link>', styles["cell"]), p("我会跟做一个最小流程，再改造成数学资料检索和引用展示。", styles["cell"])],
        [p("工作流与 Agent", styles["cell_bold"]), p('<link href="https://www.bilibili.com/video/BV1rv7A6oEeP">尚硅谷：LangChain、Agent 与 RAG 项目实战</link>', styles["cell"]), p("我会在确定性流程跑通后，再学习工具调用和状态管理。", styles["cell"])],
        [p("评测意识", styles["cell_bold"]), p('<link href="https://www.bilibili.com/video/BV1fhVm6eEac">AI 大模型评测入门</link><br/><link href="https://www.bilibili.com/video/BV1QwdQBMEBr">大模型项目评测标准</link>', styles["cell"]), p("我会把视频中的指标重新写成自己的实验记录表，而不是直接照搬结论。", styles["cell"])],
        [p("开源阅读", styles["cell_bold"]), p('<link href="https://datawhalechina.github.io/happy-llm/">Happy-LLM（Datawhale）</link>', styles["cell"]), p("我会用它补齐大模型原理和应用概念，服务于正在做的实践问题。", styles["cell"])],
    ]
    story += [styled_table(resources, [28 * mm, 66 * mm, 72 * mm], styles)]
    story += [p("我使用课程的规则", styles["h2"])]
    story += [bullets([
        "我不会以“看完多少小时视频”作为学习完成标准，而会以“是否能独立改造并运行一个例子”作为标准。",
        "我会优先使用公开视频、官方文档和开源代码；对来源不明的资料保持谨慎。",
        "我会在学习日志里链接课程、记录版本和自己的改动，避免日后忘记某项实现从何而来。",
    ], styles, TEAL), PageBreak()]

    story += [p("05 我如何记录、复盘和分享学习过程", styles["h1"]), AccentRule(48 * mm, ORANGE), Spacer(1, 2 * mm)]
    story += [p("GitHub 对我而言首先是学习档案，而不是只放最终成果的地方。我希望任何一个仓库都能回答：我当时想理解什么？我如何实现？我观察到了什么？哪些地方没有成功？下一步准备怎样验证？", styles["body"])]
    documentation = [
        [p("文件", styles["head"]), p("我会写什么", styles["head"]), p("它帮助我什么", styles["head"])],
        [p("README.md", styles["cell_bold"]), p("项目问题、当前进度、运行方式、已知限制和下一步。", styles["cell"]), p("让我和阅读者快速理解项目正在做什么。", styles["cell"])],
        [p("LEARNING_LOG.md", styles["cell_bold"]), p("每周或每个阶段的观察、困难、失败与假设。", styles["cell"]), p("避免学习过程只剩下模糊印象。", styles["cell"])],
        [p("reports/", styles["cell_bold"]), p("数据范围、实验设置、图表、结论和不确定性。", styles["cell"]), p("使一次实验可以复查、比较和延续。", styles["cell"])],
        [p("tests/", styles["cell_bold"]), p("修复过的典型错误和验证样例。", styles["cell"]), p("让我确认后续改动没有重复引入旧问题。", styles["cell"])],
    ]
    story += [styled_table(documentation, [35 * mm, 75 * mm, 56 * mm], styles)]
    story += [p("我会采用的学习日志模板", styles["h2"])]
    story += [info_box(
        "日期 - 主题｜我想弄清什么｜我做了什么｜我观察到什么｜遇到的困难或失败样本｜我下一步准备验证什么",
        "这套模板的作用是把“今天学了很多”变成可追踪的记录。即使某次实验没有得到预期结果，它也能为下一轮提供具体的起点。",
        styles, PALE_TEAL, TEAL,
    )]
    story += [p("我现在的前 30 天行动清单", styles["h2"])]
    first_month = [
        [p("第 1 周", styles["cell_bold"]), p("我完成 Python、Git、GitHub 与仓库基础配置，并提交一个数据处理 notebook。", styles["cell"])],
        [p("第 2 周", styles["cell_bold"]), p("我选择一个窄小数学任务，写 20 道试题和对应的 JSONL 标注。", styles["cell"])],
        [p("第 3 周", styles["cell_bold"]), p("我写一个读取题目的 Python 脚本，输出数量、知识点和难度的基本统计。", styles["cell"])],
        [p("第 4 周", styles["cell_bold"]), p("我整理本月记录，发布 v0.1，并写下下个月最想验证的问题。", styles["cell"])],
    ]
    ft = Table(first_month, colWidths=[30 * mm, 136 * mm])
    ft.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), PALE_ORANGE), ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 3 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm), ("TOPPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6 * mm),
    ]))
    story += [ft]
    story += [Spacer(1, 4 * mm), info_box(
        "我希望保存下来的，是过程证据。",
        "数据、代码、实验报告、问题记录、失败案例与改进过程，都会让我在一年后看得见自己到底学会了什么，也能让我继续把下一步做得更扎实。",
        styles, PALE_ORANGE, ORANGE,
    )]
    story += [p("参考资源：B 站课程链接和开源教材可能会更新；我会在开始前检查课程目录、代码、发布日期和使用许可。", styles["small"])]

    doc.build(story)
    print(OUT_FILE)


if __name__ == "__main__":
    build()
