# 2027 届数学研究生转向 AI：项目驱动行动手册

这是一份面向 2027 届数学研究生的 AI 求职与作品集建设路线图。它把“学习 AI”拆成可验证的阶段性成果：工程基础、LLM 应用、评测、可靠 Agent、用户验证和求职包装。

## 核心建议

推荐主线是：**中文数学推理评测平台 + 可验证学习助手**。

这个方向能够把数学背景转化为 AI 岗位中可展示的能力：实验设计、统计比较、符号验证、错误分析、RAG/Agent 应用和工程化交付。

## 仓库内容

| 路径 | 内容 |
| --- | --- |
| `output/pdf/2027_math_postgraduate_ai_career_action_plan.pdf` | 完整行动手册 PDF，含 12 个月路线、项目蓝图、课程链接、简历与面试包装建议。 |
| `scripts/build_ai_career_plan_pdf.py` | 生成该 PDF 的 Python 脚本。 |

## 生成 PDF

### 环境

- Python 3.12+
- `reportlab`（见 `requirements.txt`）

### 命令

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\build_ai_career_plan_pdf.py
```

如果学校或公司的网络限制使依赖安装失败，先确认能访问 PyPI；也可以在已安装 `reportlab` 的 Python 环境中直接执行生成脚本。

生成文件位于：

```text
output/pdf/2027_math_postgraduate_ai_career_action_plan.pdf
```

## 后续规划

这个仓库记录职业路线。真正的 AI 项目建议按一个项目一个仓库的方式维护，例如：

1. `mathbench-cn`：中文数学推理评测数据集、批量评测、混合评分、错误分析和 Demo。
2. `math-rag-tutor`：带引用与可验证结果的数学学习助手。
3. `ai-for-science-optimizer`：将数学研究中的优化或数值计算问题做成可复现实验项目。

每个项目仓库都应包含：清晰的 README、可复现命令、数据说明、实验结果、失败案例、测试与 3 - 5 分钟演示视频。

## 说明

课程与岗位信息会变化。请以 PDF 中标出的来源、官方文档和当前版本为准。
