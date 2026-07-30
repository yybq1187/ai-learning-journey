# 提示词版本说明

每个提示词版本使用一个独立目录，至少包含：

- `system.txt`：系统指令和输出边界；
- `user_template.txt`：只接收经过隔离的任务输入；
- 对应的 JSON Schema 位于 `schemas/`。

提示词版本一旦用于真实实验就不原地修改。需要改变字段、措辞或行为时，我会复制为新版本，并在实验记录中同时保存版本号和内容指纹。这样以后看到结果变化时，能够区分是模型、任务还是提示词发生了变化。

当前两个版本分别负责：

- `math_answer_v1`：baseline，不提供外部资料，强制 `citations=[]`；
- `math_answer_rag_v1`：retrieval，把 BM25 Top-3 固定片段写入 `{{RETRIEVAL_CONTEXT}}`，要求至少引用一个实际提供的 `source_id`。

两个版本使用相同的核心回答字段。检索版本的 Schema 对 `citations` 增加 `minItems: 1`，本地评测还会单独检查引用是否存在、ID 是否属于本次上下文。引用 ID 通过只说明该来源确实进入过提示词，不代表引用内容已经被人工核验。
