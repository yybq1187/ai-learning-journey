# 数据目录边界

当前目录的版本控制内容不包含训练正文。阶段 C 已在本地下载并校验 Tiny Shakespeare；原始正文和派生缓存仍由 `.gitignore` 排除。

后续目录约定：

```text
data/raw/        原始下载，只保存在本地
data/processed/  可再生成的切分和 token ID，只保存在本地或按大小选择公开
data/manifests/  公开的来源、哈希、切分和字符词表
```

数据切分必须先发生在连续文本层面，再分别构造滑动窗口，避免高度重叠的上下文跨集合泄漏。

复现顺序：

```bash
bash scripts/tf_python.sh scripts/download_text_data.py --dry-run
bash scripts/tf_python.sh scripts/download_text_data.py --execute
bash scripts/tf_python.sh scripts/prepare_char_data.py
```
