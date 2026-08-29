# 第三方内容说明

## Tiny Shakespeare 数据

- 名称：Tiny Shakespeare；
- 作者：William Shakespeare；
- 教程来源：TensorFlow Text generation with an RNN；
- 来源页：<https://www.tensorflow.org/text/tutorials/text_generation>；
- 固定下载地址：<https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt>；
- 项目处理：UTF-8 校验、最小换行规范化、连续切分、字符级编码；
- 公开边界：本仓库不提交原始正文、清洗正文或 token ID，只提交下载代码、哈希、词表和统计。

Shakespeare 原作属于历史文本；TensorFlow 教程页提供了当前实验使用的下载文件，但该教程页没有把这份独立文本快照的再分发条款写成项目内许可证。因此我采用保守边界：不随仓库重新分发正文，复现者从官方托管地址自行下载并校验 SHA-256。这个说明不是法律意见。

## 软件依赖

项目使用 TensorFlow、Keras、NumPy、Pandas、Jupyter 等依赖。各依赖的许可证以官方发布包为准；依赖清单不对第三方代码重新授权。

## 项目自编内容

源代码、测试、配置、练习和学习文档由项目自行编写。测试中的短文本 fixture 也是专门为本项目编写，不摘录 Tiny Shakespeare 正文。
