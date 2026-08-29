"""TinyTF-GPT 的数据切分和 `tf.data` 输入流水线。"""
"""TinyTF-GPT 数据子包。

这里刻意不做聚合导入。下载、哈希和配置检查不需要 TensorFlow；如果在包入口
导入 `dataset`，一个本应很轻的 dry-run 也会初始化完整 TensorFlow 运行时。
各模块因此使用明确路径导入，依赖边界更容易从代码中看出来。
"""
