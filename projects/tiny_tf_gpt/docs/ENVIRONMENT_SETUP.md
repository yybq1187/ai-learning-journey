# WSL2 TensorFlow 环境说明

## 为什么使用 WSL2

TensorFlow 2.11 以后不再支持原生 Windows CUDA GPU。当前项目因此采用 WSL2 的官方 Linux GPU 安装方式，而不是修改既有 Windows Python 环境。

官方参考：

- <https://www.tensorflow.org/install/pip>
- <https://pypi.org/project/tensorflow/>

## 当前版本选择

```text
WSL distribution = Ubuntu 26.04 LTS
Python = 3.13
TensorFlow = 2.21.0
installation extra = tensorflow[and-cuda]
```

TensorFlow 2.21 官方构建支持 Python 3.10–3.13。WSL 当前系统 Python 3.14 不在该范围内，因此项目使用独立 Python 3.13，不修改系统解释器。

当前实际安装版本为 Python 3.13.15、TensorFlow 2.21.0、Keras 3.15.1 和
KerasHub 0.24.0。`requirements-wsl.lock.txt` 保存本次解析出的 157 个包；
重建环境时 `setup_wsl.sh` 会优先使用锁定清单。

## 安装

项目脚本要求系统中存在 `uv` 或 `python3.13`：

```bash
cd /mnt/e/work/project/projects/tiny_tf_gpt
bash scripts/setup_wsl.sh
```

脚本会创建项目本地 `.venv`，安装依赖和 editable package。`.venv` 已被 Git 忽略。

脚本还会执行 `scripts/configure_wsl_gpu.sh`。这是 TensorFlow 官方安装页在
`tensorflow[and-cuda]` 安装后 GPU 仍不可见时给出的虚拟环境配置步骤：
它只在项目 `.venv` 中链接 NVIDIA 共享库和 `ptxas`，不修改系统 CUDA。

## 验证

```bash
bash scripts/tf_python.sh scripts/check_environment.py
bash scripts/tf_python.sh scripts/run_foundations.py
bash scripts/tf_python.sh -m unittest discover -s tests -v
```

环境检查执行：

1. TensorFlow 导入；
2. CPU/GPU 设备枚举；
3. 指定设备矩阵乘法；
4. `GradientTape` 梯度计算；
5. Keras 参数更新；
6. 有限值检查；
7. 脱敏 JSON 报告。

如果 GPU 失败，报告必须保留失败类型。后续可以使用 CPU 冒烟，但不能把 CPU 软放置误报为 GPU 成功。

如果只需要重新建立虚拟环境内的 GPU 库链接，可以执行：

```bash
bash scripts/configure_wsl_gpu.sh
```

项目统一通过 `scripts/tf_python.sh` 启动 Python。该脚本在进程启动前把
虚拟环境内的 NVIDIA 库目录和 `/usr/lib/wsl/lib` 加入 `LD_LIBRARY_PATH`。
这是 GPU 能否注册的必要运行条件，不应在导入 TensorFlow 后再设置。

当前 RTX 5070 的 compute capability 为 12.0a。TensorFlow 2.21 可能没有
该架构的预编译 kernel，首次 GPU 运算会从 PTX JIT 编译并明显慢于后续运行。
这不是模型训练耗时，环境报告会单独记录首次实算延迟。

当前项目 `.venv` 约占 7.0 GiB，`uv` 用户缓存约占 7.0 GiB。两者都不进入
Git；缓存可以让将来重建环境避免再次下载大部分依赖，但删除缓存不是项目
运行所必需的步骤。
