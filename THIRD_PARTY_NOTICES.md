# 第三方组件与来源清单（Third-Party Notices）

本仓库是 DeepSeek-AI/DeepInfer 的 HYGON 维护分支（DeepInfer DAS）。除上游代码外，仓库通过
Git submodule 引入下列第三方组件。submodule 内容不随本仓库分发，`git submodule update --init`
会按固定 Commit 从各自上游拉取。

## 1. 上游项目

| 项目 | 仓库 | 基线 | 许可证 |
| --- | --- | --- | --- |
| DeepInfer | https://github.com/deepseek-ai/DeepInfer | `main` @ `a679bb86ce36e883a98a97733492b686e5b9a08e` | Apache-2.0 |

上游许可证全文见仓库根目录 [LICENSE](LICENSE)。HYGON 对本仓库的修改范围见
[README.md](README.md)，以及各源文件头部的 `Modified by Hygon` 声明。

## 2. Git submodule

| 路径 | 上游仓库 | 固定 Commit | 许可证 | 说明 |
| --- | --- | --- | --- | --- |
| `vendor/DeepEP` | https://github.com/HYGON-AI/DeepEP-das | `67742546e9d7d2eff77ceb8b02d9636125f80e8f` | MIT | HYGON 维护分支，源自 deepseek-ai/DeepEP |
| `vendor/DeepGEMM` | https://github.com/HYGON-AI/deepgemm-das | `803635524cbee1e977a6e316901f3c61ffe9eab0` | MIT | HYGON 维护分支，源自 deepseek-ai/DeepGEMM |
| `vendor/FlashMLA` | https://github.com/HYGON-AI/FlashMLA-das | `1cea260008b3f71cd0ec0a1f1cb9265f9e26b317` | MIT | HYGON 维护分支，源自 deepseek-ai/FlashMLA |
| `vendor/DeepSelect` | https://github.com/deepseek-ai/DeepSelect | `bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18` | MIT | 上游 CUDA 实现；HCU 运行时使用另行构建的 HIP 移植版本，见第 3 节 |
| `vendor/DeepEP-Ascend` | https://github.com/deepseek-ai/DeepEP-Ascend | `3b25377d04b24fc6154698ded78a2bcb2c59afff` | 上游仓库未提供 LICENSE 文件 | Ascend NPU 通信库，仅用于 Ascend 构建路径 |
| `vendor/DeepGEMM-Ascend` | https://github.com/deepseek-ai/DeepGEMM-Ascend | `3a35326271b069b8b5bf1a754435acd6cc91575b` | MIT | Ascend NPU GEMM 库，仅用于 Ascend 构建路径 |

各组件许可证全文位于对应 submodule 的 `LICENSE` 文件。

## 3. 运行时依赖说明

- `setup.py` 头部保留 `Derived from vLLM; modified by DeepSeek.`，其原始来源为
  [vLLM](https://github.com/vllm-project/vllm)（Apache-2.0）。
- `deepinfer/hcu_ops/deep_select.py` 是 HYGON 编写的适配层，通过导入钩子接管
  `deep_select.interface.topk`。HCU 上实际执行的 DeepSelect 算子由内部 HIP 移植仓库构建，
  不随本仓库分发，也不等同于 `vendor/DeepSelect` 的上游 CUDA 版本。
- `vendor/DeepEP-Ascend` 在其固定 Commit 上未随仓库提供 LICENSE 文件。该组件不参与 HCU
  构建路径；在对外分发包含该组件的产物前，需先与上游确认许可证条款。

## 4. 变更记录

- 2026-12：建立本清单，配合 HYGON 开源合规扫描（`hygon-open-source-v1.7`）整改。
