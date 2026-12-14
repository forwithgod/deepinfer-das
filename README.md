# DeepInfer DAS

DeepInfer DAS 是 HYGON-AI 面向海光 HCU 生态维护的 DeepInfer 推理框架源码仓库，为 DeepSeek-V4.1-Flash 的框架适配与应用集成提供统一的源码基线。

在海光 HCU 上集成 DeepInfer 时，本仓库提供模型加载、推理引擎和模型执行代码。配套的 [adapter-das](https://github.com/HYGON-AI/adapter-das) 负责对接海光设备、算子库和运行时接口。

当前源码基线为 DeepSeek-AI/DeepInfer 的 `main` 分支提交 [`a679bb8`](https://github.com/deepseek-ai/DeepInfer/commit/a679bb86ce36e883a98a97733492b686e5b9a08e)，沿用上游的 [Apache-2.0](LICENSE)。

## 第三方组件

本仓库通过 Git submodule 引入 DeepEP、DeepGEMM、FlashMLA、DeepSelect 及 Ascend 版本等第三方组件，
各组件来源仓库、固定 Commit 与许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

Modified by Hygon Information Technology Co., Ltd.
