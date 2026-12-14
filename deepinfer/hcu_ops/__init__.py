# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HCU (Hygon gfx938) adapters for kernels DeepInfer takes from SM100-only libraries.

FP8 on HCU is per-channel: E4M3 weights with one FP32 scale per output row, activations quantized per token.
"""
