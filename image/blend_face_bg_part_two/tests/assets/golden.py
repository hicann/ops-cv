#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""CPU golden plugin for blend_face_bg_part_two (kernel / geir modes).

golden 采用 numpy 权威实现，按收到的输入 dtype 选择计算域：
    fusion    = acc_face / (acc_mask + epsilon)
    bg_weight = 1.0 - max_mask
    fused     = fusion * max_mask + bg_img * bg_weight

third_party 保持 torch 独立实现，供 cross_check 三腿比对使用。
``__golden__`` 保留 kernel 旧约定入口，``__spec__`` 为 TestSpec 注册入口。
"""

__spec__ = {
    "blend_face_bg_part_two": "BlendFaceBgPartTwoTestSpec",
    "BlendFaceBgPartTwo": "BlendFaceBgPartTwoTestSpec",
}

import numpy as np


def _is_bf16(arr):
    return arr.dtype.kind == "V" and arr.dtype.itemsize == 2


def _bf16_to_f32(arr):
    u16 = arr.view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).copy()


def _compute_dtype(arr):
    """按收到的输入 dtype 确定计算域。

    TTK Promote 域下 float32 输入已被框架提升为 float64，真值须保持 float64；
    float16/bfloat16 由框架提升为 float32 后计算；其余（含 uint8 背景）按 float32 计算。
    """
    np_arr = np.asarray(arr)
    if _is_bf16(np_arr):
        return np.float32
    if np_arr.dtype == np.float64:
        return np.float64
    return np.float32


def _as_compute_array(arr, compute_dtype):
    np_arr = np.asarray(arr)
    if _is_bf16(np_arr):
        np_arr = _bf16_to_f32(np_arr)
    return np_arr.astype(compute_dtype, copy=False)


def _compute_dtype_of_inputs(acc_face, acc_mask, max_mask):
    dtypes = [_compute_dtype(arr) for arr in (acc_face, acc_mask, max_mask)]
    return np.float64 if any(dtype == np.float64 for dtype in dtypes) else np.float32


class BlendFaceBgPartTwoTestSpec:
    def golden(acc_face, acc_mask, max_mask, bg_img, *, epsilon=1e-12, **kwargs):
        compute_dtype = _compute_dtype_of_inputs(acc_face, acc_mask, max_mask)
        af = _as_compute_array(acc_face, compute_dtype)
        am = _as_compute_array(acc_mask, compute_dtype)
        mm = _as_compute_array(max_mask, compute_dtype)
        bg = _as_compute_array(bg_img, compute_dtype)  # uint8 的 0-255 可无损转入计算域
        # epsilon 是 fp32 属性（框架 Promote 只提升输入张量，不提升属性），按属性实值参与计算。
        eps = np.asarray(np.float32(epsilon), dtype=compute_dtype)
        one = np.asarray(1.0, dtype=compute_dtype)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            fusion = af / (am + eps)
            bg_weight = one - mm
            fused = fusion * mm + bg * bg_weight

        return [np.asarray(fused, dtype=compute_dtype)]

    class ThirdPartyImpl:
        def __init__(self, *, epsilon=1e-12, **kwargs):
            self.epsilon = float(epsilon)

        def __call__(self, acc_face, acc_mask, max_mask, bg_img, **kwargs):
            import torch

            eps_value = float(kwargs.get("epsilon", self.epsilon))

            if isinstance(acc_face, np.ndarray):
                af = torch.from_numpy(acc_face)
                am = torch.from_numpy(acc_mask)
                mm = torch.from_numpy(max_mask)
                bg = torch.from_numpy(bg_img)
            else:
                af, am, mm, bg = acc_face, acc_mask, max_mask, bg_img

            if bg.dtype == torch.uint8:
                bg = bg.to(torch.float32)
            if bg.dtype != af.dtype:
                bg = bg.to(af.dtype)

            eps = torch.tensor(eps_value, dtype=af.dtype)
            fusion = af / (am + eps)
            bg_weight = torch.tensor(1.0, dtype=af.dtype) - mm
            fused = fusion * mm + bg * bg_weight

            return [fused.detach().cpu().numpy()]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float32": {"standard": "cross_check"},
    }


def blend_face_bg_part_two_golden(
    acc_face, acc_mask, max_mask, bg_img, epsilon=1e-12, **kwargs
):
    """Kernel 旧约定入口（``__golden__``），委托 TestSpec 的 numpy 实现。"""
    return BlendFaceBgPartTwoTestSpec.golden(
        acc_face, acc_mask, max_mask, bg_img, epsilon=epsilon, **kwargs
    )


__golden__ = {
    "kernel": {
        "blend_face_bg_part_two": "blend_face_bg_part_two_golden",
    }
}
