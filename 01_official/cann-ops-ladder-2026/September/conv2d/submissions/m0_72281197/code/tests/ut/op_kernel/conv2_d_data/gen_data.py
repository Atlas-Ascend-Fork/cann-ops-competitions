#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
from ml_dtypes import bfloat16

import torch
import torch.nn.functional as F

def impl(input_tensor, weight, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, use_bias=True):
    def to_fp32(x):
        if x is None:
            return None, None
        if x.dtype == bfloat16:
            return torch.tensor(x.astype(np.float32), dtype=torch.float32), bfloat16
        if x.dtype == np.float16:
            return torch.from_numpy(x.astype(np.float32)), np.float16
        if x.dtype == np.float32:
            return torch.from_numpy(x), np.float32
        return torch.from_numpy(x.astype(np.float32)), x.dtype

    x, x_dtype = to_fp32(input_tensor)
    w, _ = to_fp32(weight)
    b = None
    if use_bias:
        b, _ = to_fp32(bias)

    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    if isinstance(dilation, int):
        dilation = (dilation, dilation)
    stride = tuple(stride)
    padding = tuple(padding)
    dilation = tuple(dilation)

    y = F.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)
    y_np = y.detach().numpy()
    out_dtype = bfloat16 if x_dtype == bfloat16 else x_dtype
    return np.asarray(y_np, dtype=out_dtype)


if __name__ == "__main__":
    # 清理bin文件
    for f in glob.glob("*.bin"):
        os.remove(f)
    
    # 从 JSON 第一个 case 获取参数
    d_type = "float16"
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": bfloat16,
        "float64": np.float64,
        "int8": np.int8,
        "int16": np.int16,
        "int32": np.int32,
        "int64": np.int64,
        "uint8": np.uint8,
        "uint16": np.uint16,
        "uint32": np.uint32,
        "uint64": np.uint64,
        "bool": np.bool_,
        "fp8_e4m3fn": np.uint8,
        "fp8_e5m2": np.uint8,
    }
    np_type = d_type_dict[d_type]
    
    # 生成输入数据
    input_input = np.ones((2, 64, 56, 56)).astype(d_type_dict["float16"])
    input_weight = np.ones((128, 64, 3, 3)).astype(d_type_dict["float16"])
    input_bias = np.ones((128)).astype(d_type_dict["float16"])
    attr_stride = [1, 1]
    attr_padding = [1, 1]
    attr_groups = 1
    attr_dilation = [1, 1]
    attr_use_bias = True
    
    # 计算 golden 数据
    golden = impl(input_input, input_weight, input_bias, attr_stride, attr_padding, attr_dilation, attr_groups, attr_use_bias)
    
    # 保存数据到文件
    input_input.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_conv2_d_input.bin")
    input_weight.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_conv2_d_weight.bin")
    input_bias.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_conv2_d_bias.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            with open("float16_golden_conv2_d.bin", "wb") as _f:
                for _g in golden:
                    _g.astype(d_type_dict["float16"]).tofile(_f)
        else:
            golden.astype(d_type_dict["float16"]).tofile("float16_golden_conv2_d.bin")
    
    print(f"生成完成: dtype={d_type}")
