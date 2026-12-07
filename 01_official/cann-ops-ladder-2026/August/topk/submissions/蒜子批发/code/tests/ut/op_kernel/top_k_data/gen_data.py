#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
from ml_dtypes import bfloat16

import torch

def impl(x, k, dim=-1, largest=True, sorted=True):
    x_t = torch.as_tensor(x) if not isinstance(x, torch.Tensor) else x
    values_t, indices_t = torch.topk(x_t, int(k), dim=dim, largest=largest, sorted=sorted)
    values = values_t.detach().cpu().numpy()
    indices = indices_t.detach().cpu().numpy().astype(np.int32)
    return values, indices


if __name__ == "__main__":
    # 清理bin文件
    for f in glob.glob("*.bin"):
        os.remove(f)
    
    # 从 JSON 第一个 case 获取参数
    d_type = "float32"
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
    input_x = np.ones((128)).astype(d_type_dict["float32"])
    input_k = np.ones((1)).astype(d_type_dict["int32"])
    attr_dim = -1
    attr_largest = True
    attr_sorted = True
    
    # 计算 golden 数据
    golden = impl(input_x, input_k, attr_dim, attr_largest, attr_sorted)
    
    # 保存数据到文件
    input_x.astype(d_type_dict["float32"]).tofile(f"{d_type}_input_top_k_x.bin")
    input_k.astype(d_type_dict["int32"]).tofile(f"{d_type}_input_top_k_k.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            _out_dtypes = ["float32", "int32"]
            for _gi, _g in enumerate(golden):
                _dt = _out_dtypes[_gi] if _gi < len(_out_dtypes) else _out_dtypes[-1]
                _g.astype(d_type_dict[_dt]).tofile(f"{_dt}_golden_top_k_{_gi}.bin")
        else:
            golden.astype(d_type_dict["float32"]).tofile("float32_golden_top_k_0.bin")
    
    print(f"生成完成: dtype={d_type}")
