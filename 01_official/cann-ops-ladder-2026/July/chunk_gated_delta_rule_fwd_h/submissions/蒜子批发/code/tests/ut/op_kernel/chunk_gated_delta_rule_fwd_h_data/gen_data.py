#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
from ml_dtypes import bfloat16



if __name__ == "__main__":
    # 清理bin文件
    for f in glob.glob("*.bin"):
        os.remove(f)
    
    # 从 JSON 第一个 case 获取参数
    d_type = "bfloat16"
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
    input_k = np.ones((1, 10016, 2, 128)).astype(d_type_dict["bfloat16"])
    input_w = np.ones((1, 8, 10016, 128)).astype(d_type_dict["bfloat16"])
    input_u = np.ones((1, 8, 10016, 128)).astype(d_type_dict["bfloat16"])
    input_g = np.ones((1, 8, 10016)).astype(d_type_dict["float32"])
    input_initial_state = np.ones((2, 8, 128, 128)).astype(d_type_dict["bfloat16"])
    input_cu_seqlens = np.ones((3)).astype(d_type_dict["int64"])
    input_chunk_indices = np.ones((158, 2)).astype(d_type_dict["int64"])
    attr_chunk_size = 64
    
    # 计算 golden 数据
    golden = impl(input_k, input_w, input_u, input_g, input_initial_state, input_cu_seqlens, input_chunk_indices, attr_chunk_size)
    
    # 保存数据到文件
    input_k.astype(d_type_dict["bfloat16"]).tofile(f"{d_type}_input_chunk_gated_delta_rule_fwd_h_k.bin")
    input_w.astype(d_type_dict["bfloat16"]).tofile(f"{d_type}_input_chunk_gated_delta_rule_fwd_h_w.bin")
    input_u.astype(d_type_dict["bfloat16"]).tofile(f"{d_type}_input_chunk_gated_delta_rule_fwd_h_u.bin")
    input_g.astype(d_type_dict["float32"]).tofile(f"{d_type}_input_chunk_gated_delta_rule_fwd_h_g.bin")
    input_initial_state.astype(d_type_dict["bfloat16"]).tofile(f"{d_type}_input_chunk_gated_delta_rule_fwd_h_initial_state.bin")
    input_cu_seqlens.astype(d_type_dict["int64"]).tofile(f"{d_type}_input_chunk_gated_delta_rule_fwd_h_cu_seqlens.bin")
    input_chunk_indices.astype(d_type_dict["int64"]).tofile(f"{d_type}_input_chunk_gated_delta_rule_fwd_h_chunk_indices.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            _out_dtypes = ["bfloat16", "bfloat16", "bfloat16"]
            for _gi, _g in enumerate(golden):
                _dt = _out_dtypes[_gi] if _gi < len(_out_dtypes) else _out_dtypes[-1]
                _g.astype(d_type_dict[_dt]).tofile(f"{_dt}_golden_chunk_gated_delta_rule_fwd_h_{_gi}.bin")
        else:
            golden.astype(d_type_dict["bfloat16"]).tofile("bfloat16_golden_chunk_gated_delta_rule_fwd_h_0.bin")
    
    print(f"生成完成: dtype={d_type}")
