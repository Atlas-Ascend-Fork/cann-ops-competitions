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
    input_x = np.ones((63318, 16)).astype(d_type_dict["bfloat16"])
    input_conv_state = np.ones((128, 8, 16)).astype(d_type_dict["bfloat16"])
    input_weight = np.ones((4, 16)).astype(d_type_dict["bfloat16"])
    input_bias = np.ones((16)).astype(d_type_dict["bfloat16"])
    input_query_start_loc = np.ones((5)).astype(d_type_dict["int32"])
    input_num_accepted_tokens = np.ones((4)).astype(d_type_dict["int32"])
    input_conv_state_indices = np.ones((4)).astype(d_type_dict["int32"])
    attr_activation = "silu"
    attr_pad_slot_id = -1
    
    # 计算 golden 数据
    golden = impl(input_x, input_conv_state, input_weight, input_bias, input_query_start_loc, input_num_accepted_tokens, input_conv_state_indices, attr_activation, attr_pad_slot_id)
    
    # 保存数据到文件
    input_x.astype(d_type_dict["bfloat16"]).tofile(f"{d_type}_input_causal_conv1d_update_x.bin")
    input_conv_state.astype(d_type_dict["bfloat16"]).tofile(f"{d_type}_input_causal_conv1d_update_conv_state.bin")
    input_weight.astype(d_type_dict["bfloat16"]).tofile(f"{d_type}_input_causal_conv1d_update_weight.bin")
    input_bias.astype(d_type_dict["bfloat16"]).tofile(f"{d_type}_input_causal_conv1d_update_bias.bin")
    input_query_start_loc.astype(d_type_dict["int32"]).tofile(f"{d_type}_input_causal_conv1d_update_query_start_loc.bin")
    input_num_accepted_tokens.astype(d_type_dict["int32"]).tofile(f"{d_type}_input_causal_conv1d_update_num_accepted_tokens.bin")
    input_conv_state_indices.astype(d_type_dict["int32"]).tofile(f"{d_type}_input_causal_conv1d_update_conv_state_indices.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            with open("bfloat16_golden_causal_conv1d_update.bin", "wb") as _f:
                for _g in golden:
                    _g.astype(d_type_dict["bfloat16"]).tofile(_f)
        else:
            golden.astype(d_type_dict["bfloat16"]).tofile("bfloat16_golden_causal_conv1d_update.bin")
    
    print(f"生成完成: dtype={d_type}")
