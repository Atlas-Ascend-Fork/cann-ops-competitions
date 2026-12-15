import onnx
from onnx import helper, TensorProto
import numpy as np
import os, sys, json

OP_TYPE = "GateGateUpAct"
DOMAIN = "custom"

DTYPE_TO_ONNX = {
    "float16": TensorProto.FLOAT16, "fp16": TensorProto.FLOAT16, "half": TensorProto.FLOAT16,
    "float32": TensorProto.FLOAT, "fp32": TensorProto.FLOAT, "float": TensorProto.FLOAT,
    "float64": TensorProto.DOUBLE, "fp64": TensorProto.DOUBLE, "double": TensorProto.DOUBLE,
    "int8": TensorProto.INT8, "int16": TensorProto.INT16, "int32": TensorProto.INT32, "int64": TensorProto.INT64,
    "uint8": TensorProto.UINT8, "uint16": TensorProto.UINT16, "uint32": TensorProto.UINT32, "uint64": TensorProto.UINT64,
    "bool": TensorProto.BOOL,
    "bfloat16": TensorProto.BFLOAT16, "bf16": TensorProto.BFLOAT16,
}

def build_named_descs(desc_list, case_data):
    """从 op desc 名称与 case 数据按位置合并，dynamic 输入生成 {name}_{i} 唯一名称。"""
    result = []
    if len(desc_list) != len(case_data):  # P2-17: zip 截断防护，长度不一致时报错
        raise ValueError(f"desc_list length {len(desc_list)} != case_data length {len(case_data)}")
    for desc, entry in zip(desc_list, case_data):
        name = desc["name"]
        if desc.get("type") == "dynamic":
            tensors = entry if isinstance(entry, list) else [entry]
            for i, t in enumerate(tensors):
                d = dict(t)
                d["name"] = f"{name}_{i}"
                result.append(d)
        elif desc.get("type") == "optional" and isinstance(entry, list) and len(entry) == 0:
            continue
        else:
            d = dict(entry)
            d["name"] = name
            result.append(d)
    return result

def _to_onnx_dtype(datatype):
    """P2-35: 未知 dtype 报错而非静默降级为 FLOAT"""
    dt = DTYPE_TO_ONNX.get(datatype)
    if dt is None:
        raise ValueError(f"Unsupported datatype for ONNX: {datatype}")
    return dt

def create_model(input_descs, output_descs, attrs=None):
    inputs = [helper.make_tensor_value_info(
        d["name"], _to_onnx_dtype(d["datatype"]), d["shape"])
        for d in input_descs]
    outputs = [helper.make_tensor_value_info(
        d["name"], _to_onnx_dtype(d["datatype"]), d["shape"])
        for d in output_descs]
    # bool 属性需传 Python bool（True/False），ONNX 会自动序列化为 int 0/1
    node_kwargs = {a["name"]: a["value"] for a in attrs} if attrs else {}
    _RESERVED = {'name', 'doc_string', 'domain'}  # P2-37: 检查与 make_node 命名参数冲突
    if node_kwargs and _RESERVED & set(node_kwargs):
        raise ValueError(f"attr name conflicts with make_node reserved params: {_RESERVED & set(node_kwargs)}")
    node = helper.make_node(OP_TYPE, inputs=[i.name for i in inputs],
                            outputs=[o.name for o in outputs],
                            domain=DOMAIN, **node_kwargs)
    graph = helper.make_graph([node], "model", inputs, outputs)
    return helper.make_model(graph, producer_name="cannjudge",
        opset_imports=[helper.make_opsetid("", 13), helper.make_opsetid(DOMAIN, 1)])

op_desc = sys.argv[1] if len(sys.argv) > 1 else "op_desc.json"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
with open(op_desc, encoding='utf-8') as f:  # [R3-P3-2]
    project = json.load(f)
input_desc = project["op"]["input_desc"]
output_desc = project["op"]["output_desc"]
for case_id, case in enumerate(project.get("npu_cases", [])):
    named_inputs = build_named_descs(input_desc, case["input"])
    named_outputs = build_named_descs(output_desc, case["output"])
    model = create_model(named_inputs, named_outputs, case.get("attr"))
    onnx.checker.check_model(model)
    onnx_path = os.path.join(out_dir, f"model_{case_id}.onnx")
    onnx.save(model, onnx_path)
    print(f"Generated {onnx_path}")
