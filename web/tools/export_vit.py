# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export the draw2 ViT classifier (local safetensors) to ONNX fp32, then 4-bit MatMulNBits.

usage: python -I export_vit.py <model_dir> <out_dir> [block_size]
Runs offline: only local files are read.
"""
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper
from transformers import ViTForImageClassification

model_dir, out_dir = sys.argv[1], sys.argv[2]
block = int(sys.argv[3]) if len(sys.argv) > 3 else 32
# optional: "asym" (asymmetric, zero points), "acc4" (int8 activations on CPU), "head8" (classifier head 8-bit)
flags = set(sys.argv[4:])
os.makedirs(out_dir, exist_ok=True)
fp32 = os.path.join(out_dir, "vit_fp32.onnx")

if not os.path.exists(fp32):
    t = time.time()
    model = ViTForImageClassification.from_pretrained(model_dir, local_files_only=True).eval()
    dummy = torch.randn(2, 3, 224, 224)
    torch.onnx.export(
        model, (dummy,), fp32, dynamo=False, opset_version=17,
        input_names=["pixel_values"], output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "n"}, "logits": {0: "n"}},
        do_constant_folding=True,
    )
    print("fp32 export", round(time.time() - t, 1), "s", os.path.getsize(fp32))

m = onnx.load(fp32)
ops = {}
for n in m.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
print("ops", ops)

# The head is a Gemm (2-D input, transB=1). MatMulNBits only replaces MatMul, so rewrite each
# Gemm(A, B, C, transB=1) as MatMul(A, B^T) + Add(C).
inits = {i.name: i for i in m.graph.initializer}
new_nodes = []
for n in m.graph.node:
    if n.op_type != "Gemm":
        new_nodes.append(n)
        continue
    attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
    assert attrs.get("transA", 0) == 0 and attrs.get("alpha", 1.0) == 1.0 and attrs.get("beta", 1.0) == 1.0
    w = numpy_helper.to_array(inits[n.input[1]])
    if attrs.get("transB", 0):
        w = w.T.copy()
    wname = n.input[1] + "_kxn"
    m.graph.initializer.append(numpy_helper.from_array(w, wname))
    mm_out = n.output[0] + "_mm"
    new_nodes.append(helper.make_node("MatMul", [n.input[0], wname], [mm_out], name=n.name + "_MatMul"))
    new_nodes.append(helper.make_node("Add", [mm_out, n.input[2]], [n.output[0]], name=n.name + "_Add"))
del m.graph.node[:]
m.graph.node.extend(new_nodes)
used = {i for n in m.graph.node for i in n.input}
keep = [i for i in m.graph.initializer if i.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(keep)

from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig

t = time.time()
sym = "asym" not in flags
acc = 4 if "acc4" in flags else None
head = "/classifier/Gemm_MatMul"
matmuls = [n.name for n in m.graph.node if n.op_type == "MatMul" and n.input[1] in {i.name for i in m.graph.initializer}]
# which MatMuls get 8 bits instead of 4: "head8" = the classifier head, "mlp4" = all but the MLP
# (fc1/fc2, two thirds of the weights), "all8" = every one.
if "all8" in flags:
    eight = matmuls
elif "mlp4" in flags:
    eight = [n for n in matmuls if "/mlp/" not in n]
elif "head8" in flags:
    eight = [head]
else:
    eight = []
four = [n for n in matmuls if n not in eight]


def quant(model, bits, names):
    # nodes_to_include is not honoured with an algo_config; exclude the others instead.
    if not names:
        return model
    c = DefaultWeightOnlyQuantConfig(block_size=block, is_symmetric=sym, accuracy_level=acc, bits=bits)
    qq = MatMulNBitsQuantizer(model, bits=bits, block_size=block, is_symmetric=sym, accuracy_level=acc,
                              nodes_to_exclude=[n for n in matmuls if n not in names], algo_config=c)
    qq.process()
    return qq.model.model


m = quant(quant(m, 4, four), 8, eight)
print("4-bit", len(four), "8-bit", len(eight))
tag = "_".join([f"b{block}"] + sorted(flags))
out = os.path.join(out_dir, f"vit_int4_{tag}.onnx")
onnx.save_model(m, out)
print("int4 quant", round(time.time() - t, 1), "s", out, os.path.getsize(out))
ops = {}
for n in onnx.load(out).graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
print("ops int4", ops)

# labels.json: index -> label (from config.json), for the client.
cfg_json = json.load(open(os.path.join(model_dir, "config.json")))
labels = [cfg_json["id2label"][str(i)] for i in range(len(cfg_json["id2label"]))]
json.dump(labels, open(os.path.join(out_dir, "labels.json"), "w"), ensure_ascii=False, separators=(",", ":"))
print("labels", len(labels))
