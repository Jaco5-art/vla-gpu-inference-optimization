"""ONNX graph inspection: precision metadata, operators and external data."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect_onnx(path: str | Path) -> dict:
    import onnx
    path = Path(path)
    graph = onnx.load(str(path), load_external_data=False).graph
    operators = Counter(n.op_type for n in graph.node)
    data_types = Counter(onnx.TensorProto.DataType.Name(i.data_type) for i in graph.initializer)
    elem_types = Counter()
    for v in [*graph.input, *graph.output, *graph.value_info]:
        typ = v.type
        if typ.HasField("tensor_type"):
            elem_types[onnx.TensorProto.DataType.Name(typ.tensor_type.elem_type)] += 1
    ext = sorted(p.name for p in path.parent.iterdir() if p.is_file() and (p.suffix == ".data" or p.name.startswith("model.onnx.data")))
    quant_ops = {k: v for k, v in operators.items() if k in {"QuantizeLinear", "DequantizeLinear", "QLinearMatMul", "MatMulInteger", "DynamicQuantizeLinear", "QLinearConv", "ConvInteger"}}
    return {"model": str(path), "graph_sha256": sha256_file(path),
            "node_count": len(graph.node), "op_counts": dict(sorted(operators.items())),
            "initializer_dtypes": dict(sorted(data_types.items())),
            "tensor_value_dtypes": dict(sorted(elem_types.items())),
            "quantization_ops": quant_ops, "has_quantization_operators": bool(quant_ops),
            "external_data_files": ext}
