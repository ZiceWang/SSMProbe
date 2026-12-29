"""CPU-only profiling of the actual probe modules, with coverage reporting."""
import json
import math
import importlib.metadata
from collections import Counter
from pathlib import Path
import torch
from torch import nn
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.flop_count import _DEFAULT_SUPPORTED_OPS
from fvcore.nn.jit_handles import get_shape
from SSMProbe import head as H
import torch_s4.s4 as s4_impl

ROOT = Path(__file__).resolve().parents[2]

def size(value):
    shape = get_shape(value)
    if shape is None:
        raise ValueError(f"Missing traced tensor shape: {value}")
    return math.prod(shape)

def complex_value(value):
    return value.type().kind() == "TensorType" and "Complex" in str(value.type().scalarType())

def matrix_handle(op, original):
    def handle(inputs, outputs):
        counted = original(inputs, outputs)
        if isinstance(counted,(int,float)):
            counted = Counter({op.removeprefix("aten::"):counted})
        factor = 8 if any(complex_value(v) for v in inputs) else 2
        counted = Counter({k: v * factor for k, v in counted.items()})
        if op in {"aten::linear", "aten::_convolution", "aten::addmm"}:
            bias = inputs[0] if op == "aten::addmm" else inputs[2]
            if bias.type().kind() == "TensorType":
                counted["bias_add"] += size(outputs[0])
        return counted
    return handle

def element_handle(op):
    def handle(inputs, outputs):
        n = size(outputs[0])
        cx = complex_value(outputs[0])
        real_cost = {"softplus":3,"gelu":8,"log":1,"exp":1}.get(op,1)
        complex_cost = {"mul":6,"div":11,"exp":5,"log":6}.get(op,2)
        return Counter({op:n * (complex_cost if cx else real_cost)})
    return handle

def reduction_handle(op):
    def handle(inputs, outputs):
        n, m = size(inputs[0]), size(outputs[0])
        if op == "sum":
            cost = n - m
        elif op == "mean":
            cost = n
        elif op == "std":
            cost = 3*n + 2*m
        elif op == "softmax":
            cost = 4*n - m
        else:  # stabilized logsumexp, excluding max comparisons
            cost = 3*n + m
        return Counter({op:cost})
    return handle

def fft_handle(inputs, outputs):
    length = int(inputs[1].toIValue())
    dim = int(inputs[2].toIValue())
    shape = get_shape(inputs[0])
    batches = math.prod(shape) / shape[dim]
    # Conventional radix-2 real-transform estimate (not an FFT-kernel benchmark).
    cost = batches * 2.5 * length * math.log2(length)
    if inputs[0].type().scalarType().startswith("Complex"):
        cost += batches * length  # inverse FFT's default 1/L normalization
    return Counter({"real_fft_estimate":cost})

def gru_handle(inputs, outputs):
    x = get_shape(inputs[0])
    hx = get_shape(inputs[1])
    layers = int(inputs[4].toIValue())
    directions = 2 if inputs[7].toIValue() else 1
    batch_first = bool(inputs[8].toIValue())
    b, length = (x[0],x[1]) if batch_first else (x[1],x[0])
    hidden, width = hx[-1], x[-1]
    cost = 0
    for layer in range(layers):
        in_width = width if layer == 0 else hidden * directions
        # Dense gate arithmetic plus biases, gates and state mixing; activations
        # counted as elementary operations, not hardware instruction latencies.
        cost += b*length*directions*(6*hidden*(in_width+hidden)+23*hidden)
    return Counter({"gru_estimate":cost})

def configure_counts(analysis):
    for op in ("aten::addmm","aten::bmm","aten::_convolution","aten::einsum",
               "aten::matmul","aten::mm","aten::linear"):
        analysis.set_op_handle(op, matrix_handle(op, _DEFAULT_SUPPORTED_OPS[op]))
    for op in ("add","sub","rsub","mul","div","neg","pow","log","exp","softplus","gelu"):
        analysis.set_op_handle("aten::"+op, element_handle(op))
    for op in ("sum","mean","std","softmax","logsumexp"):
        analysis.set_op_handle("aten::"+op, reduction_handle(op))
    analysis.set_op_handle("aten::fft_rfft",fft_handle,"aten::fft_irfft",fft_handle,
                           "aten::gru",gru_handle)
    # Indexing/sorting/random sampling and complex representation/view creation
    # carry no floating-point arithmetic charge under this convention.
    for op in ("complex","real","linspace","rand","argsort","unflatten"):
        analysis.set_op_handle("aten::"+op,None)
    return analysis

class ProfileHead(nn.Module):
    def __init__(self, module, kind, n):
        super().__init__()
        self.head = module
        self.kind = kind
        self.paths = H.make_multiscan_perms(n, kind) if kind.endswith("_full") else None

    def forward(self, patches, cls):
        if self.kind == "cls":
            return self.head(patches, cls)
        if self.paths is not None:
            return self.head(patches, self.paths)
        return self.head(patches)

def make_heads(n, classes):
    d = 768
    heads = [
        ("GAP", H.AvgPoolHead(d, classes), "gap"),
        ("CLS", H.CLSHead(d, classes), "cls"),
        ("Attention Pool", H.AttentionPoolHead(d, classes), "attention"),
        ("Content-Weighted Pool", H.ContentWeightedPoolHead(d, classes), "weighted"),
        ("S4 Raster", H.S4Head(d, classes, 128), "raster"),
    ]
    for mode in ("vmamba_4dir", "diag_4dir", "snake_4dir"):
        heads.append((mode, H.S4MultiscanHead(d, classes, 128), mode + "_full"))
    for iterations in (20, 10, 5):
        heads.append((f"Sinkhorn I={iterations}", H.S4RoutingHead(d, classes, state_dim=128, sinkhorn_iters=iterations), "sinkhorn"))
    heads += [
        ("Transformer", H.MatchedTransformerHead(d, classes), "transformer"),
        ("Transformer ref.", H.BigTransformerHead(d, classes), "transformer"),
        ("DeepSets", H.DeepSetsHead(d, classes), "deepsets"),
        ("Random-Fixed", H.RandomFixedPermutationHead(d, classes, 128, n), "random"),
        ("Random-Dynamic", H.RandomDynamicPermutationHead(d, classes, 128, n), "random"),
        ("Sinkhorn+1DConv", H.Sinkhorn1DConvHead(d, classes), "conv"),
        ("Bi-GRU", H.BidirectionalGRUHead(d, classes), "gru"),
    ]
    return heads

def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    # Disable fused inference MHA for a trace of its constituent arithmetic.
    torch.backends.mha.set_fastpath_enabled(False)
    # JIT represents shape scalars as tensors. This process-local shim preserves
    # the actual FFT length while leaving training/model source untouched.
    original_fft_size = s4_impl._next_power_of_two
    s4_impl._next_power_of_two = lambda value: original_fft_size(int(value))
    results = []
    for n, classes in ((196, 1000), (196, 200), (196, 196), (256, 1000), (256, 200), (256, 196)):
        patches, cls = torch.randn(1,n,768), torch.randn(1,768)
        for name, module, kind in make_heads(n, classes):
            model = ProfileHead(module.eval(), kind, n).eval()
            analysis = FlopCountAnalysis(model, (patches, cls))
            analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            with torch.no_grad():
                total = analysis.total()
            extended = configure_counts(FlopCountAnalysis(model,(patches,cls)))
            extended.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            with torch.no_grad():
                estimated_flops = extended.total()
            record = {"head":name,"patches":n,"classes":classes,
                      "parameters":sum(p.numel() for p in model.parameters()),
                      "fvcore_count":total,"by_operator":dict(analysis.by_operator()),
                      "unsupported":dict(analysis.unsupported_ops()),
                      "estimated_flops":estimated_flops,
                      "extended_by_operator":dict(extended.by_operator()),
                      "remaining_unsupported":dict(extended.unsupported_ops())}
            results.append(record)
            print(json.dumps(record), flush=True)
    out = ROOT / "results/probe-budget"
    out.mkdir(parents=True, exist_ok=True)
    (out / "library_coverage.json").write_text(json.dumps(results, indent=2))
    metadata = {"torch": torch.__version__, "fvcore": importlib.metadata.version("fvcore"),
                "device": "cpu", "batch_size": 1, "embedding_width": 768,
                "mode": "eval", "backbone_included": False,
                "real_mac_operations": 2, "complex_mac_operations": 8,
                "fft_convention": "2.5 L log2 L per real transform; inverse scaling adds L",
                "entrypoint": "SSMProbe/experiments/probe_budget_audit.py"}
    (out / "protocol.json").write_text(json.dumps(metadata, indent=2)+"\n")
    assert all(not r["remaining_unsupported"] for r in results), "Uncounted operators remain"
    lines = ["# Probe parameter and operation-count audit", "",
             "CPU profiling, batch 1, D=768, eval mode, frozen backbone excluded.",
             "Exact parameter counts include classifier biases. FLOP estimates use",
             "fvcore JIT traces plus registered handlers: real FMA=2, complex MAC=8,",
             "real FFT estimate=2.5 L log2(L) per transform; inverse scaling included.",
             "GRU includes dense gates and elementary gate/state arithmetic.",
             "FFT, activations and transcendental costs are convention-dependent estimates.",
             "Indexing, comparisons, memory traffic and random sampling are excluded.",
             "S4 rebuilds its complex kernel on each forward, matching the current implementation.",
             "Four-path heads repeat S4 four times and classify the averaged final states once.",
             "",
             f"Tested with torch {metadata['torch']} and fvcore {metadata['fvcore']}.", "",
             "Reproduce from the repository root with `python -m SSMProbe.experiments.probe_budget_audit`.", "",
             "| Patches | Classes | Head | Exact params | Estimated MFLOPs | Uncounted ops |",
             "|---:|---:|---|---:|---:|---|"]
    lines += [f"| {r['patches']} | {r['classes']} | {r['head']} | {r['parameters']} | {r['estimated_flops']/1e6:.3f} | {r['remaining_unsupported']} |" for r in results]
    (out / "Results.md").write_text("\n".join(lines)+"\n")

if __name__ == "__main__":
    main()
