"""Unregistered, descriptive: S3N and S4N share seed 42 and the token stream. Bit-identical fraction of each factor."""
import importlib.util, json, sys, torch
spec = importlib.util.spec_from_file_location("sb", sys.argv[1]); sb = importlib.util.module_from_spec(spec); spec.loader.exec_module(sb)
a = sb.expert_layers(sb.read_state(sys.argv[2])); b = sb.expert_layers(sb.read_state(sys.argv[3]))
out = {}
for k in ("gate_up_A", "down_A", "gate_up_B", "down_B"):
    same = sum(int((a[l][k] == b[l][k]).sum()) for l in a); tot = sum(a[l][k].numel() for l in a)
    rel = sum(float((a[l][k].double() - b[l][k].double()).norm() ** 2) for l in a) ** 0.5 / sum(float(a[l][k].double().norm() ** 2) for l in a) ** 0.5
    out[k] = {"bit_identical_fraction": same / tot, "rel_diff": rel}
print(json.dumps(out, indent=1))
