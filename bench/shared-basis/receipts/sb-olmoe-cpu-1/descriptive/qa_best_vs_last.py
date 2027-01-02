import sys, torch, json
a = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
b = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
same_keys = sorted(a) == sorted(b)
diff = [k for k in a if k in b and not torch.equal(a[k], b[k])]
dtypes = sorted({str(v.dtype) for v in a.values()})
print(json.dumps({"keys_equal": same_keys, "n_tensors": len(a), "tensors_differing": len(diff), "dtypes": dtypes,
                  "example_key": sorted(a)[0]}))
