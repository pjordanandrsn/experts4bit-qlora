#!/bin/bash
# bench/rdh/rdh_venv.sh -- lane RDH: build ONE release's venv and prove it (bench/rdh/RDH-PREREG.md, "The run"; #2278).
# Called by rdh_run.sh after its guard fit, once per release; also run alone by the kit's CPU rehearsal against published
# wheels. P235's install, provenance and release-proof steps (bench/p235/p235_run.sh) by named substitution:
#   venv     $W/venv-<TAG>, created by the caller (rdh_run.sh, after its guard fit) with --system-site-packages over the
#            image's python, so the image's torch is used, not reinstalled (held by a constraint at RDH_TORCH_PIN); it
#            must exist and hold no experts4bit-qlora yet;
#   install  experts4bit-qlora==<VERSION> and the lane's pinned stack from PyPI as wheels, then grouped-nf4-gemm 0.51.0
#            --force-reinstall --no-deps (P235's form); every install --no-compile, under the caller's fresh
#            PYTHONPYCACHEPREFIX (install-time bytecode would land outside the wheel's RECORD);
#   proof    provenance.py (a PyPI index install, nothing else), then release_proof.py in the segments' import
#            environment (cwd $W, no PYTHONPATH, the venv's python), its wheel digests required to equal the pins, and
#            every line pycache_fresh;
#   tripwire the release's __version__, the stack, and in the N venv the levers' surface.
# Usage: rdh_venv.sh TAG VERSION WHEEL_SHA256      (TAG A or N; W, RDH_TORCH_PIN, RDH_TORCH_WANT and PYTHONPYCACHEPREFIX in
# the environment; RDH_TORCH_WANT is the full torch version the tripwire requires, from the image, and with a +cu suffix
# the tripwire also requires compute capability 12.0 and one bitsandbytes AdamW 8-bit step on the card)
# Exit 0 when the venv is built and proven; 9 on any failure, naming it. Writes provenance_<TAG>.json,
# release_proof_<TAG>_pre.jsonl and logs/*_<TAG>.log under $W. Nothing here creates, destroys or approves compute.
set -uo pipefail
TAG=${1:?TAG}; VER=${2:?VERSION}; SHA=${3:?WHEEL_SHA256}
W=${W:?W}; TORCH_PIN=${RDH_TORCH_PIN:?RDH_TORCH_PIN}; : "${RDH_TORCH_WANT:?RDH_TORCH_WANT}"
: "${PYTHONPYCACHEPREFIX:?a fresh PYTHONPYCACHEPREFIX is required}" "${RELEASE_PROOF_FRESH_PYCACHE:?}"
GNF4_VER=0.51.0; GNF4_WHEEL_SHA256=1bf4906dea6e577e60afb434a9431f9750a8ed47e920c9f0e48471b732586d8d
say(){ echo "[$(date -u +%FT%TZ)] rdh_venv $TAG: $*"; }
fail(){ say "FAIL: $*"; exit 9; }
case "$TAG" in A|N) ;; *) fail "tag $TAG is not A or N";; esac
case "$SHA" in *[!0-9a-f]*|"") fail "wheel sha256 $SHA is not hex";; esac; [ ${#SHA} -eq 64 ] || fail "wheel sha256 is not 64 characters"
V=$W/venv-$TAG; PY=$V/bin/python
mkdir -p "$W/logs"; cd "$W" || fail "no $W"
[ -x "$PY" ] || fail "$V is not a venv (the caller creates it)"
"$PY" -c 'import importlib.metadata as m, sys; sys.exit(0 if not list(m.distributions(name="experts4bit-qlora")) else 1)' \
  || fail "$V already holds an experts4bit-qlora"
echo "torch==$TORCH_PIN" > "$W/constraints_$TAG.txt"
say "install experts4bit-qlora==$VER + transformers 5.18.0, bitsandbytes 0.50.2, huggingface_hub < 2 (torch held at $TORCH_PIN)"
perl -e 'alarm 1500; exec @ARGV' "$PY" -m pip install -q --no-input --no-compile --index-url https://pypi.org/simple \
  -c "$W/constraints_$TAG.txt" --only-binary experts4bit-qlora "experts4bit-qlora==$VER" "transformers==5.18.0" \
  "bitsandbytes==0.50.2" accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" numpy > "logs/pip_e4b_$TAG.log" 2>&1 \
  || { tail -4 "logs/pip_e4b_$TAG.log"; fail "pip (experts4bit-qlora==$VER)"; }
perl -e 'alarm 600; exec @ARGV' "$PY" -m pip install -q --no-input --no-compile --index-url https://pypi.org/simple \
  --only-binary grouped-nf4-gemm --force-reinstall --no-deps "grouped-nf4-gemm==$GNF4_VER" > "logs/pip_gnf4_$TAG.log" 2>&1 \
  || { tail -3 "logs/pip_gnf4_$TAG.log"; fail "pip (grouped-nf4-gemm==$GNF4_VER)"; }
RDH_NEW_VERSION=$VER "$PY" -I "$W/provenance.py" check "experts4bit-qlora=$VER" "grouped-nf4-gemm=$GNF4_VER" \
  --out "$W/provenance_$TAG.json" > "logs/provenance_$TAG.log" 2>&1 || { cat "logs/provenance_$TAG.log"; fail "provenance"; }
cat "logs/provenance_$TAG.log"
# the binding proof of what the segments import: the venv's python, cwd $W, no PYTHONPATH (the segments' environment)
(cd "$W" && env -u PYTHONPATH perl -e 'alarm 600; exec @ARGV' "$PY" "$W/release_proof.py" "experts4bit-qlora==$VER" "grouped-nf4-gemm==$GNF4_VER") \
  > "$W/release_proof_${TAG}_pre.jsonl" 2> "logs/release_proof_${TAG}_pre.log" \
  || { cat "logs/release_proof_${TAG}_pre.log"; fail "release proof"; }
"$PY" -I - "$W/release_proof_${TAG}_pre.jsonl" "$VER" "$SHA" "$GNF4_VER" "$GNF4_WHEEL_SHA256" <<'PYC' || fail "release proof: the digests or the bytecode"
import json, sys
path, ver, sha, gver, gsha = sys.argv[1:]
rows = {r["dist"]: r for r in (json.loads(x) for x in open(path) if x.strip())}
want = {"experts4bit-qlora": (ver, sha), "grouped-nf4-gemm": (gver, gsha)}
assert set(rows) == set(want), sorted(rows)
for d, (v, s) in want.items():
    r = rows[d]
    assert r["version"] == v and r["sha256"] == s, f"{d}: proved {r['version']} {r['sha256']}, pinned {v} {s}"
    assert r["record_equal"] is True and r["pycache_fresh"] is True, f"{d}: {r['record']} pycache_fresh={r['pycache_fresh']}"
    print(f"RELEASE PROOF OK: {d} {v} {r['wheel']} sha256 {s} ({r['files']} files, {r['wheel_pick']})")
PYC
(cd "$W" && env -u PYTHONPATH RDH_TAG=$TAG RDH_VER=$VER "$PY" - <<'PYT') > "logs/tripwire_$TAG.log" 2>&1 || { cat "logs/tripwire_$TAG.log"; fail "tripwire"; }
import importlib.metadata as md, inspect, json, os, sys
import torch, transformers
import experts4bit_qlora as e
tag, ver = os.environ["RDH_TAG"], os.environ["RDH_VER"]
assert e.__version__ == ver == md.version("experts4bit-qlora"), (e.__version__, md.version("experts4bit-qlora"), ver)
assert os.path.realpath(e.__file__).startswith(os.path.realpath(sys.prefix) + "/"), (e.__file__, sys.prefix)
assert md.version("grouped-nf4-gemm") == "0.51.0", md.version("grouped-nf4-gemm")
want_torch = os.environ["RDH_TORCH_WANT"]
assert torch.__version__ == want_torch, f"torch {torch.__version__}, the image's {want_torch}"
assert not os.path.realpath(torch.__file__).startswith(os.path.realpath(sys.prefix) + "/"), "torch came into the venv"
if "+cu" in want_torch:
    assert torch.cuda.get_device_capability() == (12, 0), torch.cuda.get_device_capability()
    import bitsandbytes as bnb
    p = torch.nn.Parameter(torch.ones(4096, device="cuda"))
    p.grad = torch.ones_like(p)
    bnb.optim.AdamW8bit([p], lr=1e-3).step()
    torch.cuda.synchronize()
    assert torch.isfinite(p).all(), "bitsandbytes AdamW 8-bit step"
assert transformers.__version__ == "5.18.0", transformers.__version__
assert md.version("bitsandbytes") == "0.50.2", md.version("bitsandbytes")
assert int(md.version("huggingface_hub").split(".")[0]) < 2, md.version("huggingface_hub")
from experts4bit_qlora.engines import layer_major as lm
from experts4bit_qlora.engines.fast import enable_fast_train  # noqa: F401
rec = {"tag": tag, "e4b": e.__version__, "gnf4": md.version("grouped-nf4-gemm"), "torch": torch.__version__,
       "transformers": transformers.__version__, "bitsandbytes": md.version("bitsandbytes"),
       "moe_group": "moe_group" in inspect.signature(lm.layer_major_step).parameters}
if tag == "N":
    from experts4bit_qlora.engines import fast, route_plan
    assert rec["moe_group"], "this release has no moe_group (XMB, #2246)"
    assert route_plan.ENV == "E4B_ROUTE_PLAN_REUSE" and fast.dispatch_plan is route_plan.dispatch_plan, "no RPR (#2248)"
    assert set(lm.XMB_STATS) == {"guard", "dispatches", "micro_batches"}, lm.XMB_STATS
    try:
        from experts4bit_qlora.engines import hybrid_train
        rec["hybrid_train_gather_default"] = hybrid_train._gather_mode()   # recorded: #2205's default, off this path
    except Exception as x:
        rec["hybrid_train_gather_default"] = f"unread: {type(x).__name__}"
print("RDH_TRIPWIRE " + json.dumps(rec))
PYT
cat "logs/tripwire_$TAG.log"
say "venv-$TAG built and proven: experts4bit-qlora $VER, grouped-nf4-gemm $GNF4_VER"
exit 0
