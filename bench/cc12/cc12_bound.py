# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The most card memory each arm's measured steps should need, by the package's own estimate: python cc12_bound.py CONFIG_FOLDER

``experts4bit_qlora.recipe.estimate_qlora_footprint`` prices one micro-batch and assumes the most crowded routing. A layer-major step also
holds the other micro-batches' saved layer inputs, the whole logits of losses already taken, and one more staged expert layer; those are
added here. It is an upper bound on requested bytes, not a prediction. ``cc12_recipes.BOUND_GB`` holds the results."""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cc12_recipes as R  # noqa: E402


def bounds(config, capability):
    """{arm: GB} for a card of this compute capability, from the model's config folder and the registered steps."""
    from experts4bit_qlora.arch.topology import describe_moe
    from experts4bit_qlora.engines.chunked_lm_loss import DEFAULT_CHUNK, LOGITS_LOSS_BYTES, chunked_loss_bytes
    from experts4bit_qlora.recipe import QLoRASetup, estimate_qlora_footprint
    moe, setup, table = describe_moe(str(config)), QLoRASetup(expert_residency="host"), json.loads((HERE / "cc12_steps.json").read_text())
    hidden, vocab, e = moe.hidden_size, moe.vocab_size, moe.expert_stacks[0]
    staged = int(e.n_experts * 3 * e.hidden * e.intermediate * (1 / 2 + 4 / 64))                     # NF4, and an fp32 scale for every 64
    own = ("adapter gradients", "activations", "kept MoE activations", "logits held by the caller", "held-out evaluation, above the training step")

    @lru_cache(None)
    def one(tokens, chunked):
        """A micro-batch alone in the stock loop: all of it, and the part that is there whatever the micro-batch."""
        os.environ.update(E4B_CHUNKED_LM_LOSS=str(int(chunked)), E4B_CHUNKED_EVAL_LOSS="1")
        with mock.patch("torch.nn.init.normal_", lambda t, *a, **k: t):       # it builds the adapters to count them: the values cost seconds
            f = estimate_qlora_footprint(moe, setup, tokens_per_microbatch=tokens, fixed_length=True, optimizer="adamw", compute_capability=capability,
                                         torch_version=R.VERSIONS["torch"].split("+")[0])
        return f.device_bytes, sum(i.bytes for i in f.items if i.where == "device" and i.name not in own)

    def step(micro_batches, gate, layer_major):
        tokens = [r * w for r, w in micro_batches]
        chunked = [t >= gate for t in tokens]
        alone = [one(t, x)[0] for t, x in zip(tokens, chunked)]
        if not layer_major:
            return max(alone)
        saved = [R.LAYERS * t * hidden * 2 for t in tokens]
        whole = [0 if x else t * vocab * 4 for t, x in zip(tokens, chunked)]
        loss = [chunked_loss_bytes(t, vocab, hidden=hidden, chunk=DEFAULT_CHUNK) if x else t * vocab * LOGITS_LOSS_BYTES
                for t, x in zip(tokens, chunked)]
        return max(max(a + sum(saved) - s for a, s in zip(alone, saved)) + staged,
                   one(tokens[0], chunked[0])[1] + sum(saved) + max(sum(whole) - k + x for k, x in zip(whole, loss)))
    update, out = json.loads((HERE / "cc12_steps_update.json").read_text()), {}
    added = update["spare"] + [x["micro_batches"] for x in update["more"]]
    for name, a in R.ARMS.items():
        t, gate = table[R.key(name)], R.chunk_from(name)
        steps = t["first"][:R.WARM + a["timed"]] + [x["micro_batches"] for x in t["worst"][R.worst_by(name)]]
        if name == "long_set":                                        # Amendment 2: all the steps of Amendment 1
            steps += added
        out[name] = round(max(step(s, gate, a["env"].get("LAYER_MAJOR") == "1") for s in steps) / 1e9, 2)
        if name == "long_auto":                                       # Amendment 1: more steps, and the losses of a full update in chunks
            steps += added
            out["updated"] = round(max(step(s, gate if any(R.kept_whole(s, gate, R.LIMIT)) else 0, True) for s in steps) / 1e9, 2)
    return out


if __name__ == "__main__":
    for card, capability in (("RTX 3060", (8, 6)), ("RTX 4070 Super", (8, 9)), ("RTX 5070", (12, 0))):
        print(card, json.dumps(bounds(Path(sys.argv[1]), capability)))
