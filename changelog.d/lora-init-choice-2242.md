### LoRA's `A` draw is selectable: `normal` (default, unchanged), `fanin_uniform`, `fanin_normal` (#2242)

`ExpertsLoRA` and `LoRALinear` take `init=`, or read `E4B_LORA_INIT` when it is not given. Unset, empty or `normal` is
the long-standing draw, N(0, (1/r)²). It makes the same call as before, so every adapter drawn by default is the same
bytes for the same seed.

- `fanin_uniform`: U(−1/√d_in, +1/√d_in), with `d_in` each matrix's own input width (`hidden` for gate/up,
  `intermediate` for down).
- `fanin_normal`: N(0, 1/(3·d_in)), the same variance as a normal.

`B` stays zero in every choice, so training starts at the base model's output. The std of `normal` over either fan-in
choice is √(3·d_in)/r: 39.2 at r = 2 for Qwen3.6-35B-A3B's gate/up (d_in = 2048) and 19.6 for its down (d_in = 512).
This is the scale the initialization arms of #2242 compare. An unknown name is refused, naming the choices.
