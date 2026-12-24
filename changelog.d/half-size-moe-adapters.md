### Adapters: refused on a base with another number of experts

`experts4bit_qlora.infer` and `experts4bit_qlora.serve` refuse an adapter whose base had another number of experts per layer, and name both numbers. Expert and router adapter files are unchanged. A file with attention LoRA alone now also holds `base_experts_per_layer`; releases up to 0.60.0 refuse such a file and name that entry. A file without the entry loads as before, with a log line that says this cannot be checked. [Training a half-size MoE](docs/HALF-SIZE-MOE.md) describes a published model with half the experts.
