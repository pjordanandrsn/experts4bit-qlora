### Docs: every training comparison says whose training loop it ran in

Every training comparison with another framework ran in a training loop of ours, not under that framework's own trainer. Each current page that carries one now says so. At the field recipe behind the 1.95× row, Unsloth was therefore not at its full defaults: its `SFTTrainer` batches without padding, and 26 % of the positions there were padding, on both sides. The effect was not measured; it probably favours e4b. REPRODUCE no longer says that both libraries ran at their defaults. No figure changes.
