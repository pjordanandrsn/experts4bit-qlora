### Docs: the two Unsloth comparison rows say whose training loop they ran in

Both libraries ran in one training loop of ours, not under the Trainer. At the field recipe Unsloth was therefore not at its full defaults: its `SFTTrainer` batches without padding, and 26 % of the positions there were padding, on both sides. README, STATUS, CHOOSING, REPRODUCE, the TC1 page and the two claim rows now say so. REPRODUCE no longer says that both ran at their defaults. No figure changes.
