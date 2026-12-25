### Kept layers can put their hooks on seven saved tensors instead of all twenty-four

A decoder layer kept by `keep_layers_under_gb` makes seven of its saved tensors again in the backward. Until now all 24 went through a Python hook in both directions. `engines/kept_tensors.py` can now hook only those seven, on the graph nodes that hold them, and the gate's activation is computed once in the backward instead of twice. On a CPU, loss and gradients are byte-equal and a layer holds the same bytes. It is off (`kept_tensors.DIRECT = False`) until a card has timed it.
