### Lane RGP registered: is `route_group=4` the ungrouped layer-major step to the byte on a card, and is it faster? (#2333)

- `bench/rgp/RGP-PREREG.md` fixes the question before any data: on Qwen3-30B-A3B with offloaded experts, P140's recipe and one
  RTX 5090, whether `layer_major_step(..., route_group=4)` equals `moe_group=1` in every loss, gradient, route and final adapter
  (P1), and what it saves beside `E4B_ROUTE_PLAN_REUSE=1` (P2: both draws at least 1.03 licensed, both under 1.01 falsified, anything
  else too small to call). A speed is claimed only from a box that reads both.
- No default is registered. No run has happened; none is authorized until #2333 carries an owner line.
