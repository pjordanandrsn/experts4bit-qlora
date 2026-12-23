### Hold selected offloaded layers in VRAM

An explicit context can keep whole NF4 expert banks on a CUDA device with a supplied byte cap and workspace allowance. Temporary placement is reverted even if a step raises.
