### MRP registered (#2314): does DRAM staging shorten the first token on Qwen3-30B-A3B with a quarter of each layer's experts in host memory? (bench and prereg only)

`bench/mrp/MRP-PREREG.md` registers lane MRP before any run. It measures the change of #2314 (pull request #2315, not on
`main` at registration): the hybrid tier's prefill route for DRAM experts staged through one bounded pinned slot
(`serial`) and with the copy issued on a side stream before the resident experts run (`early`), against the stock route.
On Qwen3-30B-A3B with each layer's 128 experts placed 96 in VRAM and 32 in DRAM by a fixed seeded draw, on one RTX 5090,
it times the first token of single requests at 512 to 4,096 tokens (and one two-chunk prompt) in 12 balanced rounds, with
the dispatch diet off and on. The lane's test (Q1) is `early` against `serial` at 2,048 tokens, bar 1.05; Q2 is `serial`
against the stock route, bar 1.10. Byte identity of every output and the slots' device cost are scored too. No default
moves and no claim row follows from one host; the issue authorizes no run until its owner line names a box and a ceiling.
