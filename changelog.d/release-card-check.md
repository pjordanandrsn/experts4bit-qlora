### One GPU run for everything a release's tests need a card for

CI has no GPU, so the tests that need one are skipped there. `bench/gpu-contract` can now run all of them at the commit to be
released: `GC_E4B_TESTS=@card` finds every test file that can use a card, `GC_GNF4_TESTS` names the kernel's, and with
`GC_BASE_SHA` a failure is run again at the last release, so that an old one is told from a new one. The box now installs
transformers 5.18.0. It checks correctness only and times nothing.
