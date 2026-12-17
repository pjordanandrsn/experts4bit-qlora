### One feature, one pull request (AGENTS.md section 10)

A new feature's change and every lane that measures it now ship in one pull request: the change, each lane's
registration, amendments and harness, then its receipts, RESULTS and any granted claim rows. A lane on code already on
`main` is one pull request, opened after its run. There are no separate lane or results pull requests. Precedence still
comes from the protected `registration/<lane>` branch, where each registration and amendment is pushed alone before any
data. A feature pull request whose boxes have run merges before any other package change lands, or its lanes re-run on a
spare.
