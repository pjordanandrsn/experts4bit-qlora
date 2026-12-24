### Lanes that change no package file are read for the tree their box installed

`AGENTS.md` section 10 now says when a package change that lands before a lane's
pull request voids its run. It does when the lane itself changes the package, as
before. A lane that changes no package file keeps its run if the tree its box
installed is on `main`'s history, and its RESULTS file lists the package changes
since. This holds only for registrations pushed after 2026-12-24 that say so.
