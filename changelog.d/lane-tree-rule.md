### Lanes that change no package file are read for the tree their box installed

`AGENTS.md` section 10 now says when a package change that lands before a lane's
pull request voids its run. It does when the lane itself changes the package, as
before. A lane that changes no package file keeps its run if its registration
named the package tree before any data and every box installed that tree. Its
results and claims then speak of that tree only. This holds only for
registrations pushed after the rule is on `main` that say so.
