# Amendment 11 to lane DNM's plan: two tests once more

**Written on 2026-12-29, before the two boxes that it is for (`dnm-5090-12` and `dnm-5090-13`).** The tenth box, for [Amendment 9](DNM-AMENDMENT-9.md), and the eleventh, for [Amendment 10](DNM-AMENDMENT-10.md), measured nothing. Each had two machines:

| box | machine | why it ended |
|---|---|---|
| tenth | first | refused at the door: others kept 19 of its cores busy, and 12 are allowed |
| tenth | second | cloning e4b took 110 s, and then the packages came at about 7 MB/s. After 600 s, the limit for the install, they were downloaded and pip had just begun to install them. On the boxes before, the whole install took 64 to 168 s |
| eleventh | first | refused at the door: its network was below the floor |
| eleventh | second | refused before anything was sent there: the model's files came at 8 MB/s, and 20 are asked for |

No model was loaded on any of them, no training ran and no number was read. Both plans allow one replacement, and that is used.

**So both tests are asked for once more:** Amendment 9's on `dnm-5090-12`, and Amendment 10's on `dnm-5090-13`. Their questions, runs, verdicts, bounds and forecasts stay as they are, with the same commits. What changes:

- The install may take 900 s.
- For Amendment 9's test nothing is begun with less than 2,400 s left at the door. It was 2,100. Amendment 10's keeps its 2,700.
- **Up to three machines that are refused before anything of ours ran may be replaced,** for each test. Such a machine has shown nothing of what is asked, so it can't sway the answer. Machines that ran an earlier box of this lane to its end are taken first.

Once anything of ours ran, the install included, there is no other try without a new amendment.
