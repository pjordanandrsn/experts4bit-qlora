# LIN Amendment 2: cost limits, the box plan's third tier, and P5's rule for a part-tested half (before any run)

This amends `LIN-PREREG.md` and Amendment 1. It is pushed alone on `registration/lin` before any kit commit is pushed
or any box exists. No data from this lane exists. The cost changes follow from the launcher's rails at the H100 NVL
price the repository's manifests use (3.50 USD/h). The rule change corrects a reading of P5.

## 1. The pre-flight's worst case is at most 8 USD, not 3

The model download alone is about 1.6 USD at that price. The box's own pre-install fit guard requires 1.77 h of
deadline. So `lin-pre-1`'s worst case is at most 8 USD, and its manifest records 7.9 USD. Its expected cost, about 1 h,
is 3 to 4 USD. Nothing else about the pre-flight changes: it is still read for no prediction.

## 2. Deadlines are capped by the 15 USD rail

- **The cap.** Each box's deadline is the smallest of:
  - 1.3 × its projected time;
  - 6 h;
  - the time the launcher's 15 USD rail allows after the download (about 3.8 h at 3.50 USD/h).
- **Terms, defined now:**
  - **setup:** a box's time before its first process (install, tripwire, download), as the pre-flight measures it.
  - **load:** a process's time that is neither a training step nor an evaluation.
  - **The trainer evaluates 6 times** per process: at steps 0, 50, 100, 150 and 200, and once at the end. So the
    per-process time is T = load + 200 × step + 6 × eval, replacing Amendment 1's count of 5.
  - **A box running n processes** has projected time setup + n·T.
- **The plan, replacing Amendment 1's two tiers.** With C the cap above divided by 1.3:
  - 3 boxes (one per seed, n = 12) if setup + 12T ≤ C;
  - else 6 boxes (each seed split into ranks {2, 4} and {8, 16}, n = 6) if setup + 6T ≤ C;
  - else 12 boxes (one rank per box, n = 3) if setup + 3T ≤ C;
  - else the lane stops, and a further amendment is needed.

  All three draws of a rank stay on one box in every tier, so P6 is read within a box.
- **The run id** carries the rank set (`lin-s<seed>-r24-…`, `lin-s<seed>-r816-…`, `lin-s<seed>-r2-…`), because the
  box's driver passes no lane variables.
- **The lane's total worst case** is reported before launch. If it exceeds what the day's rail has left, the boxes run
  over more than one day, seed 0's boxes first.

## 3. P5: a half with an untested comparison

Each half of P5 is a conjunction:
- r = 2: both fan-in draws read DIFFERENT with Δ > 0;
- r = 16 against r = 2: |Δ| is smaller for each fan-in draw.

**A half is FALSIFIED if any comparison in it that was tested fails.** It is UNTESTED only if none of its tested
comparisons fails and at least one is untested (for example, through a DIVERGED arm). It is HELD if every comparison
is tested and passes. P5 as a whole is FALSIFIED if either half is FALSIFIED, UNTESTED if neither is falsified and
either is untested, and HELD if both hold.

## 4. DIVERGED, stated as implemented

A DIVERGED arm:
- its P4 entry reads DIVERGED;
- its P7 entry stays in the REPORTED table and is marked DIVERGED;
- the rest is as Amendment 1 states.
