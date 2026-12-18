# XFF Amendment 1: Mixtral's fetch alarm is 3,600 s, and a Mixtral box without a Hugging Face token refuses before the install (2026-12-17, before any run)

Amends [`XFF-PREREG.md`](XFF-PREREG.md) (#2275). Written after the kit's independent review and before any box, any
pre-flight or any measurement. It changes no prediction, bar, verdict rule, fixture or spend figure.

## 1. The Mixtral fetch alarm: 3,000 s -> 3,600 s

The registration's "The boxes and the spend" set the fetch alarm at 3,000 s on Mixtral. The review read the two fetches
the repository records on this card class:
- lane RPF's Mixtral box (`bench/rpf/receipts/rpf-mixtral-5090-r1/README.md`): the fetch of the same 93 GB checkpoint ran
  from 15:46:03Z to 16:29:20Z, about 2,600 s;
- lane XFR's box (`bench/xfr/receipts/xfr-5090-1/README.md`): 57 GB from 15:25:34Z to 15:59:20Z, about 2,030 s, about
  28 MB/s; at that rate 93 GB takes about 3,300 s.

3,000 s would cut a fetch at XFR's rate, which reads as a box without receipts (rc 10) and a strike. **The Mixtral fetch
alarm is 3,600 s** (XFR's own value). OLMoE's stays 1,800 s.

The 2.0 h cap and the worst case (4.00 USD) do not change. The sum the cap must hold on Mixtral: the launcher's boot and
staging (`ssh_ready_s` 420), the install (about 2 minutes on XFR's box; alarm 1,200 s), the premise (under a minute on RPF's
box), the fetch (at most 3,600 s) and two loads with seconds of passes each (RPF's load 44.5 s): about 75 minutes at the
alarm. The cap, not the alarms' sum, still bounds the spend, as registered.

## 2. A Mixtral box without a Hugging Face token refuses before the install

`mistralai/Mixtral-8x7B-Instruct-v0.1` is a gated repository. The controller-side driver (`bench/tc1/tc1_drive.sh`) stages
the token only when it verifies, and otherwise starts the box without one; the fetch would then fail on a paid box after
the install and the premise. Lane RPF's driver refused Mixtral without a token file (`bench/rpf/rpf_drive.sh` 105-107).

**Added refusal:** on a `mixtral` box, the runner refuses with exit 9 before anything is installed unless the staged token
file (`/root/.cache/huggingface/token`) exists and is not empty. The runner never reads or prints the token. OLMoE is not
gated and is unchanged. This is a refusal, not a result (the registration's stop rules), and consumes the run id under the
flicker rule (refused by the box before either process).

## What does not change

The families, the fixture, the measurement, the definitions, the binding checks, the predictions and their verdict rules,
the licences, the run ids, the boxes, the caps, the worst cases (2.40 and 4.00 USD) and the lane ceiling (10 USD).
