# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
# The box that reads the bars of the full pass's gradient check (FULLPASS-PREREG.md, "Amendment 1"). It is the full pass's own body script: this file
# changes what runs after the rows are made, and nothing about how the check runs. bench/tc1/tc1_run.sh sources it under TC1_POS85_BODY.
. $W/fullpass_box.sh

FP_FETCH_S=1500; FP_AFTER_S=300                                     # a host slower than 41 MB/s is given back; the last check ends 5 minutes before the deadline

fp_bar(){ local name=$1 out=$2 room; shift 2                        # NAME FOLDER PROGRAM [ARG ...]: one more look. It stops the box only when it leaves no receipt
  room=$(fp_left); [ $room -gt 0 ] || { fp_stop "no time left for $name"; return 1; }
  mkdir -p $out
  fp_look $name e4b $(( room < FP_GRAD_S ? room : FP_GRAD_S )) "$@" --out $out
  [ -s $out/gradients-e4b.json ] || { fp_stop "$name left no receipt"; return 1; }; }

body_run(){
  fp_stage || return 1
  fp_bar gradients-e4b $FP fullpass_train.py e4b --gradients || return 1
  fp_bar bar-other $FP/other fullpass_bar.py other || return 1
  fp_bar bar-planted $FP/planted fullpass_bar.py planted; }

body_read(){ PYTHONPATH=$FP_KIT $PY_UNS $FP_KIT/bench/fullpass/fullpass_bar.py read $W --out $FP > RESULTS.txt 2>&1; grep "^FULLPASS_BAR " RESULTS.txt | tee -a summary.txt; }
