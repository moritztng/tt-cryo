#!/bin/bash
# Hold waiting chains until another row's status file shows a line, or a deadline (D171: an order between rows that
# poll one chip set needs a gate, a lease race gives arrival order). The chains must be between arms: they are stopped.
# gate.sh UNTIL_UTC FILE FROM_LINE PATTERN PGID...
until=$(date -d "$1" +%s); f=$2; from=$3; pat=$4; shift 4
for g in "$@"; do kill -STOP -- -$g; done
while [ $(date +%s) -lt $until ] && ! tail -n +$from "$f" | grep -q "$pat"; do sleep 5; done
for g in "$@"; do kill -CONT -- -$g; done
echo "$(date -u +%FT%TZ) gate open: $(tail -n +$from "$f" | grep -m1 "$pat" | cut -c1-80)" >> $HOME/rlx-iter2/runs/status
