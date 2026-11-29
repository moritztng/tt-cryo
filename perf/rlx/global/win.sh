# win.sh (sourced): inwin is true inside, or 15 min ahead of, any line of HOLDER.windows that is not CLOSED EARLY.
inwin() { local now=$(date +%s) n a b rest
  while read -r n a b rest; do case "$a" in 20*T*Z) ;; *) continue;; esac; case "$rest" in *"CLOSED EARLY"*) continue;; esac
    [ $now -ge $(($(date -d $a +%s) - 900)) ] && [ $now -lt $(date -d $b +%s) ] && return 0
  done < $HOME/fleet/HOLDER.windows; return 1; }
