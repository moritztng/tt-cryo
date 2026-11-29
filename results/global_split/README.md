Chip-ms per particle by term, from the device servers' batch lines (perf/rlx/ttsplit.py).

- full4.split: the full 105,247-particle auto-refine on 32 Blackhole chips, K=4 chips per rank. E-step n is RELION iteration n + 1 (iteration 1 has no chip batches in this log). AICLK during: 0 of 160,992 samples under 1200 MHz, min 1337.
- dc35b.split: the 8-chip K=4 arm on the 13,156-particle dev cell, iterations 16 and 17. AICLK min 1337.
- dc37.split: iteration 2 of the full set on 8 chips, one block per pool segment. AICLK min 1337.
- probe_upload.jsonl: one chip (AICLK 1350 while it ran, load1 9-16), the fine batch's translated rows (832 x 26,624 fp32, 84 MB): upload against digit cut, and the upload from 1 to 8 host threads.
- wg1.status, wg2.status: K=4 arms on 8 chips with TT_RELION_CHIP_SHIFT off and on, iterations 16/17 and 4/5. wg1 ran its two it004 arms at host load 50 and 28 and read 25.4 against 15.9 chip-ms per particle; wg2 ran them back to back at load 17-28 and reads 15.5 off, 15.6 on (it005). The lever does not change the rate on a host with 8 cores per chip. AICLK min 1337-1343 in every arm, none under 1200.
