#!/bin/bash
# Hosted-pattern comparison: v2 (shipped in 1023571) vs v3 scheduler; mock replay with real latencies, TS-scaled.
cd /root/paiec/x_api
port=18782
TS=${TS:-0.2}
MOCK_LAT_FILE=tests/lat_batch_medium.json MOCK_LAT_SCALE=$TS python3 tests/mock_anthropic.py $port replay > tests/mock_hosted.log 2>&1 &
mp=$!
sleep 4
D2=(/root/paiec/x_opus4/truth.json "/root/paiec/x_opus4/out/*.json")
LK=(/root/paiec/x_opus5/truth.json "/root/paiec/x_opus5/out/*.json")
run() { python3 tests/test_hosted.py "$@" 2>&1 | grep -v "^\[judge\]" >> tests/hosted_cmp.log; }
run build_v2t "${D2[@]}" v2-dev2 10 $port pair 16 $TS nat
run build_v3t "${D2[@]}" v3-dev2 15 $port pair 16 $TS nat,ext
run build_v3t "${D2[@]}" v3-dev2 15 $port shuffle 16 $TS nat
run build_v3t "${LK[@]}" v3-lock 15 $port pair 16 $TS nat,ext
run build_v2t "${D2[@]}" v2-dev2 10 $port shuffle 16 $TS nat
kill $mp
echo done >> tests/hosted_cmp.log
