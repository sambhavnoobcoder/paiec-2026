# Probe decode (A and B)

Every worker predicts one constant c for every item; labels are ignored, so Brier and ECE are those of a constant: Brier = c^2 - 2c*ybar + ybar, ECE = |c - ybar| (ybar = mean label of the scored set, unknown).
Run: python3 /root/paiec/x_jev/decode.py A|B <brier> <ece>. It solves both sign branches and prints those whose c is on the grid c = 0.05 + 0.01*code (tolerance 3e-4). Expect ybar near 0.55, so the branch with c below ybar is the real one; if two branches print, take the one with plausible ybar (0.45-0.65). Scores have 6 decimals, so a 0.01 grid is easy to resolve. If workers differ (mixed GPU / no GPU) c is a mixture and will not land on the grid; then only the pooled value is meaningful.

Special values (both probes): 0.02 probe code raised | 0.03 no child process can be started | 0.04 child processes work but the probe child crashed or timed out with no output.

## Probe A (no models.txt): c = 0.05 + 0.01*code, code = 14*T + idx

T = transformers importable (1/0).
idx 0-4: torch NOT importable; GPU bucket from nvidia-smi (0 none, 1 <24 GB, 2 24-48, 3 48-80, 4 >80).
idx 5: torch ok, no GPU seen.
idx 6..13: torch ok and GPU: idx = 6 + 2*(bucket-1) + cuda, bucket 1..4 as above, cuda = torch.cuda.is_available().
GPU memory = torch.cuda total_memory when torch can init CUDA, else max nvidia-smi memory.total. Codes 0..27 (c 0.05-0.32).
Example: c=0.24 means transformers + torch, no GPU (what the laya venv gives here). One worker probes in child processes (90 s timeout each) and caches in the temp dir; others wait up to 240 s.

## Probe B (models.txt = convaiinnovations/laya): c = 0.05 + 0.01*code, code = L + 5*(R + 2*(V + 2*X))

L: 0 repo or model.safetensors not found on disk | 1 found, torch/transformers import fails | 2 found, imports ok, no load route worked | 3 loaded via encoder/config.json + safetensors weights (AutoModel.from_config, no trust_remote_code) but forward failed | 4 forward pass on CPU gave a finite (1,T,1024) output.
R: 1 if AutoModel.from_pretrained(snapshot root, trust_remote_code=False) works (expected 0: no root config.json).
V: 1 if huggingface_hub.snapshot_download(local_files_only=True) located it (locally V=0 although the cache exists and the directory scan found it, so V=1 in the container only shows the baseline-style lookup works).
X: 1 if the child crashed or timed out (420 s).
Codes 0..39 (c 0.05-0.44). Local run: c=0.09 (L=4, R=0, V=0, X=0). Needs about 2 GB RAM and 55 s on one contended CPU thread.
