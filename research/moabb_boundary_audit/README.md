# Independent algorithm audit — 2026-12-13

Related upstream PR: https://github.com/NeuroTechX/moabb/pull/1420

Source PR head at archival time: `7e212ca40e01e4d7e3d4531cae7a4cfafd2b71cd`.

1,000 random cases, 5,023 folds, 463,272 epoch/fold memberships; exact agreement with previous algorithm and dense oracle. Synthetic NumPy 2.3.5 CPU timings exclude parsing; no full native CI or EEG preprocessing leakage guarantee.

## Original evidence

`audit.py` and `results.json` preserve the exact bytes of the local audit archive. The original script contains an absolute output path. Run a temporary copy with only that path changed, to avoid overwriting recorded results:

```bash
cd research/moabb_boundary_audit
sha256sum -c SHA256SUMS
python - <<'PY'
from pathlib import Path
p = Path("audit.py")
s = p.read_text().replace("/mnt/data/moabb_boundary_audit/results.json", "reproduced.json")
Path("reproduce_local.py").write_text(s)
PY
python reproduce_local.py
```

Timing values may vary by hardware and runtime. Original results are not regenerated on upload. This fork-only research branch intentionally keeps raw research files out of the upstream PR diff. No maintainer acceptance or merge is implied.
