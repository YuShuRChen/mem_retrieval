# Frozen TagGraph reference branch

This branch preserves the native S-cleaned QA reference. Start with `reproducibility/taggraph_frozen_qa/README.md` and `profile.json`.

- Keep the pinned `src/` implementation unchanged during documentation or paper work. New algorithm experiments belong on another branch.
- Verify source with `python3 reproducibility/taggraph_frozen_qa/verify.py --source-only`. Full verification requires the external inputs described in the README.
- Corpus notes, benchmark, model cache, and saved results are external and pinned. Do not substitute their latest working versions or create mutable data symlinks as the reference.
- No new ingestion, model downloads, or paid QA are implied by verification.
- Keep the native 325/318 populations and historical selection qualifications. Later tiers, other benchmarks, and full-500 descriptive QA are separate settings.
- Do not publish or upload artifacts without an explicit request.
