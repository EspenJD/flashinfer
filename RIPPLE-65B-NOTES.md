# Ripple-65B notes: branch `ripple-65b-maxq-final`

This branch holds b12x kernel changes for serving
[notSnix/Ripple-65B-Preview-MXFP8-GPTQ](https://huggingface.co/notSnix/Ripple-65B-Preview-MXFP8-GPTQ)
on one NVIDIA RTX PRO 6000 Blackwell card with NVIDIA Flare. It was tuned on the RTX PRO 6000 Blackwell Max-Q Workstation Edition (300 W).
The branch `ripple-65b-ws-final` holds the same kind of work tuned on the Workstation Edition (450 W) card.

- Paired Flare branch: `ripple-65b-maxq-final` in
  [net-snix/spark-local-inference](https://github.com/net-snix/spark-local-inference).
- Base: [local-inference-lab/flashinfer](https://github.com/local-inference-lab/flashinfer) at
  `1f8ed8a3c46e27d03cff54e08f23e9bc50476d57`, the commit NVIDIA Flare pins.
- All changes are in `flashinfer/experimental/b12x/`. The 18 commits were first made on a copy of
  the installed b12x package (identical to the base in every shared file) and replayed here with
  their original authors, dates and messages.
- Main changes: a fused MXFP8 weight-only (A16) GEMM that decodes weight tiles in registers, a swap
  A16 backend for small row counts, programmatic dependent launches for decode-size GEMMs and the
  split-K sum, decode attention tuning for GQA groups and sliding windows at small verify batches,
  prefill weight expansion that overlaps the next slice with the current GEMM, and recorded
  kernel selections (pin files) for repeatable exports.

## Modified files (Apache-2.0, section 4(b))

Snix changed or added these files in November 2026. The git history shows every change.

- changed `flashinfer/experimental/b12x/_lib/dense_gemm/kernel.py`
- changed `flashinfer/experimental/b12x/attention/paged_decode/_tuning.py`
- changed `flashinfer/experimental/b12x/gemm/blockscaled/_dequant.py`
- added `flashinfer/experimental/b12x/gemm/blockscaled/_fused.py`
- added `flashinfer/experimental/b12x/gemm/blockscaled/_fused_tuning.py`
- changed `flashinfer/experimental/b12x/gemm/blockscaled/_preparation.py`
- changed `flashinfer/experimental/b12x/gemm/blockscaled/_reduce.py`
- added `flashinfer/experimental/b12x/gemm/blockscaled/_swap.py`
- added `flashinfer/experimental/b12x/gemm/blockscaled/_swap_tuning.py`
- changed `flashinfer/experimental/b12x/gemm/blockscaled/_tuning.py`
- added `flashinfer/experimental/b12x/preparation/_pins.py`

## Credits

- The FlashInfer authors and contributors ([flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)).
- Local Inference Lab for b12x and this fork base
  ([local-inference-lab/flashinfer](https://github.com/local-inference-lab/flashinfer)).
- The NVIDIA Flare authors and contributors, for the serving stack these kernels plug into.
- ricursiveAI for Ripple-65B-Preview and its DFlash2 draft model.

## License

Apache License 2.0, the same as upstream. `LICENSE`, `NOTICE` and `licenses/` are unchanged.
