# PR 11608 — Worker preparation and the process submission gate

Base 4fcbae0d9e6fc2e1383c0540ed711b48dcee694b; head 2a0f73024fce1c6bce84601361b3276298205e02. The input latent, upstream native output, four candidate outputs and raw synchronized single-rank samples are included for each run. All use the tiny float32 Hunyuan decoder, with pinned weight and input hashes.

In prepared-a2, VaeTileRuntime registers the decoder, assigns a budget, closes admission, and prepares the eager backend before execution. K=1/2/4 all select N=1, as recorded in admission.json. Outputs match both upstream and the same-process native path exactly in this run. This validates the preparation handoff with actual Ascend execution. The CPU suite separately exercises the process-owned async output drain, failed cleanup, concurrent submissions, multi-runner budgets and weight replacement.

The unprepared-a2 control uses a new process for each checkout. Candidate native versus upstream native itself varies by 8.1614e-5 in this run and does not meet the strict atol=1e-5, rtol=1e-4 check. The K=1/2/4 outputs show that same difference. The failed comparison is preserved. A tiny synthetic latent and a serial backend cannot establish optimal stream counts, end-to-end performance or general model quality.
