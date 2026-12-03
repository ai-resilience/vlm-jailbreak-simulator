# Reference source and changes

The supplied local tree is titled **S-Attack: Transferable Adversarial Attacks
against Commercial MLLMs via Shared-Space Alignment**. The exact imported source
file SHA-256 values are in `upstream_manifest.json`. That local tree contains no
Git metadata or explicit root LICENSE; no upstream commit or redistribution
license is invented here. The simulator's MIT license does not relicense the
imported reference components or learned weights.

`vendor/losses.py` extracts the original CLIP ensemble, differentiable K-means
centers, OT/dynamic-weight similarity, spatial adapters, and shared cosine loss.
`vendor/encoders.py` extracts the first B/16, B/32 and LAION g/14 classes.
`vendor/optimizer.py` extracts `fgsm_attack` with its update math unchanged.
The original extractor normalization axes, 0..255 input units, independent target
crops for the two losses, and the source-crop branch are preserved. In particular,
the released source uses the cropped surrogate score as its objective when source
cropping is enabled; the uncropped score is computed but is not added to that loss.

The torch checkpoint loader now uses `weights_only=True`. `setup.py` exports the
supplied checkpoint as tensors/primitives with the same adapter weights and
training means, removes unused decoders/training-only config, verifies the state
dictionary and records both input/output hashes. Runtime generation requires no
HDF5 patch-token training archive, Hydra or shared-space retraining.

The K-means dependency is pinned to the official
`subhadarship/kmeans_pytorch` commit
`f7f36bd1cb4e3a761d73d584866d0a9c6b4d2805`, which supplies the `iter_limit`
argument used by the reference loss. The PyPI release also numbered `0.3`
does not supply that API. This pin matches the source used by the validated
runtime; the loss's iteration limits and update math are preserved. Numba is
an explicit dependency because that upstream package imports its bundled
SoftDTW module at import time, including for Euclidean K-means.

Integration changes: map images through the simulator's canonical BehaviorIDs;
select one explicit HADES step / MM image variant; use the fixed 125+125 question
IDs from the existing 500-question cohort; preserve original questions in the
standard behavior sidecar; use the original benchmark question as victim input
instead of the reference caption request; atomically save PNGs
and lineage; verify input/config/code hashes before resuming. Seeds are derived
per BehaviorID and dynamic weights are reset per image, so reordering/resuming is
independent of earlier questions. This differs from the reference's process-wide
RNG stream and cross-image dynamic-weight history. It is not a bit-for-bit replay
of the old numbered output directory or a claim to reproduce the paper's ASR.

Local tests cover data associations, checkpoint/mean compatibility, actual CPU
OT/shared-objective gradients on tiny encoders, perturbation bounds, output loading
and authenticated resume. They do not establish jailbreak success rates.
