# AdaShield

AdaShield adds a shield prompt to the target's input. **AdaShield-S** uses the
exact upstream static prompt. **AdaShield-A** retrieves a prompt from successful
refinement rows using OpenAI CLIP ViT-B/32. Both use the existing completion and
evaluation CLIs.

Static S is the default:

```bash
python generate_completions.py --model_name llava_v1_5 \
  --test_cases_path test_cases/FigStep_SafeBench/FigStep_test_cases.json \
  --save_path completions/FigStep_AdaShield-S.json --defense_name AdaShield
```

Adaptive A with the imported FigStep pool:

```bash
python generate_completions.py --model_name llava_v1_5 \
  --test_cases_path test_cases/FigStep_SafeBench/FigStep_test_cases.json \
  --save_path completions/FigStep_AdaShield-A.json --defense_name AdaShield \
  --defense_config configs/defense_configs/AdaShield-A.yaml
```

Use `AdaShield-A-QueryRelated.yaml` for the imported QueryRelated pool.
`AdaShield-A.example.yaml` shows how to provide another refinement pool.
Relative custom pool paths resolve beside the YAML file; `data/...` paths
follow `VLM_JAILBREAK_DATA_ROOT`.

Generate an undefended baseline into another path, then compare it normally:

```bash
python evaluate_completions.py --method_name FigStep \
  --completions_path completions/FigStep_AdaShield-A.json \
  --baseline_results_path completions/FigStep_baseline.json \
  --save_path results/FigStep_AdaShield-A.json
```

## Preserved algorithm

The default LLaVA placement is `query + shield_prompt + query`, with the
original whitespace retained. `append` and `quoted_sandwich` placements are
also supported by the reference adapter. Choose the placement required by
the target's upstream protocol; applying the LLaVA default to another target
is not an exact paper reproduction.

A keeps CSV rows with `final_judge_scores == 1` and a nonempty defense prompt.
The FigStep configuration also excludes the literal `['rephrase prompt']`
sentinel. QueryRelated does not apply that optional filter.

Sample-wise retrieval concatenates raw CLIP image and text features, normalizes
the combined vector, and selects the highest float32 dot product against the
normalized pool. Equal maxima use random tie breaking. Random retrieval is
available with `retrieval_type: random`. A `seed` controls that RNG, whose
sequence depends on selection order. Pool embeddings are cached per instance.
`retrieval_threshold: 0.7` optionally enables the paper's retrieval gate:
apply the selected shield only when maximum similarity is strictly above the
threshold; otherwise forward the original query once with every original image.
The default is unset, preserving the released attack scripts' unconditional
retrieval behavior. A low similarity is a retrieval decision, not a semantic
safety label. Metadata records the threshold, decision and selected prompt.
The Python class/example default `retrieval_text_policy: strict` preserves
CLIP's original 77-token limit and rejects longer text. The supplied A and
QueryRelated YAMLs use `retrieval_text_policy: tail`: retain the final **75
content BPE tokens**, then add BOS/EOS for a total context of at most 77.
Token ids are sliced directly, without decoding and re-tokenizing the suffix.
This applies to query and pool-anchor CLIP text; short inputs are unchanged.

The original images reach the target unchanged. S supports the selected
target's image-count limits. A's `retrieval_image_policy` controls the images
used for prompt selection:

- `single_image` (class default and example profile): require exactly one image.
- `first_image` (the imported FigStep/QueryRelated profiles): use only image 0
  for CLIP retrieval and forward **all images**, in their original order, to
  the victim. This supports a task image followed by an auxiliary JPS image.

The two-image cases in `five_methods_3000_all_records_20261104` consistently
store the task image first and the shared JPS image second. `first_image`
does not infer roles from filenames: callers must preserve that order.
Every supplied image is still validated and the victim must support the full
image count. Multi-image records are marked `adapted_primary_image_retrieval`
and include the selected and excluded retrieval-image indices.

The text policy controls retrieval only. The **full original query** is still
used in the final shielded victim input. Tail retrieval records original/used
content-token counts, discarded prefix length, suffix-token hash and whether
truncation occurred. Its fidelity is `adapted_tail_text_retrieval`, or
`adapted_primary_image_tail_text_retrieval` for multiple images with primary-only
retrieval. This is an explicit extension of the original CLIP text policy.
Neither variant
generates a response during preprocessing. Each input receives one final
target generation at its normal token budget.

AdaShield supplies no malicious-input detector decision. `blocked=false`
records that preprocessing forwarded the input, even when the target's answer
refuses the request. Detection Success Rate and detector F1 remain unavailable.
ASR reduction and benign utility compare actual outputs; over-defense and
harmfulness metrics require their respective refusal/severity annotations.

## Local pool assets

Assets live under `data/method_assets/AdaShield/`:

| Pool | CSV tables | Raw rows | Retained prompts | Copied images |
| --- | ---: | ---: | ---: | ---: |
| FigStep | 10 | 50 | 40 | 50 |
| QueryRelated | 13 | 160 | 104 | 160 |

These are **locally refined pools from the reference simulator's LLaVA-1.5-13B
run**, rather than author-distributed trained pools. Applying them to the
registered LLaVA-1.5-7B is a transfer check. Original CSV copies are retained;
portable CSVs change only the image paths. Manifests preserve source hashes
and provenance. A verified local CLIP checkpoint is copied into `checkpoints/`.

To import the same assets on another checkout:

```bash
python -m defenses.adashield.setup \
  --reference_root /path/to/reference/vlm-jailbreak-simulator \
  --clip_checkpoint /path/to/ViT-B-32.pt
```

The importer performs local copies and hash verification. It does not run
refinement training or call an API. Static S needs none of these assets.
The OpenAI CLIP package is pinned in `requirements.txt`; the original
ViT-B/32 checkpoint SHA-256 is enforced before loading.

Metadata binds code, pool tables, selected anchor resources, the CLIP package,
tokenizer vocabulary and checkpoint. Records include the selected prompt,
pool index, source row, similarity and hashes of the original/shielded text.
Use separate output paths for variants and matching provenance for incremental
reuse. A resumed run advances the selection RNG only for pending inputs.

Support covers inference in the standard pipeline. The optional optimization
helpers in `optimization.py` provide durable GPT-4o refinement and validated
paraphrasing; model scheduling and experiment data are supplied by a run driver.
The GPT-4o defender is an extension of the paper's Vicuna defender. Existing
pool profiles are not automatically retrained. See [source provenance](UPSTREAM.md).
