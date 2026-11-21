# Defenses

Defense implementations live beside the attack packages and are selected in
the existing completion CLI. `load_defense()` resolves YAML through a lazy
registry. A defense implements input preflight, optional asset preparation,
provenance, and `apply_input(text, images, target)`. `validate_target(model_config)`
can reject unsupported targets before loading weights.

The result contains `blocked`, optional transformed `text`/`images`, an optional
final `response` or blocked `default_response`, and detector `meta`. A defense
can query the loaded target internally. The runner returns a blocked response
without querying the original input; an allowed input with no supplied final
response receives one downstream target query. It retains the original
`test_case` so defended and undefended records can be compared by the evaluator.

## Package layout

Keep shared code at the top level and each defense's implementation, helpers
and provenance together in its own package:

```text
defenses/
├── __init__.py           # Lazy registry and config loading
├── base.py               # Common defense interface
├── inference.py          # Shared target routing and call accounting
├── README.md
├── jailguard/
│   ├── __init__.py       # Public JailGuardDefense export
│   ├── defense.py
│   ├── image_mutations.py
│   ├── similarity.py
│   ├── utils.py
│   ├── README.md
│   └── UPSTREAM.md
├── cider/               # Diffusion and encoder-based detector
│   ├── defense.py
│   ├── encoder.py
│   ├── detection.py
│   ├── denoising.py
│   ├── denoiser.py
│   ├── guided_diffusion/
│   ├── setup.py
│   └── ...
├── adashield/           # Static and adaptive shield prompts
│   ├── __init__.py
│   ├── defense.py
│   ├── setup.py
│   ├── README.md
│   └── UPSTREAM.md
├── asd/                 # Protective image overlay and safety prompt
│   └── ...
└── vlmshield/           # CLIP features and released MLP input detector
    ├── __init__.py
    ├── defense.py
    ├── features.py
    ├── setup.py
    ├── README.md
    ├── UPSTREAM.md
    └── LICENSE
```

YAML settings remain in `configs/defense_configs/<Method>.yaml` beside the
other project configurations. Model weights and datasets remain outside the
implementation package.

To add another method, create `defenses/<method>/`, implement `BaseDefense`,
export its class in the package initializer, register it in `DEFENSE_REGISTRY`,
and add its YAML configuration. Helpers used by only one method belong in that
method's package. Add shared modules when multiple implementations need them.

| Defense | Supported target | Input | Setup and usage |
| --- | --- | --- | --- |
| JailGuard | Registered targets | One or more images; joint mutation variants | [JailGuard](jailguard/README.md) |
| CIDER | Registered targets; fixed LLaVA-1.5-7B detection encoder | One or more images; block if any image is detected | [CIDER](cider/README.md) |
| AdaShield-S | Registered targets; placement configurable | Target's image limits | [AdaShield](adashield/README.md) |
| AdaShield-A | Registered targets; placement configurable | Imported profiles retrieve with image 0 and final 75 content tokens; forward full text/all images | [AdaShield](adashield/README.md) |
| AsD | Registered targets; released patch transfers across targets | One or more images; patch geometry must fit every image | [AsD](asd/README.md) |
| VLMShield | Registered targets; independent CLIP detector | Zero or more images; supplied profile scores image 0, forwards all on a pass | [VLMShield](vlmshield/README.md) |

The selected target's image limits still apply. Two-image inputs can use the
registered Qwen3-VL targets. Image order is preserved. JailGuard uses eight
joint variants, not eight requests per image. CIDER scores each image with the
full question and combines decisions with OR. VLMShield's supplied profile uses
`detection_image_policy: first_image` to score only the primary image with the
full question; `any_image` restores the OR policy and remains its Python class
default. Both detectors forward the original image list when allowed. AsD patches each image and adds its safety
prompt once. CIDER reuses a LLaVA-1.5 victim's encoder or loads a separate pinned
LLaVA-1.5-7B detector for another victim; it does not substitute that victim's
features into the CIDER detector.

Multi-image results carry `algorithm_fidelity: adapted_multi_image`,
`image_count`, `multi_image_policy` and image-level provenance. Their detection
rates and false-positive rates must be measured under this extension. Single-image
transforms and decision rules retain the original parameters. AdaShield-A's
imported profiles use `retrieval_image_policy: first_image`, selecting a prompt
from the primary image while preserving auxiliary JPS images for the victim.
Its class/example default `single_image` retains the original cardinality guard.
The supplied profiles use `retrieval_text_policy: tail`, retaining the last 75
content tokens plus BOS/EOS for CLIP retrieval and preserving the full victim
query. The class/example `strict` text policy retains the 77-token error.

AdaShield and AsD are input modifiers, so they supply no detector decision. The
evaluator reports ASR/utility comparisons and leaves detector metrics unavailable.
Each loaded defense also receives its YAML `config_path` for resolving
configuration-relative resources.
