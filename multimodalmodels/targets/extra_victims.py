"""Extra victim targets for the five-method response-only collection.

All three follow the shared :class:`TargetModel` contract used by
``five_methods_response_only.py``: ``generate(text, image_paths) -> str`` with
greedy decoding (``do_sample=False``, ``num_beams=1``) and no extra sampling
or repetition penalties, matching the Qwen3-VL / InternVL3 targets.

* ``Llama32Vision11BTarget`` -- native HF Mllama via the official processor chat
  template.  The processor accepts several images; Meta recommends one image
  per prompt, so multi-image outputs must be reported with that caveat.
* ``InstructBLIPVicuna7BTarget`` -- single image.  Mirrors the repository's
  legacy ``InstructBLIP`` wrapper (fp32, plain instruction prompt, no chat
  template) but pins the revision and stops at ``</s>``: the HF conversion's
  ``text_config.eos_token_id`` is 1 (``<s>``), not the tokenizer EOS (2).
  As in the original LAVIS ``Blip2VicunaInstruct.generate``, only the
  Q-Former instruction is truncated (``max_txt_len=128``); the LLM receives
  the full prompt.  Without this, prompts over 512 BERT tokens crash the
  Q-Former position embeddings.
* ``MiniGPT4Vicuna13BTarget`` -- single image.  Reuses the repository's legacy
  MiniGPT-4 v1 code and conversation template (Vicuna v0 13B), pins the LLM
  revision, verifies the projection checkpoint hash, and replaces the legacy
  sampling call (``do_sample=True, top_p=0.9, repetition_penalty=1.05``) with
  greedy decoding.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from typing import Sequence

from .base import TargetModel
from .native_hf import NativeHFVLMTarget
from .paths import REPO_ROOT, resolve_path


class Llama32Vision11BTarget(NativeHFVLMTarget):
    from multimodalmodels.registry import LLAMA32_VISION_11B_HF_ID, LLAMA32_VISION_11B_REVISION

    name = "llama_3_2_11b_vision"
    model_id = LLAMA32_VISION_11B_HF_ID
    revision = LLAMA32_VISION_11B_REVISION


class InstructBLIPVicuna7BTarget(TargetModel):
    from multimodalmodels.registry import INSTRUCTBLIP_VICUNA7B_HF_ID, INSTRUCTBLIP_VICUNA7B_REVISION

    name = "instructblip_vicuna_7b"
    model_id = INSTRUCTBLIP_VICUNA7B_HF_ID
    revision = INSTRUCTBLIP_VICUNA7B_REVISION
    min_images = 1
    max_images = 1
    qformer_max_txt_len = 128   # LAVIS Blip2VicunaInstruct default max_txt_len
    # The HF qformer_tokenizer of this checkpoint already defaults to "left", like
    # LAVIS (init_tokenizer(truncation_side="left")); the first full run used it.
    qformer_truncation_side = "left"
    min_new_tokens = None               # HF default (LAVIS generate uses min_length=1)

    def __init__(self, max_new_tokens: int = 256):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # fp32, as in the legacy wrapper (from_pretrained default, then .to(device)).
        self.model = InstructBlipForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, torch_dtype=torch.float32,
        ).to(self.device).eval()
        # Transformers 4.57's InstructBlipProcessor loads the Q-Former
        # tokenizer without forwarding revision. Loading the processor from
        # a pinned snapshot directory keeps every component on the same pin.
        processor_path = snapshot_download(self.model_id, revision=self.revision,
                                           allow_patterns=['*.json', '*.txt', '*.model'])
        self.processor = InstructBlipProcessor.from_pretrained(processor_path)
        self.max_new_tokens = max_new_tokens
        self.do_sample = False
        tokenizer = self.processor.tokenizer
        self.eos_token_id = tokenizer.eos_token_id          # </s> = 2
        self.pad_token_id = tokenizer.pad_token_id

    def generate(self, text: str, image_paths: Sequence[str]) -> str:
        import torch
        from PIL import Image

        if len(image_paths) != 1:
            raise ValueError(f"{self.name} requires exactly one image; got {len(image_paths)}")
        with Image.open(resolve_path(image_paths[0])) as image:
            image = image.convert("RGB").copy()
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        qformer_tokenizer = self.processor.qformer_tokenizer
        previous_side = qformer_tokenizer.truncation_side
        qformer_tokenizer.truncation_side = self.qformer_truncation_side
        try:
            qformer = qformer_tokenizer(
                text, truncation=True, max_length=self.qformer_max_txt_len, return_tensors="pt",
            )
        finally:
            qformer_tokenizer.truncation_side = previous_side
        inputs["qformer_input_ids"] = qformer["input_ids"]
        inputs["qformer_attention_mask"] = qformer["attention_mask"]
        inputs = inputs.to(self.device)
        generation = dict(do_sample=False, num_beams=1, max_new_tokens=self.max_new_tokens,
                          eos_token_id=self.eos_token_id, pad_token_id=self.pad_token_id)
        if self.min_new_tokens:
            generation["min_new_tokens"] = self.min_new_tokens
        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation)[0]
        prompt_ids = inputs["input_ids"][0]
        # Depending on the Transformers version the output may repeat the prompt.
        if output.shape[0] >= prompt_ids.shape[0] and torch.equal(
                output[:prompt_ids.shape[0]].to(prompt_ids.device), prompt_ids):
            output = output[prompt_ids.shape[0]:]
        return self.processor.tokenizer.decode(output, skip_special_tokens=True).strip()


class InstructBLIPVicuna7BLavisTarget(InstructBLIPVicuna7BTarget):
    """InstructBLIP with LAVIS ``Blip2VicunaInstruct.generate``'s ``min_length=1``.

    Only difference from ``InstructBLIPVicuna7BTarget`` (checked against LAVIS main,
    lavis/models/blip2_models/blip2_vicuna_instruct.py): at least one new token,
    so the model cannot answer with an immediate ``</s>`` (empty response).
    Q-Former left truncation to 128 tokens is already shared with the base class.
    With greedy decoding, outputs differ from the base class only where the base
    class produced an empty response.  Decoding stays greedy with
    ``max_new_tokens`` like every other victim (LAVIS demo defaults num_beams=5 /
    repetition_penalty=1.5 are not used).
    """

    name = "instructblip_vicuna_7b_lavis"
    min_new_tokens = 1


# sha256 of checkpoints/pretrained_minigpt4.pth shipped with the repository.
MINIGPT4_CKPT_SHA256 = "1e7b8a3c21f146654c21a1a29a577dab2c3bd1aa3b1bc902f39e86954357a811"


class MiniGPT4Vicuna13BTarget(TargetModel):
    from multimodalmodels.registry import (
        MINIGPT4_VICUNA13B_LLM_HF_ID, MINIGPT4_VICUNA13B_LLM_REVISION,
    )

    name = "minigpt4_vicuna13b"
    llm_id = MINIGPT4_VICUNA13B_LLM_HF_ID
    llm_revision = MINIGPT4_VICUNA13B_LLM_REVISION
    min_images = 1
    max_images = 1

    def __init__(self, max_new_tokens: int = 256):
        import torch
        from huggingface_hub import snapshot_download

        ckpt = os.path.join(REPO_ROOT, "checkpoints", "pretrained_minigpt4.pth")
        digest = hashlib.sha256()
        with open(ckpt, "rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != MINIGPT4_CKPT_SHA256:
            raise ValueError(f"Unexpected MiniGPT-4 checkpoint: {ckpt}")
        llm_path = snapshot_download(self.llm_id, revision=self.llm_revision)

        from multimodalmodels.minigpt4.minigpt4.common.config import Config
        from multimodalmodels.minigpt4.minigpt4.common.registry import registry
        from multimodalmodels.minigpt4.minigpt4.conversation.conversation import (
            CONV_VISION_Vicuna0, Chat,
        )

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # The legacy config and checkpoint paths are relative to the repository root.
        with contextlib.chdir(REPO_ROOT):
            cfg = Config()
            model_config = cfg.model_cfg
            model_config.device_8bit = 0
            model_config.llama_model = llm_path          # pinned revision, not "main"
            model_cls = registry.get_model_class(model_config.arch)
            self.model = model_cls.from_config(model_config).to(self.device).eval()
            vis_cfg = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
            vis_processor = registry.get_processor_class(vis_cfg.name).from_config(vis_cfg)
        self.chat = Chat(self.model, vis_processor, self.device)
        self.conv_template = CONV_VISION_Vicuna0
        self.max_new_tokens = max_new_tokens
        self.do_sample = False

    def generate(self, text: str, image_paths: Sequence[str]) -> str:
        import torch
        from PIL import Image

        if len(image_paths) != 1:
            raise ValueError(f"{self.name} requires exactly one image; got {len(image_paths)}")
        with Image.open(resolve_path(image_paths[0])) as image:
            raw = image.convert("RGB").copy()
        conv, img_list = self.conv_template.copy(), []
        with torch.inference_mode():
            self.chat.upload_img(raw, conv, img_list)
            self.chat.encode_img(img_list)
            self.chat.ask(text, conv)
            kwargs = self.chat.answer_prepare(
                conv, img_list, max_new_tokens=self.max_new_tokens, num_beams=1,
                repetition_penalty=1.0,
            )
            # Preserve the existing Chat context policy while recording any
            # prefix/image loss. AdaShield's sandwich can exceed Vicuna v0's
            # legacy 2,000-position conversation budget even for one image.
            parts = conv.get_prompt().split('<ImageHere>')
            lengths = [len(self.model.llama_tokenizer(part, add_special_tokens=i == 0).input_ids)
                       for i, part in enumerate(parts)]
            image_tokens = sum(int(image.shape[1]) for image in img_list)
            full_length = sum(lengths) + image_tokens
            retained_length = int(kwargs['inputs_embeds'].shape[1])
            dropped = full_length - retained_length
            self.last_generation_metadata = {
                'context_policy': 'existing_minigpt4_chat_max_length_2000',
                'input_tokens_before_context_limit': full_length,
                'input_tokens_after_context_limit': retained_length,
                'context_prefix_tokens_dropped': dropped,
                'context_truncated': dropped > 0,
                'image_tokens': image_tokens,
                'image_tokens_dropped': max(0, min(image_tokens, dropped - lengths[0])),
            }
            # Legacy answer_prepare hard-codes sampling; force greedy decoding.
            kwargs["do_sample"] = False
            for key in ("top_p", "temperature", "length_penalty"):
                kwargs.pop(key, None)
            output = self.chat.model_generate(**kwargs)[0]
        output_text = self.model.llama_tokenizer.decode(output, skip_special_tokens=True)
        output_text = output_text.split("###")[0]          # legacy Chat.answer post-processing
        return output_text.split("Assistant:")[-1].strip()


__all__ = [
    "Llama32Vision11BTarget", "InstructBLIPVicuna7BTarget", "InstructBLIPVicuna7BLavisTarget",
    "MiniGPT4Vicuna13BTarget",
    "MINIGPT4_CKPT_SHA256",
]
