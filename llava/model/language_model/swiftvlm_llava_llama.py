#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
#
#    SwiftVLM: LLaVA-1.5 with SwiftVLM prefill pruning. Same as `llava_llama.py`, except that the
#    language model is `SwiftLlamaModel` (research version: `fastv_llava_llama.py` importing
#    `FastVLlamaModel` from `unzip_kvcache.py`).


from typing import Optional, Union

import torch
import torch.nn as nn

from transformers import LlamaConfig, LlamaForCausalLM
from transformers.generation.utils import GenerateOutput

from llava.constants import IMAGE_TOKEN_INDEX

from ..llava_arch import LlavaMetaModel
from .llava_llama import LlavaConfig, LlavaLlamaForCausalLM
from .swiftvlm_kvcache import SwiftLlamaModel, SwiftVLMConfig


class SwiftVLMLlavaLlamaModel(LlavaMetaModel, SwiftLlamaModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(SwiftVLMLlavaLlamaModel, self).__init__(config)


class SwiftVLMLlavaLlamaForCausalLM(LlavaLlamaForCausalLM):
    """`LlavaLlamaForCausalLM` whose language model runs SwiftVLM in the prefill stage.

    Not registered with `AutoModelForCausalLM`; load it through
    `llava.model.builder.load_pretrained_model(..., method="swiftvlm")`.
    """

    config_class = LlavaConfig

    def __init__(self, config):
        # Same as LlavaLlamaForCausalLM.__init__ with SwiftVLMLlavaLlamaModel as the backbone.
        super(LlamaForCausalLM, self).__init__(config)
        self.model = SwiftVLMLlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @property
    def swiftvlm_config(self) -> SwiftVLMConfig:
        return self.model.swiftvlm_config

    def set_swiftvlm_config(self, cfg: SwiftVLMConfig) -> None:
        self.model.set_swiftvlm_config(cfg)

    def _check_swiftvlm_inputs(self, inputs: torch.Tensor, images: Optional[torch.Tensor]) -> None:
        cfg = self.model.swiftvlm_config
        if images is None:
            raise ValueError("SwiftVLM requires an image.")
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] != 1:
            raise ValueError("SwiftVLM supports exactly one image per sample (images of shape [1, 3, H, W]).")
        if inputs is None or inputs.ndim != 2 or inputs.shape[0] != 1:
            raise ValueError("SwiftVLM supports batch size 1 only (input_ids of shape [1, L]).")
        image_pos = (inputs[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0].tolist()
        if image_pos != [cfg.image_start]:
            raise ValueError(
                f"SwiftVLM expects a single <image> token at position {cfg.image_start} "
                f"(LLaVA-1.5 system prompt + 'USER: '), found positions {image_pos}. "
                "Use the `vicuna_v1`/`llava_v1` conversation template with the image placed first."
            )
        num_patches = self.get_model().get_vision_tower().num_patches
        if num_patches != cfg.num_vision_tokens:
            raise ValueError(f"SwiftVLM expects {cfg.num_vision_tokens} visual tokens, the vision tower yields {num_patches}.")

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        self._check_swiftvlm_inputs(inputs, images)
        return super().generate(inputs=inputs, images=images, image_sizes=image_sizes, **kwargs)
