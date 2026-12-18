import torch
from PIL import Image as PILImage
from shared.utils.phase_progress import text_encoding_progress
PipelineImageInput = PILImage.Image
class QwenImage21Pipeline:

    def _extract_masked_hidden(self, hidden_states: torch.Tensor, mask: torch.Tensor):
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        return torch.split(selected, valid_lengths.tolist(), dim=0)

    def _get_qwen_prompt_embeds(self, prompt: str | list[str]=None, image: list | None=None, device: torch.device | None=None):
        """(embeddings, attention mask, image token mask) of each prompt, encoded in one pass."""
        device = device or torch.device("cuda")
        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [' ' if not p else p for p in prompt]
        is_t2i = image is None
        if is_t2i:
            prompts = [self.prompt_template_t2i.format(t) for t in prompt]
        else:
            prompts = []
            condition_pil_list = []
            for t in prompt:
                n_imgs = len(image)
                replace = '<image1><|vision_start|><|image_pad|><|vision_end|>'
                for i in range(2, n_imgs + 1):
                    replace += f' <image{i}><|vision_start|><|image_pad|><|vision_end|>'
                template = self.prompt_template_ti2i.replace('<image1><|vision_start|><|image_pad|><|vision_end|>', replace)
                prompts.append(template.format(t))
            for img in image:
                if not isinstance(img, PILImage.Image):
                    img = PILImage.fromarray(img)
                if img.mode == 'RGBA':
                    white = PILImage.new('RGB', img.size, (255, 255, 255))
                    white.paste(img, mask=img.getchannel('A'))
                    img = white
                condition_pil_list.append(img)
        processor_kwargs = {'padding': True, 'padding_side': 'left', 'return_tensors': 'pt'}
        if not is_t2i:
            processor_kwargs['images'] = condition_pil_list
        model_inputs = [self.processor(text=[t], **processor_kwargs).to(device) for t in prompts]
        prompt_inputs = [(inputs.input_ids, inputs.attention_mask) for inputs in model_inputs]
        forward_kwargs = {}
        if not is_t2i and hasattr(model_inputs[0], 'pixel_values'):
            forward_kwargs.update(pixel_values=model_inputs[0].pixel_values, image_grid_thw=model_inputs[0].image_grid_thw)
        del model_inputs
        text_model = getattr(self.text_encoder.model, 'language_model', self.text_encoder.model)
        handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
        try:
            with text_encoding_progress(text_model.layers, next_status="Preparing Image Conditioning", prompt_count=len(prompts), calls=len(prompts)):
                outputs = self.text_encoder(prompt_inputs, **forward_kwargs)
        finally:
            handle.remove()
        encoded = []
        for hidden_states, (input_ids, attention_mask) in zip(outputs, prompt_inputs):
            states = self._extract_masked_hidden(hidden_states, attention_mask)[0][self._drop_idx:]
            image_pad_mask = input_ids[0][attention_mask[0].bool()] == self._img_token_id
            # without padding the prompt has no mask
            encoded.append((states.unsqueeze(0), None, image_pad_mask[self._drop_idx:].unsqueeze(0)))
        return encoded
