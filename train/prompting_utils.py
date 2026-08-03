from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

from accelerate.logging import get_logger
import torch


logger = get_logger(__name__, log_level="INFO")


_CONCAT_MULTIMODAL_KEYS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
)


@dataclass(frozen=True, slots=True)
class PreparedOPDPrompts:
    input_ids: torch.LongTensor
    attention_mask: torch.BoolTensor
    modality_mask: torch.BoolTensor
    multimodal: tuple[dict[str, torch.Tensor], ...]
    start_pos: int
    keep_indices: tuple[int, ...]


def get_response_terminator_id(tokenizer) -> int:
    """Return the single EOS token used by the model's generation contract."""

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if not isinstance(eos_token_id, Integral) or isinstance(eos_token_id, bool):
        raise ValueError("dLLM SFT requires one integer tokenizer.eos_token_id")
    if eos_token_id < 0:
        raise ValueError("tokenizer.eos_token_id must be nonnegative")
    return int(eos_token_id)


def collate_multimodal_payloads(
    payloads: Sequence[Mapping[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Stack sequence metadata and concatenate variable visual patch tensors."""

    if not payloads:
        return {}
    collated: dict[str, torch.Tensor] = {}
    mm_types = [payload["mm_token_type_ids"] for payload in payloads]
    collated["mm_token_type_ids"] = torch.stack(mm_types)
    for key in _CONCAT_MULTIMODAL_KEYS:
        values = [payload[key] for payload in payloads if key in payload]
        if values:
            collated[key] = torch.cat(values, dim=0)
    return collated


class UniversalPrompting:
    def __init__(
        self,
        text_tokenizer,
        max_prompt_len=8000,
        max_gen_length=377,
        ignore_id=-100,
        dllm_style_sft=False,
        processor=None,
    ):
        """
        :param text_tokenizer: original text tokenizer
        """
        self.text_tokenizer = text_tokenizer
        self.max_gen_length = max_gen_length
        self.max_prompt_len = max_prompt_len
        self.dllm_style_sft = dllm_style_sft
        self.processor = processor

    # language modeling
    def lm_prompt(self, text_ids_pairs):
        prompts_list, responses_list = text_ids_pairs
        pad_id = self.text_tokenizer.pad_token_id

        # 计算每条序列的总长度 = prompt + response + eos
        if responses_list.shape[1] < self.max_gen_length:
            max_seq_len = prompts_list.shape[1] + responses_list.shape[1]
        else:
            max_seq_len = prompts_list.shape[1] + self.max_gen_length

        sequence_ids = []
        attention_masks = []
        label_ids = []

        for prompt_ids, resp_ids in zip(prompts_list, responses_list):
            prompt_ids = prompt_ids.tolist()
            resp_ids = resp_ids.tolist()

            # 拼接 prompt + response + EOS
            temp_ids = prompt_ids + resp_ids
            temp_masks = [1] * len(temp_ids)
            temp_labels = temp_ids.copy()

            # padding 或截断到 max_seq_len
            if len(temp_ids) < max_seq_len:
                pad_len = max_seq_len - len(temp_ids)
                temp_ids.extend([pad_id] * pad_len)
                temp_labels.extend([pad_id] * pad_len)
                temp_masks.extend([0] * pad_len)
            else:
                temp_ids = temp_ids[:max_seq_len]
                temp_labels = temp_labels[:max_seq_len]
                temp_masks = temp_masks[:max_seq_len]

            # 转为张量并累积
            sequence_ids.append(torch.tensor(temp_ids).unsqueeze(0))
            attention_masks.append(torch.tensor(temp_masks).unsqueeze(0))
            label_ids.append(torch.tensor(temp_labels).unsqueeze(0))

        input_ids = torch.cat(sequence_ids, dim=0)
        attention_masks = torch.cat(attention_masks, dim=0)
        label_ids = torch.cat(label_ids, dim=0)

        return input_ids, label_ids, prompts_list.shape[1]

    def mask_prompt(self):
        pass

    def _encode_responses(
        self,
        responses: Sequence[str],
    ) -> tuple[torch.LongTensor, torch.BoolTensor]:
        if not self.dllm_style_sft:
            encoded = self.text_tokenizer(
                responses,
                padding=True,
                return_tensors="pt",
                padding_side="right",
            )
            input_ids = encoded["input_ids"].to(dtype=torch.long)
            attention_mask = encoded.get(
                "attention_mask",
                torch.ones_like(input_ids),
            ).to(dtype=torch.bool)
            if self.max_gen_length > 0:
                input_ids = input_ids[:, : self.max_gen_length]
                attention_mask = attention_mask[:, : self.max_gen_length]
            return input_ids, attention_mask

        eos_token_id = get_response_terminator_id(self.text_tokenizer)
        encoded = self.text_tokenizer(
            responses,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )
        rows: list[list[int]] = []
        for encoded_row in encoded["input_ids"]:
            row = (
                encoded_row.tolist()
                if torch.is_tensor(encoded_row)
                else list(encoded_row)
            )
            if eos_token_id in row:
                row = row[: row.index(eos_token_id) + 1]
            else:
                row.append(eos_token_id)
            if self.max_gen_length > 0 and len(row) > self.max_gen_length:
                row = row[: self.max_gen_length - 1] + [eos_token_id]
            rows.append(row)

        pad_token_id = int(self.text_tokenizer.pad_token_id)
        width = max(len(row) for row in rows)
        input_ids = torch.full(
            (len(rows), width),
            pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for index, row in enumerate(rows):
            row_length = len(row)
            input_ids[index, :row_length] = torch.tensor(row, dtype=torch.long)
            attention_mask[index, :row_length] = True
        return input_ids, attention_mask

    def prepare_opd(
        self,
        text_pairs,
        *,
        block_size: int,
        multimodal: Sequence[Mapping[str, object]] | None = None,
    ) -> PreparedOPDPrompts:
        """Prepare Qwen3.5 clean masks and per-sample visual payloads.

        Rows receive visible ``pad_token_id`` prefix tokens until the shared
        prompt width is block-aligned. These tokens are recurrence context, not
        ignored attention padding, so their count follows the longest prompt in
        the batch.
        """

        if self.processor is None:
            raise ValueError("prepare_opd requires an AutoProcessor")
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer")
        prompts, responses = text_pairs
        if len(prompts) != len(responses):
            raise ValueError("prompts and responses must have the same length")
        if multimodal is None:
            multimodal = [{} for _ in prompts]
        if len(multimodal) != len(prompts):
            raise ValueError("multimodal payloads must align with prompts")

        prompt_lengths = self.text_tokenizer(
            prompts,
            padding=False,
            truncation=False,
            return_length=True,
        )["length"]
        candidate_indices = tuple(
            index
            for index, length in enumerate(prompt_lengths)
            if length <= self.max_prompt_len
        )
        if not candidate_indices:
            raise ValueError("all prompts exceed max_prompt_len")

        kept_prompts = [prompts[index] for index in candidate_indices]
        candidate_responses = [responses[index] for index in candidate_indices]
        kept_visuals = [multimodal[index] for index in candidate_indices]
        keep_indices: list[int] = []
        kept_responses: list[str] = []
        prompt_rows: list[torch.Tensor] = []
        prompt_mm_rows: list[torch.Tensor] = []
        visual_payloads: list[dict[str, torch.Tensor]] = []
        for original_index, prompt, response, visual in zip(
            candidate_indices,
            kept_prompts,
            candidate_responses,
            kept_visuals,
            strict=True,
        ):
            processor_kwargs: dict[str, object] = {
                "text": [prompt],
                "padding": False,
                "return_tensors": "pt",
                "return_mm_token_type_ids": True,
            }
            for key in ("images", "videos"):
                if visual.get(key) is not None:
                    processor_kwargs[key] = visual[key]
            encoded = self.processor(**processor_kwargs)
            prompt_ids = encoded["input_ids"][0].to(dtype=torch.long)
            prompt_attention = encoded.get(
                "attention_mask",
                torch.ones_like(encoded["input_ids"]),
            )[0].to(dtype=torch.bool)
            prompt_mm = encoded.get("mm_token_type_ids")
            if prompt_mm is None:
                if any(key in encoded for key in _CONCAT_MULTIMODAL_KEYS):
                    raise ValueError(
                        "visual processor output requires mm_token_type_ids"
                    )
                prompt_mm = torch.zeros_like(prompt_ids, dtype=torch.int32)
            else:
                prompt_mm = prompt_mm[0].to(dtype=torch.int32)
            if (
                prompt_ids.shape != prompt_attention.shape
                or prompt_ids.shape != prompt_mm.shape
            ):
                raise ValueError("processor sequence tensors must have matching shapes")
            if prompt_ids.numel() > self.max_prompt_len:
                continue
            if not bool(prompt_attention.all()):
                raise ValueError(
                    "processor prompts must be unpadded before OPD batch alignment"
                )

            keep_indices.append(original_index)
            kept_responses.append(response)
            prompt_rows.append(prompt_ids.clone())
            prompt_mm_rows.append(prompt_mm.clone())
            visual_payloads.append(
                {
                    key: encoded[key].clone()
                    for key in _CONCAT_MULTIMODAL_KEYS
                    if key in encoded
                }
            )

        if not prompt_rows:
            raise ValueError("all prompts exceed max_prompt_len")

        longest_prompt = max(row.numel() for row in prompt_rows)
        aligned_prompt_width = (
            (longest_prompt + block_size - 1) // block_size
        ) * block_size
        pad_id = int(self.text_tokenizer.pad_token_id)
        aligned_prompts = torch.full(
            (len(prompt_rows), aligned_prompt_width),
            pad_id,
            dtype=torch.long,
        )
        aligned_prompt_attention = torch.ones_like(
            aligned_prompts,
            dtype=torch.bool,
        )
        aligned_prompt_mm = torch.zeros_like(aligned_prompts, dtype=torch.int32)
        for row_index, (ids, mm_types) in enumerate(
            zip(
                prompt_rows,
                prompt_mm_rows,
                strict=True,
            )
        ):
            aligned_prompts[row_index, -ids.numel() :] = ids
            aligned_prompt_mm[row_index, -ids.numel() :] = mm_types

        response_ids, response_attention = self._encode_responses(kept_responses)

        input_ids = torch.cat((aligned_prompts, response_ids), dim=1)
        attention_mask = torch.cat(
            (aligned_prompt_attention, response_attention),
            dim=1,
        )
        response_mm = torch.zeros_like(response_ids, dtype=torch.int32)
        mm_token_type_ids = torch.cat((aligned_prompt_mm, response_mm), dim=1)
        modality_mask = attention_mask & mm_token_type_ids.ne(0)
        for payload, mm_types in zip(
            visual_payloads,
            mm_token_type_ids,
            strict=True,
        ):
            payload["mm_token_type_ids"] = mm_types.clone()

        return PreparedOPDPrompts(
            input_ids=input_ids,
            attention_mask=attention_mask,
            modality_mask=modality_mask.clone(),
            multimodal=tuple(visual_payloads),
            start_pos=aligned_prompt_width,
            keep_indices=tuple(keep_indices),
        )

    def __call__(self, input):
        prompts, responses = input

        enc = self.text_tokenizer(
            prompts, padding=False, truncation=False, return_length=True
        )
        lengths = enc["length"]
        # 2) 过滤出长度 <= max_len 的 indices
        keep_indices = [i for i, L in enumerate(lengths) if L <= self.max_prompt_len]
        drop_num = len(prompts) - len(keep_indices)

        prompts = [prompts[i] for i in keep_indices]
        responses = [responses[i] for i in keep_indices]

        # 使用 tokenizer 将 raw text 转为 token ids
        prompt_ids = self.text_tokenizer(
            prompts, padding=True, return_tensors="pt", padding_side="left"
        )["input_ids"]
        response_ids = self.text_tokenizer(
            responses, padding=True, return_tensors="pt", padding_side="right"
        )["input_ids"]
        input_ids_lm, labels_lm, start_pos = self.lm_prompt((prompt_ids, response_ids))
        return input_ids_lm, labels_lm, start_pos, drop_num


if __name__ == "__main__":
    pass
