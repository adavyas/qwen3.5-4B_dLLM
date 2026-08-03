from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


_ROOT = Path(__file__).resolve().parents[2]
_JETENGINE_ROOT = _ROOT / "sample" / "jetengine_ext"

if "jetengine_ext" not in sys.modules:
    package = ModuleType("jetengine_ext")
    package.__path__ = [str(_JETENGINE_ROOT)]
    sys.modules["jetengine_ext"] = package

if "xxhash" not in sys.modules and importlib.util.find_spec("xxhash") is None:
    xxhash = ModuleType("xxhash")

    class _XXH64:
        def __init__(self) -> None:
            self._hash = hashlib.blake2b(digest_size=8)

        def update(self, value: bytes) -> None:
            self._hash.update(value)

        def intdigest(self) -> int:
            return int.from_bytes(self._hash.digest(), "little")

    xxhash.xxh64 = _XXH64
    sys.modules["xxhash"] = xxhash


from jetengine_ext.models import factory  # noqa: E402
from jetengine_ext.engine.llm_engine import LLMEngine  # noqa: E402
from jetengine_ext.engine.model_runner import ModelRunner  # noqa: E402
from jetengine_ext.engine.sequence import Sequence  # noqa: E402
from jetengine_ext.sampling_params import SamplingParams  # noqa: E402
from jetengine_ext.models.qwen3_5_hybrid import Qwen3_5HybridModel  # noqa: E402
from jetengine_ext.engine.sequence import RunType  # noqa: E402
from jetengine_ext.utils.context import reset_context, set_context  # noqa: E402


def test_factory_loads_qwen35_auto_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    processor = SimpleNamespace(tokenizer=object())
    calls = []

    monkeypatch.setattr(
        factory.AutoProcessor,
        "from_pretrained",
        lambda model, **kwargs: calls.append((model, kwargs)) or processor,
    )

    loaded = factory.load_input_processor(
        "/checkpoint",
        SimpleNamespace(model_type="qwen3_5"),
    )

    assert loaded is processor
    assert calls == [("/checkpoint", {"trust_remote_code": False, "use_fast": True})]


class _FakeProcessor:
    def __init__(self, encoded: dict[str, torch.Tensor]) -> None:
        self.encoded = encoded
        self.template_calls = []
        self.processor_calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((messages, kwargs))
        return "rendered-chat"

    def __call__(self, **kwargs):
        self.processor_calls.append(kwargs)
        return self.encoded


def _multimodal_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="qwen3_5",
        image_token_id=90,
        video_token_id=91,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )


def test_structured_request_is_processed_once_and_keeps_cpu_visual_tensors() -> None:
    from jetengine_ext.models.qwen3_5_multimodal import prepare_request

    encoded = {
        "input_ids": torch.tensor([[10, 90, 90, 90, 90, 11]]),
        "attention_mask": torch.ones(1, 6, dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 0]]),
        "pixel_values": torch.arange(16, dtype=torch.float32).reshape(4, 4),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
    }
    processor = _FakeProcessor(encoded)
    messages = [{"role": "user", "content": "describe the image"}]

    request = prepare_request(
        processor,
        {"messages": messages, "images": ["image.jpg"]},
        _multimodal_config(),
    )

    assert processor.template_calls == [
        (
            messages,
            {"add_generation_prompt": True, "tokenize": False},
        )
    ]
    assert processor.processor_calls == [
        {
            "text": ["rendered-chat"],
            "images": ["image.jpg"],
            "padding": False,
            "return_tensors": "pt",
            "return_mm_token_type_ids": True,
        }
    ]
    assert request.token_ids == [10, 90, 90, 90, 90, 11]
    assert request.multimodal_payload is not None
    assert set(request.multimodal_payload) == {"pixel_values", "image_grid_thw"}
    assert all(
        tensor.device.type == "cpu" for tensor in request.multimodal_payload.values()
    )
    assert request.position_ids.tolist() == [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 1, 1, 1, 3],
        [0, 1, 1, 2, 2, 3],
        [0, 1, 2, 1, 2, 3],
    ]
    assert request.rope_delta == -2


def test_preprocessed_request_uses_attention_mask_not_pad_token_value() -> None:
    from jetengine_ext.models.qwen3_5_multimodal import prepare_request

    class _UnusedProcessor:
        def __getattribute__(self, name):
            if name.startswith("__"):
                return super().__getattribute__(name)
            raise AssertionError("preprocessed input must not invoke the processor")

    positions = torch.arange(7).repeat(4, 1).unsqueeze(1)
    request = prepare_request(
        _UnusedProcessor(),
        {
            "input_ids": torch.tensor([[2, 10, 90, 90, 90, 90, 2]]),
            "attention_mask": torch.tensor([[0, 1, 1, 1, 1, 1, 1]]),
            "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 1, 1, 0]]),
            "pixel_values": torch.ones(4, 4),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "position_ids": positions,
            "rope_deltas": torch.tensor([[-2]]),
        },
        _multimodal_config(),
    )

    assert request.token_ids == [10, 90, 90, 90, 90, 2]
    torch.testing.assert_close(request.position_ids, positions[:, 0, 1:])
    assert request.rope_delta == -2


def test_preprocessed_positions_infer_missing_continuation_delta() -> None:
    from jetengine_ext.models.qwen3_5_multimodal import prepare_request

    request = prepare_request(
        object(),
        {
            "input_ids": torch.tensor([[10, 90, 90, 90, 90, 11]]),
            "attention_mask": torch.ones(1, 6),
            "mm_token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 0]]),
            "pixel_values": torch.ones(4, 4),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "position_ids": torch.tensor(
                [
                    [[0, 1, 2, 3, 4, 5]],
                    [[0, 1, 1, 1, 1, 3]],
                    [[0, 1, 1, 2, 2, 3]],
                    [[0, 1, 2, 1, 2, 3]],
                ]
            ),
        },
        _multimodal_config(),
    )

    assert request.rope_delta == -2


@pytest.mark.parametrize(
    ("token_id", "token_type", "modality"),
    [(90, 1, "image"), (91, 2, "video")],
)
def test_rejects_multimodal_tokens_without_payload(
    token_id: int,
    token_type: int,
    modality: str,
) -> None:
    from jetengine_ext.models.qwen3_5_multimodal import prepare_request

    with pytest.raises(
        ValueError,
        match=rf"{modality} tokens require both pixel values and grid metadata",
    ):
        prepare_request(
            object(),
            {
                "input_ids": torch.tensor([[10, token_id, 11]]),
                "attention_mask": torch.ones(1, 3),
                "mm_token_type_ids": torch.tensor([[0, token_type, 0]]),
            },
            _multimodal_config(),
        )


@pytest.mark.parametrize(
    ("payload", "modality"),
    [
        (
            {
                "pixel_values": torch.ones(1, 4),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            },
            "image",
        ),
        (
            {
                "pixel_values_videos": torch.ones(1, 4),
                "video_grid_thw": torch.tensor([[1, 2, 2]]),
            },
            "video",
        ),
    ],
)
def test_rejects_visual_payload_without_matching_tokens(
    payload: dict[str, torch.Tensor],
    modality: str,
) -> None:
    from jetengine_ext.models.qwen3_5_multimodal import prepare_request

    with pytest.raises(
        ValueError,
        match=rf"{modality} payload requires matching placeholder tokens",
    ):
        prepare_request(
            object(),
            {
                "input_ids": torch.tensor([[10, 11]]),
                "attention_mask": torch.ones(1, 2),
                "mm_token_type_ids": torch.zeros(1, 2),
                **payload,
            },
            _multimodal_config(),
        )


@pytest.mark.parametrize(
    ("payload", "modality"),
    [
        ({"pixel_values": torch.ones(1, 4)}, "image"),
        ({"image_grid_thw": torch.tensor([[1, 2, 2]])}, "image"),
        ({"pixel_values_videos": torch.ones(1, 4)}, "video"),
        ({"video_grid_thw": torch.tensor([[1, 2, 2]])}, "video"),
    ],
)
def test_rejects_incomplete_visual_payload(
    payload: dict[str, torch.Tensor],
    modality: str,
) -> None:
    from jetengine_ext.models.qwen3_5_multimodal import prepare_request

    token_id = 90 if modality == "image" else 91
    token_type = 1 if modality == "image" else 2
    with pytest.raises(
        ValueError,
        match=rf"{modality} inputs require both pixel values and grid metadata",
    ):
        prepare_request(
            object(),
            {
                "input_ids": torch.tensor([[10, token_id, 11]]),
                "attention_mask": torch.ones(1, 3),
                "mm_token_type_ids": torch.tensor([[0, token_type, 0]]),
                **payload,
            },
            _multimodal_config(),
        )


@pytest.mark.parametrize(
    ("input_ids", "token_types", "modality"),
    [
        ([10, 90, 11], [0, 0, 0], "image"),
        ([10, 11, 12], [0, 1, 0], "image"),
        ([10, 91, 11], [0, 0, 0], "video"),
        ([10, 11, 12], [0, 2, 0], "video"),
    ],
)
def test_rejects_mismatched_token_types_and_placeholders(
    input_ids: list[int],
    token_types: list[int],
    modality: str,
) -> None:
    from jetengine_ext.models.qwen3_5_multimodal import prepare_request

    with pytest.raises(
        ValueError,
        match=rf"{modality} token types must exactly mark {modality} placeholders",
    ):
        prepare_request(
            object(),
            {
                "input_ids": torch.tensor([input_ids]),
                "attention_mask": torch.ones(1, 3),
                "mm_token_type_ids": torch.tensor([token_types]),
            },
            _multimodal_config(),
        )


def test_processor_cannot_mutate_dataset_owned_messages() -> None:
    from jetengine_ext.models.qwen3_5_multimodal import prepare_request

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "image.jpg"},
                }
            ],
        }
    ]

    class _MutatingProcessor:
        def apply_chat_template(self, processor_messages, **_kwargs):
            processor_messages[0]["content"][0] = {"type": "image"}
            return {
                "input_ids": torch.tensor([[10, 11]]),
                "attention_mask": torch.ones(1, 2),
            }

    prepare_request(
        _MutatingProcessor(),
        {"messages": messages},
        _multimodal_config(),
    )

    assert messages[0]["content"][0] == {
        "type": "image_url",
        "image_url": {"url": "image.jpg"},
    }


def test_cpu_mrope_matches_the_official_qwen35_implementation() -> None:
    from torch import nn
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    from jetengine_ext.models.qwen3_5_multimodal import qwen35_rope_index

    input_ids = torch.tensor([[10, 90, 90, 90, 90, 11]])
    token_types = torch.tensor([[0, 1, 1, 1, 1, 0]], dtype=torch.int32)
    grid = torch.tensor([[1, 4, 4]])
    official = Qwen3_5Model.__new__(Qwen3_5Model)
    nn.Module.__init__(official)
    official.config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2)
    )

    expected_positions, expected_delta = official.get_rope_index(
        input_ids,
        token_types,
        image_grid_thw=grid,
    )
    positions, delta = qwen35_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=token_types,
        image_grid_thw=grid,
        spatial_merge_size=2,
    )

    torch.testing.assert_close(positions, expected_positions)
    torch.testing.assert_close(delta, expected_delta)


def test_mrope_rejects_extra_grid_rows() -> None:
    from jetengine_ext.models.qwen3_5_multimodal import qwen35_rope_index

    with pytest.raises(ValueError, match="unused image grid metadata"):
        qwen35_rope_index(
            input_ids=torch.tensor([[10, 90, 11]]),
            mm_token_type_ids=torch.tensor([[0, 1, 0]]),
            image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]]),
            spatial_merge_size=2,
        )


def test_engine_add_request_retains_processed_multimodal_state() -> None:
    encoded = {
        "input_ids": torch.tensor([[10, 90, 90, 90, 90, 11]]),
        "attention_mask": torch.ones(1, 6, dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 0]]),
        "pixel_values": torch.ones(4, 4),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
    }
    added = []
    engine = LLMEngine.__new__(LLMEngine)
    engine.processor = _FakeProcessor(encoded)
    engine.tokenizer = SimpleNamespace(
        encode=lambda text: [ord(character) for character in text],
        pad_token_id=0,
        eos_token_id=2,
    )
    engine.config = SimpleNamespace(
        hf_config=_multimodal_config(),
        mask_token_id=99,
    )
    engine.scheduler = SimpleNamespace(add=added.append)

    engine.add_request(
        {"text": "look", "images": ["image.jpg"]},
        SamplingParams(block_length=4),
    )

    [sequence] = added
    assert sequence.prompt_token_ids == [10, 90, 90, 90, 90, 11]
    assert sequence.multimodal_payload is not None
    assert sequence.position_ids.shape == (4, 6)
    assert sequence.rope_delta == -2
    assert sequence.eos_token_id == 2


def test_continuation_positions_apply_scalar_rope_delta_only_to_mrope_axes() -> None:
    sequence = Sequence(
        [10, 90, 90, 90, 90, 11],
        99,
        SamplingParams(block_length=2),
        rope_delta=-2,
    )

    positions = ModelRunner._four_axis_positions(
        sequence,
        start=6,
        length=2,
    )

    assert positions.tolist() == [
        [6, 7],
        [4, 5],
        [4, 5],
        [4, 5],
    ]


class _FakeLanguageModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(128, 4)
        torch.nn.init.zeros_(self.embed_tokens.weight)

    def forward(self, input_ids, position_ids, *, inputs_embeds=None):
        assert input_ids is None
        return inputs_embeds


class _FakeVisionModel(torch.nn.Module):
    spatial_merge_size = 2

    def __init__(self) -> None:
        super().__init__()
        self.calls = []

    @property
    def dtype(self):
        return torch.float32

    def forward(self, pixel_values, *, grid_thw, return_dict):
        self.calls.append((pixel_values.clone(), grid_thw.clone(), return_dict))
        return SimpleNamespace(pooler_output=pixel_values)


def test_model_runs_one_fused_vision_prefill_and_never_reruns_on_generation() -> None:
    model = Qwen3_5HybridModel.__new__(Qwen3_5HybridModel)
    torch.nn.Module.__init__(model)
    model.config = _multimodal_config()
    model.language_model = _FakeLanguageModel()
    model.visual = _FakeVisionModel()
    payload = {
        "pixel_values": torch.tensor([[1.0, 1.0, 1.0, 1.0]]),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "pixel_values_videos": torch.tensor([[2.0, 2.0, 2.0, 2.0]]),
        "video_grid_thw": torch.tensor([[1, 2, 2]]),
    }

    set_context(
        RunType.PREFILL,
        valid_lengths=torch.tensor([4]),
        multimodal_payloads=[payload],
    )
    hidden = model(
        torch.tensor([10, 90, 91, 11]),
        torch.arange(4).repeat(4, 1),
    )

    assert len(model.visual.calls) == 1
    torch.testing.assert_close(hidden[1], torch.ones(4))
    torch.testing.assert_close(hidden[2], torch.full((4,), 2.0))

    for run_type in (RunType.DENOISE, RunType.COMMIT):
        set_context(
            run_type,
            valid_lengths=torch.tensor([2]),
            multimodal_payloads=[None],
        )
        model(torch.tensor([99, 99]), torch.arange(2).repeat(4, 1))

    assert len(model.visual.calls) == 1
    reset_context()


def test_rollout_request_preserves_structured_messages_and_media() -> None:
    from jetengine_ext.models.qwen3_5_multimodal import build_rollout_request

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "image.jpg"},
                {"type": "text", "text": "What is shown?"},
            ],
        }
    ]
    row = {
        "messages": messages,
        "images": ["image.jpg"],
        "videos": ["clip.mp4"],
    }

    request = build_rollout_request(row, "rendered fallback")

    assert request == {
        "messages": messages,
        "images": ["image.jpg"],
        "videos": ["clip.mp4"],
    }
    assert build_rollout_request({"question": "plain"}, "plain prompt") == (
        "plain prompt"
    )
    assert build_rollout_request(
        {"images": ["image.jpg"]},
        "rendered prompt",
    ) == {"text": "rendered prompt", "images": ["image.jpg"]}
