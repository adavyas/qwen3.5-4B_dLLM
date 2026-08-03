from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import models.qwen3_5_dllm.conversion as conversion
from models.qwen3_5_dllm.conversion import (
    MASK_TOKEN,
    ConversionMetadata,
    allocate_mask_token_without_resize,
    convert_checkpoint,
    restore_intentional_fp32_parameters,
    validate_checkpoint_keys,
    validate_converted_checkpoint_keys,
    validate_qwen35_parameter_dtypes,
)


class FakeTokenizer:
    def __init__(self, *, size: int = 10) -> None:
        self.tokens = {f"token_{index}": index for index in range(size)}
        self.mask_token: str | None = None
        self.mask_token_id: int | None = None
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self._added_vocab = {"<|im_start|>": 3, "<|image_pad|>": 4}
        self.add_calls = 0

    def __len__(self) -> int:
        return len(self.tokens)

    def add_special_tokens(self, mapping: dict[str, str]) -> int:
        self.add_calls += 1
        token = mapping["mask_token"]
        token_id = len(self.tokens)
        self.tokens[token] = token_id
        self.mask_token = token
        self.mask_token_id = token_id
        self._added_vocab[token] = token_id
        return 1

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.tokens[token]

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self._added_vocab)


class FakeModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 12,
        tied: bool = False,
        with_linear_layer: bool = False,
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Linear(2, 2, bias=False)
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, 2)
        self.lm_head = nn.Linear(2, vocab_size, bias=False)
        if tied:
            self.lm_head.weight = self.model.language_model.embed_tokens.weight
        layer_types = []
        if with_linear_layer:
            layer = nn.Module()
            layer.linear_attn = nn.Module()
            layer.linear_attn.A_log = nn.Parameter(torch.ones(2))
            layer.linear_attn.norm = nn.Module()
            layer.linear_attn.norm.weight = nn.Parameter(torch.ones(2))
            layer.linear_attn.dt_bias = nn.Parameter(torch.ones(2))
            self.model.language_model.layers = nn.ModuleList([layer])
            layer_types = ["linear_attention"]
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                vocab_size=vocab_size,
                layer_types=layer_types,
                hidden_size=2,
                intermediate_size=3,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=2,
            )
        )
        self.saved: tuple[Path, dict[str, object], dict[str, torch.dtype]] | None = None

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def resize_token_embeddings(self, *_args, **_kwargs):
        raise AssertionError("conversion must never resize token embeddings")

    def save_pretrained(self, output: str | Path, **kwargs) -> None:
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)
        dtypes = {name: tensor.dtype for name, tensor in self.state_dict().items()}
        self.saved = output_path, kwargs, dtypes


class FakeProcessor:
    def __init__(self, tokenizer: FakeTokenizer) -> None:
        self.tokenizer = tokenizer
        self.saved_to: Path | None = None

    def save_pretrained(self, output: str | Path) -> None:
        self.saved_to = Path(output)


def _write_single_checkpoint(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    path.mkdir(exist_ok=True)
    save_file(tensors, path / "model.safetensors")


def _embedding_key() -> str:
    return "model.language_model.embed_tokens.weight"


def test_resolve_checkpoint_path_keeps_an_existing_local_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "local-snapshot"
    snapshot.mkdir()
    monkeypatch.setattr(
        conversion,
        "snapshot_download",
        lambda **_kwargs: pytest.fail("local checkpoints must not query the Hub"),
    )

    assert conversion.resolve_checkpoint_path(snapshot) == snapshot.resolve()


def test_resolve_checkpoint_path_materializes_a_hub_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_id = "Qwen/Qwen3.5-4B-Base"
    snapshot = tmp_path / "hub-snapshot"
    snapshot.mkdir()
    calls: list[dict[str, object]] = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return snapshot

    monkeypatch.setattr(conversion, "snapshot_download", fake_snapshot_download)

    assert conversion.resolve_checkpoint_path(model_id) == snapshot.resolve()
    assert calls == [
        {
            "repo_id": model_id,
            "allow_patterns": list(conversion._SNAPSHOT_PATTERNS),
        }
    ]


def _mtp_tensors(model: FakeModel) -> dict[str, torch.Tensor]:
    text = model.config.text_config
    hidden = text.hidden_size
    intermediate = text.intermediate_size
    query_width = text.num_attention_heads * text.head_dim
    kv_width = text.num_key_value_heads * text.head_dim
    shapes = {
        "mtp.fc.weight": (hidden, hidden * 2),
        "mtp.pre_fc_norm_embedding.weight": (hidden,),
        "mtp.pre_fc_norm_hidden.weight": (hidden,),
        "mtp.layers.0.input_layernorm.weight": (hidden,),
        "mtp.layers.0.self_attn.q_proj.weight": (query_width * 2, hidden),
        "mtp.layers.0.self_attn.k_proj.weight": (kv_width, hidden),
        "mtp.layers.0.self_attn.v_proj.weight": (kv_width, hidden),
        "mtp.layers.0.self_attn.o_proj.weight": (hidden, query_width),
        "mtp.layers.0.self_attn.q_norm.weight": (text.head_dim,),
        "mtp.layers.0.self_attn.k_norm.weight": (text.head_dim,),
        "mtp.layers.0.post_attention_layernorm.weight": (hidden,),
        "mtp.layers.0.mlp.gate_proj.weight": (intermediate, hidden),
        "mtp.layers.0.mlp.up_proj.weight": (intermediate, hidden),
        "mtp.layers.0.mlp.down_proj.weight": (hidden, intermediate),
        "mtp.norm.weight": (hidden,),
    }
    return {
        name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()
    }


def _checkpoint_tensors(
    model: FakeModel,
    *,
    omit_lm_head: bool = False,
) -> dict[str, torch.Tensor]:
    tensors = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
        if not (omit_lm_head and name == "lm_head.weight")
    }
    tensors.update(_mtp_tensors(model))
    return tensors


def test_allocates_existing_padded_row_without_resizing_or_touching_output() -> None:
    model = FakeModel()
    tokenizer = FakeTokenizer()
    output_before = model.lm_head.weight.detach().clone()
    input_parameter = model.get_input_embeddings().weight
    expected = input_parameter.detach()[5:10].float().mean(dim=0)

    token_id = allocate_mask_token_without_resize(model, tokenizer)

    assert token_id == 10
    assert tokenizer.mask_token == MASK_TOKEN
    assert model.get_input_embeddings().weight is input_parameter
    assert model.get_input_embeddings().weight.shape == (12, 2)
    torch.testing.assert_close(input_parameter[token_id], expected)
    torch.testing.assert_close(model.lm_head.weight, output_before)


def test_official_tokenizer_shape_allocates_row_248077_below_248320() -> None:
    class OfficialShapeTokenizer(FakeTokenizer):
        def __init__(self) -> None:
            super().__init__(size=1)
            self.size = 248077
            self._added_vocab = {"<|endoftext|>": 248044}
            self.pad_token_id = 248044
            self.eos_token_id = 248044
            self.bos_token_id = None

        def __len__(self) -> int:
            return self.size

        def add_special_tokens(self, mapping: dict[str, str]) -> int:
            token = mapping["mask_token"]
            self.mask_token = token
            self.mask_token_id = self.size
            self._added_vocab[token] = self.size
            self.size += 1
            return 1

        def convert_tokens_to_ids(self, token: str) -> int:
            assert token == self.mask_token
            assert self.mask_token_id is not None
            return self.mask_token_id

    model = FakeModel(vocab_size=248320)

    token_id = allocate_mask_token_without_resize(model, OfficialShapeTokenizer())

    assert token_id == 248077
    assert token_id < model.config.text_config.vocab_size


def test_reuses_a_valid_existing_mask_token_without_mutating_weights() -> None:
    model = FakeModel()
    tokenizer = FakeTokenizer()
    tokenizer.mask_token = "token_9"
    tokenizer.mask_token_id = 9
    before = model.get_input_embeddings().weight.detach().clone()

    token_id = allocate_mask_token_without_resize(model, tokenizer)

    assert token_id == 9
    assert tokenizer.add_calls == 0
    torch.testing.assert_close(model.get_input_embeddings().weight, before)


def test_rejects_a_negative_existing_mask_token_id() -> None:
    tokenizer = FakeTokenizer()
    tokenizer.mask_token = "token_-1"
    tokenizer.mask_token_id = -1

    with pytest.raises(ValueError, match="negative mask token id"):
        allocate_mask_token_without_resize(FakeModel(), tokenizer)


def test_rejects_checkpoint_without_an_unused_padded_row() -> None:
    model = FakeModel(vocab_size=10)

    with pytest.raises(ValueError, match="unused padded vocabulary row"):
        allocate_mask_token_without_resize(model, FakeTokenizer())


@pytest.mark.parametrize(
    ("role", "token_id"),
    [
        ("pad_token_id", 0),
        ("eos_token_id", 1),
        ("image_token_id", 4),
        ("video_token_id", 5),
        ("vision_start_token_id", 6),
        ("vision_end_token_id", 7),
    ],
)
def test_rejects_existing_mask_collisions_with_reserved_roles(
    role: str, token_id: int
) -> None:
    model = FakeModel()
    tokenizer = FakeTokenizer()
    tokenizer.mask_token = f"token_{token_id}"
    tokenizer.mask_token_id = token_id
    if role not in {"pad_token_id", "eos_token_id"}:
        setattr(model.config, role, token_id)

    with pytest.raises(ValueError, match="collides"):
        allocate_mask_token_without_resize(model, tokenizer)


def test_rejects_existing_mask_collision_with_added_chat_control() -> None:
    model = FakeModel()
    tokenizer = FakeTokenizer()
    tokenizer.mask_token = "token_3"
    tokenizer.mask_token_id = 3

    with pytest.raises(ValueError, match="collides"):
        allocate_mask_token_without_resize(model, tokenizer)


def test_conversion_metadata_round_trips(tmp_path: Path) -> None:
    metadata = ConversionMetadata(
        source_model="Qwen/Qwen3.5-4B-Base",
        mask_token=MASK_TOKEN,
        mask_token_id=248077,
        diffusion_block_size=4,
        vocab_size=248320,
    )
    metadata_path = tmp_path / "conversion_metadata.json"

    metadata.save(metadata_path)

    assert ConversionMetadata.load(metadata_path) == metadata
    assert json.loads(metadata_path.read_text())["format_version"] == 1


def test_checkpoint_keys_allow_only_documented_qwen_source_exceptions(
    tmp_path: Path,
) -> None:
    model = FakeModel(vocab_size=4, tied=True)
    tensors = _checkpoint_tensors(model, omit_lm_head=True)
    _write_single_checkpoint(tmp_path, tensors)

    validate_checkpoint_keys(model, tmp_path)


def test_checkpoint_keys_require_every_official_mtp_tensor(tmp_path: Path) -> None:
    model = FakeModel(vocab_size=4, tied=True)
    tensors = _checkpoint_tensors(model, omit_lm_head=True)
    tensors.pop("mtp.norm.weight")
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(ValueError, match="missing MTP tensors.*mtp.norm.weight"):
        validate_checkpoint_keys(model, tmp_path)


def test_checkpoint_keys_reject_renamed_or_extra_mtp_tensor(tmp_path: Path) -> None:
    model = FakeModel(vocab_size=4, tied=True)
    tensors = _checkpoint_tensors(model, omit_lm_head=True)
    tensors["mtp.extra.weight"] = tensors.pop("mtp.norm.weight")
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(
        ValueError,
        match="missing MTP tensors.*mtp.norm.weight.*unexpected MTP tensors.*mtp.extra.weight",
    ):
        validate_checkpoint_keys(model, tmp_path)


def test_checkpoint_keys_validate_mtp_shapes(tmp_path: Path) -> None:
    model = FakeModel(vocab_size=4, tied=True)
    tensors = _checkpoint_tensors(model, omit_lm_head=True)
    tensors["mtp.fc.weight"] = torch.zeros(2, 3, dtype=torch.bfloat16)
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(ValueError, match="MTP shape mismatches.*mtp.fc.weight"):
        validate_checkpoint_keys(model, tmp_path)


def test_checkpoint_keys_reject_any_other_source_only_tensor(tmp_path: Path) -> None:
    model = FakeModel(vocab_size=4, tied=True)
    tensors = _checkpoint_tensors(model, omit_lm_head=True)
    tensors["wrong.weight"] = torch.zeros(2, 2)
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(ValueError, match="unexpected source tensors.*wrong.weight"):
        validate_checkpoint_keys(model, tmp_path)


def test_checkpoint_keys_require_model_only_lm_head_to_be_tied(tmp_path: Path) -> None:
    model = FakeModel(vocab_size=4, tied=False)
    tensors = _checkpoint_tensors(model, omit_lm_head=True)
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(
        ValueError, match="model tensors missing from source.*lm_head.weight"
    ):
        validate_checkpoint_keys(model, tmp_path)


def test_checkpoint_keys_reject_shape_mismatch(tmp_path: Path) -> None:
    model = FakeModel(vocab_size=4)
    tensors = _checkpoint_tensors(model)
    tensors[_embedding_key()] = torch.zeros(3, 2)
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(ValueError, match="shape mismatches.*embed_tokens.weight"):
        validate_checkpoint_keys(model, tmp_path)


def test_checkpoint_keys_support_a_sharded_index(tmp_path: Path) -> None:
    model = FakeModel(vocab_size=4)
    state = _checkpoint_tensors(model)
    first_key, *remaining_keys = state
    first_shard = "model-00001-of-00002.safetensors"
    second_shard = "model-00002-of-00002.safetensors"
    save_file({first_key: state[first_key]}, tmp_path / first_shard)
    save_file({key: state[key] for key in remaining_keys}, tmp_path / second_shard)
    weight_map = {first_key: first_shard}
    weight_map.update({key: second_shard for key in remaining_keys})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )

    validate_checkpoint_keys(model, tmp_path)


def test_converted_checkpoint_keys_allow_only_an_omitted_tied_lm_head(
    tmp_path: Path,
) -> None:
    model = FakeModel(vocab_size=4, tied=True)
    tensors = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
        if name != "lm_head.weight"
    }
    _write_single_checkpoint(tmp_path, tensors)

    validate_converted_checkpoint_keys(model, tmp_path)


@pytest.mark.parametrize("defect", ["missing", "unexpected", "shape"])
def test_converted_checkpoint_keys_reject_non_exact_model_tensors(
    tmp_path: Path,
    defect: str,
) -> None:
    model = FakeModel(vocab_size=4, tied=True)
    tensors = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
        if name != "lm_head.weight"
    }
    if defect == "missing":
        tensors.pop(_embedding_key())
    elif defect == "unexpected":
        tensors["mtp.norm.weight"] = torch.zeros(2, dtype=torch.bfloat16)
    else:
        tensors[_embedding_key()] = torch.zeros(3, 2)
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(ValueError, match="Invalid converted checkpoint"):
        validate_converted_checkpoint_keys(model, tmp_path)


class DtypeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Module()])
        layer = self.model.language_model.layers[0]
        layer.linear_attn = nn.Module()
        layer.linear_attn.A_log = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        layer.linear_attn.norm = nn.LayerNorm(2, elementwise_affine=False)
        layer.linear_attn.norm.weight = nn.Parameter(
            torch.ones(2, dtype=torch.bfloat16)
        )
        layer.linear_attn.proj = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(layer_types=["linear_attention"])
        )


def test_restores_only_intentional_fp32_parameters_from_source(tmp_path: Path) -> None:
    model = DtypeModel()
    tensors = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    a_log = "model.language_model.layers.0.linear_attn.A_log"
    norm = "model.language_model.layers.0.linear_attn.norm.weight"
    tensors[a_log] = torch.tensor([0.1234567, 1.234567], dtype=torch.float32)
    tensors[norm] = torch.tensor([0.7654321, 1.111111], dtype=torch.float32)
    _write_single_checkpoint(tmp_path, tensors)

    restore_intentional_fp32_parameters(model, tmp_path)
    validate_qwen35_parameter_dtypes(model)

    assert dict(model.named_parameters())[a_log].dtype == torch.float32
    assert dict(model.named_parameters())[norm].dtype == torch.float32
    assert (
        dict(model.named_parameters())[
            "model.language_model.layers.0.linear_attn.proj.weight"
        ].dtype
        == torch.bfloat16
    )
    torch.testing.assert_close(dict(model.named_parameters())[a_log], tensors[a_log])


def test_source_dtype_validation_rejects_fp32_ordinary_tensor(tmp_path: Path) -> None:
    model = DtypeModel()
    tensors = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    a_log = "model.language_model.layers.0.linear_attn.A_log"
    norm = "model.language_model.layers.0.linear_attn.norm.weight"
    projection = "model.language_model.layers.0.linear_attn.proj.weight"
    tensors[a_log] = tensors[a_log].float()
    tensors[norm] = tensors[norm].float()
    tensors[projection] = tensors[projection].float()
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(ValueError, match="proj.weight: expected BF16, found F32"):
        restore_intentional_fp32_parameters(model, tmp_path)


def test_source_dtype_validation_requires_fp32_for_intentional_tensor(
    tmp_path: Path,
) -> None:
    model = DtypeModel()
    tensors = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    norm = "model.language_model.layers.0.linear_attn.norm.weight"
    tensors[norm] = tensors[norm].float()
    _write_single_checkpoint(tmp_path, tensors)

    with pytest.raises(ValueError, match="A_log: expected F32, found BF16"):
        restore_intentional_fp32_parameters(model, tmp_path)


def test_dtype_validation_rejects_fp32_dt_bias_or_projection() -> None:
    model = DtypeModel()
    model.model.language_model.layers[
        0
    ].linear_attn.A_log.data = model.model.language_model.layers[
        0
    ].linear_attn.A_log.data.float()
    model.model.language_model.layers[
        0
    ].linear_attn.norm.weight.data = model.model.language_model.layers[
        0
    ].linear_attn.norm.weight.data.float()
    model.model.language_model.layers[0].linear_attn.dt_bias = nn.Parameter(
        torch.ones(2, dtype=torch.float32)
    )

    with pytest.raises(ValueError, match="dt_bias.*expected torch.bfloat16"):
        validate_qwen35_parameter_dtypes(model)


def test_convert_checkpoint_loads_auto_and_saves_diffusion_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = "Qwen/Qwen3.5-4B-Base"
    pinned_source = tmp_path / "snapshot"
    output = tmp_path / "output"
    model = FakeModel(vocab_size=12, with_linear_layer=True)
    model.to(dtype=torch.bfloat16)
    tokenizer = FakeTokenizer()
    processor = FakeProcessor(tokenizer)
    source_tensors = _checkpoint_tensors(model)
    a_log = "model.language_model.layers.0.linear_attn.A_log"
    norm = "model.language_model.layers.0.linear_attn.norm.weight"
    source_tensors[a_log] = source_tensors[a_log].float()
    source_tensors[norm] = source_tensors[norm].float()
    _write_single_checkpoint(pinned_source, source_tensors)
    load_args: dict[str, object] = {}
    processor_args: dict[str, object] = {}
    snapshot_args: dict[str, object] = {}
    events: list[str] = []

    def fake_snapshot_download(**kwargs):
        events.append("resolve")
        snapshot_args.update(kwargs)
        return str(pinned_source)

    def fake_model_load(path: str | Path, **kwargs):
        events.append("model")
        load_args.update(path=path, **kwargs)
        return model

    def fake_processor_load(path: str | Path, **kwargs):
        events.append("processor")
        processor_args.update(path=path, **kwargs)
        return processor

    monkeypatch.setattr(
        "models.qwen3_5_dllm.conversion.snapshot_download",
        fake_snapshot_download,
    )
    monkeypatch.setattr(
        "models.qwen3_5_dllm.conversion.Qwen3_5DiffusionForConditionalGeneration.from_pretrained",
        fake_model_load,
    )
    monkeypatch.setattr(
        "models.qwen3_5_dllm.conversion.AutoProcessor.from_pretrained",
        fake_processor_load,
    )
    monkeypatch.setattr(
        "models.qwen3_5_dllm.conversion.validate_qwen35_4b",
        lambda config, *, block_size: None,
    )

    metadata = convert_checkpoint(source, output, block_size=4)

    assert events[:3] == ["resolve", "processor", "model"]
    assert snapshot_args["repo_id"] == source
    assert "*.safetensors" in snapshot_args["allow_patterns"]
    assert "*.json" in snapshot_args["allow_patterns"]
    assert processor_args == {"path": pinned_source, "local_files_only": True}
    assert load_args == {
        "path": pinned_source,
        "attn_implementation": "sdpa",
        "dtype": "auto",
        "local_files_only": True,
        "use_safetensors": True,
    }
    assert model.config.mask_token_id == 10
    assert model.config.diffusion_block_size == 4
    assert model.saved is not None
    assert model.saved[0] == output
    assert model.saved[1] == {"safe_serialization": True}
    assert model.saved[2][_embedding_key()] == torch.bfloat16
    assert model.saved[2][a_log] == torch.float32
    assert model.saved[2][norm] == torch.float32
    assert processor.saved_to == output
    assert ConversionMetadata.load(output / "conversion_metadata.json") == metadata
    assert metadata.source_model == source


def test_convert_checkpoint_rejects_source_as_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(
        "models.qwen3_5_dllm.conversion.AutoProcessor.from_pretrained",
        lambda *_args, **_kwargs: pytest.fail("processor loaded before path check"),
    )

    with pytest.raises(ValueError, match="output directory must differ from source"):
        convert_checkpoint(source, source)


def test_convert_checkpoint_rejects_nonempty_output_before_loading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    (output / "stale.safetensors").touch()
    monkeypatch.setattr(
        "models.qwen3_5_dllm.conversion.AutoProcessor.from_pretrained",
        lambda *_args, **_kwargs: pytest.fail("processor loaded before path check"),
    )

    with pytest.raises(ValueError, match="output directory must be empty"):
        convert_checkpoint(source, output)


def test_converter_cli_defaults_to_official_4b(monkeypatch: pytest.MonkeyPatch) -> None:
    from convert_qwen_to_bd3lm import parse_args

    args = parse_args(["--output", "converted"])

    assert args.source == "Qwen/Qwen3.5-4B-Base"
    assert args.output == "converted"
    assert args.block_size == 4
