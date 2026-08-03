import pickle
import os
import socket
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from jetengine_ext.config import Config
from jetengine_ext.engine.sequence import Sequence, RunType
from jetengine_ext.models.factory import create_model
from jetengine_ext.models.qwen3_5_hybrid import plan_qwen35_allocations
from jetengine_ext.utils.context import set_context, reset_context, set_je_tp
from jetengine_ext.utils.loader import load_model


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        # Qwen3.5 hybrid state is request-specific and must not enter the
        # legacy fixed-shape CUDA graph path before Task 10 adds parity kernels.
        self.enforce_eager = config.enforce_eager or hf_config.model_type == "qwen3_5"
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        if dist.is_initialized():
            # Running inside an existing distributed context (e.g. accelerate launch).
            # Reuse the existing process group; do NOT init or destroy it.
            # Don't call torch.cuda.set_device — the parent context already set it.
            self._owns_process_group = False
        else:
            jetengine_port = int(os.environ.get("JETENGINE_PORT", 0)) or _find_free_port()
            dist.init_process_group("nccl", f"tcp://localhost:{jetengine_port}", world_size=self.world_size, rank=rank)
            self._owns_process_group = True
            torch.cuda.set_device(rank)
        set_je_tp(self.world_size, rank)
        default_dtype = torch.get_default_dtype()
        model_dtype = getattr(hf_config, "torch_dtype", None)
        if model_dtype is None and hasattr(hf_config, "text_config"):
            model_dtype = getattr(hf_config.text_config, "torch_dtype", None)
        torch.set_default_dtype(model_dtype or torch.bfloat16)
        torch.set_default_device("cuda")
        self.model = create_model(hf_config)
        # When running inside an existing distributed context (e.g. accelerate
        # launch with world_size > tp), pass explicit tp dimensions so the
        # loader doesn't mistake the training world_size for tensor-parallel.
        _tp_kwargs = {}
        if not self._owns_process_group:
            _tp_kwargs = dict(tp_size=self.world_size, tp_rank=rank)
        load_model(self.model, config.model, **_tp_kwargs)
        # Sampler is removed from here
        if hf_config.model_type == "qwen3_5":
            self.allocate_kv_cache()
        else:
            self.warmup_model()
            self.allocate_kv_cache()
        # CUDA graph capture for block diffusion is complex and omitted for this example
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            je_port = os.environ.get("JETENGINE_PORT", "0")
            shm_name = f"jetengineshm_{je_port}"
            if rank == 0:
                # Create (and clean up stale) shared memory
                try:
                    self.shm = SharedMemory(name=shm_name, create=True, size=2**22)
                except FileExistsError:
                    try:
                        stale = SharedMemory(name=shm_name)
                        stale.close()
                        stale.unlink()
                    except FileNotFoundError:
                        pass
                    self.shm = SharedMemory(name=shm_name, create=True, size=2**22)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=shm_name)
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            if self._owns_process_group:
                dist.barrier()
            if self.rank == 0:
                try:
                    self.shm.unlink()
                except FileNotFoundError:
                    pass
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        if self._owns_process_group:
            dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and not self.rank
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * max_model_len, self.config.mask_token_id) for _ in range(num_seqs)]
        for state_slot, seq in enumerate(seqs):
            seq.state_slot = state_slot
        self.run(seqs, RunType.PREFILL)
        torch.cuda.empty_cache()
        # Warmup/compile can transiently spike peak memory and overly shrink KV budget.
        torch.cuda.reset_peak_memory_stats()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        if hf_config.model_type == "qwen3_5":
            self._allocate_qwen35_runtime_state(
                target_bytes=self._cache_budget_bytes(free, total)
            )
            return

        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * hf_config.head_dim * hf_config.torch_dtype.itemsize

        target_bytes = int(total * config.gpu_memory_utilization - used - peak + current)
        if target_bytes <= 0:
            # Fallback: if total-based budget is exhausted (often due fragmentation or background usage),
            # try reserving part of currently free memory so we can still make progress.
            fallback_bytes = int(free * min(0.95, max(0.1, config.gpu_memory_utilization)) * 0.9)
            target_bytes = fallback_bytes
            print(
                "[kv-cache] total-based budget <= 0; using free-memory fallback: "
                f"free={free}, total={total}, used={used}, peak={peak}, current={current}, "
                f"fallback_bytes={fallback_bytes}",
                flush=True,
            )

        init_blocks = target_bytes // block_bytes
        if init_blocks <= 0:
            if free < block_bytes:
                raise RuntimeError(
                    "Insufficient GPU memory for KV cache allocation: "
                    f"free={free}, block_bytes={block_bytes}, "
                    f"gpu_memory_utilization={config.gpu_memory_utilization}"
                )
            init_blocks = max(1, int((free * 0.9) // block_bytes))

        blocks = init_blocks
        last_oom = None
        while blocks > 0:
            try:
                model_parameter = next(self.model.parameters())
                self.kv_cache = torch.zeros(
                    2,
                    hf_config.num_hidden_layers,
                    blocks,
                    self.block_size,
                    num_kv_heads,
                    hf_config.head_dim,
                    dtype=model_parameter.dtype,
                    device=model_parameter.device,
                )
                config.num_kvcache_blocks = blocks
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                last_oom = e
                torch.cuda.empty_cache()
                blocks //= 2
        else:
            raise RuntimeError(
                "KV cache allocation failed even after backoff. "
                f"init_blocks={init_blocks}, block_bytes={block_bytes}, free={free}, total={total}"
            ) from last_oom

        if config.num_kvcache_blocks < init_blocks:
            print(
                f"[kv-cache] reduced blocks after OOM backoff: {init_blocks} -> {config.num_kvcache_blocks}",
                flush=True,
            )

        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def _cache_budget_bytes(self, free: int, total: int) -> int:
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        used = total - free
        target = int(
            total * self.config.gpu_memory_utilization - used - peak + current
        )
        if target > 0:
            return target
        return int(
            free
            * min(0.95, max(0.1, self.config.gpu_memory_utilization))
            * 0.9
        )

    def _allocate_qwen35_runtime_state(self, *, target_bytes: int) -> None:
        plan = plan_qwen35_allocations(
            self.config.hf_config,
            tp_size=self.world_size,
            page_size=self.block_size,
            budget_bytes=target_bytes,
            max_active=self.config.max_num_seqs,
        )
        if plan.num_kv_pages <= 0:
            raise RuntimeError(
                "insufficient GPU budget for one Qwen3.5 KV page after recurrent "
                f"state allocation: budget_bytes={target_bytes}, "
                f"state_slot_bytes={plan.state_slot_bytes}, "
                f"max_active={self.config.max_num_seqs}"
            )
        try:
            device = next(self.model.parameters()).device
            self.kv_cache = torch.zeros(
                plan.kv_shape, dtype=plan.kv_dtype, device=device
            )
            self.gdn_state = torch.zeros(
                plan.gdn_shape, dtype=plan.gdn_dtype, device=device
            )
            self.shortconv_state = torch.zeros(
                plan.shortconv_shape, dtype=plan.shortconv_dtype, device=device
            )
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            raise RuntimeError(
                "Qwen3.5 cache allocation exceeded the validated GPU budget: "
                f"kv_shape={plan.kv_shape}, gdn_shape={plan.gdn_shape}, "
                f"shortconv_shape={plan.shortconv_shape}"
            ) from error
        self.config.num_kvcache_blocks = plan.num_kv_pages
        self.model.bind_runtime_state(
            self.gdn_state, self.shortconv_state, self.kv_cache
        )

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        if max_len == 0:
            return None
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        return torch.tensor(block_tables, dtype=torch.int32).cuda()

    @staticmethod
    def _state_slots(seqs: list[Sequence]) -> torch.Tensor:
        if any(seq.state_slot is None for seq in seqs):
            raise RuntimeError("every scheduled sequence requires a state slot")
        return torch.tensor(
            [seq.state_slot for seq in seqs], dtype=torch.int32
        ).cuda()

    @staticmethod
    def _four_axis_positions(
        seq: Sequence,
        *,
        start: int,
        length: int,
        use_prompt_positions: bool = False,
    ) -> torch.Tensor:
        if use_prompt_positions and seq.position_ids is not None:
            positions = torch.as_tensor(seq.position_ids, dtype=torch.int64)
            if positions.shape != (4, length):
                raise ValueError(
                    "sequence position_ids must have shape "
                    f"(4, {length}), found {tuple(positions.shape)}"
                )
            return positions

        base = torch.arange(start, start + length, dtype=torch.int64)
        if seq.rope_delta is None:
            deltas = torch.zeros(4, dtype=torch.int64)
        else:
            deltas = torch.as_tensor(seq.rope_delta, dtype=torch.int64).reshape(-1)
            if deltas.numel() == 1:
                deltas = torch.cat((deltas.new_zeros(1), deltas.expand(3)))
            if deltas.numel() != 4:
                raise ValueError("rope_delta must be a scalar or four-axis value")
        return base.unsqueeze(0) + deltas.unsqueeze(1)

    def _slot_mapping(self, seq: Sequence, start: int, length: int) -> list[int]:
        slots = []
        for position in range(start, start + length):
            block_idx = position // self.block_size
            block_offset = position % self.block_size
            if block_idx >= len(seq.block_table):
                raise RuntimeError("sequence has no KV page for a committed token")
            slots.append(seq.block_table[block_idx] * self.block_size + block_offset)
        return slots

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids, positions, cu_seqlens_q, slot_mapping = [], [], [0], []
        four_axis_positions = []
        valid_lengths = []
        max_seqlen_q = 0
        for seq in seqs:
            seqlen = len(seq)
            input_ids.extend(seq.token_ids)
            positions.extend(range(seqlen))
            four_axis_positions.append(
                self._four_axis_positions(
                    seq, start=0, length=seqlen, use_prompt_positions=True
                )
            )
            valid_lengths.append(seqlen)
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen)
            max_seqlen_q = max(max_seqlen_q, seqlen)
            if seq.block_table:
                slot_mapping.extend(self._slot_mapping(seq, 0, seqlen))

        input_ids = torch.tensor(input_ids, dtype=torch.int64).cuda()
        positions = torch.tensor(positions, dtype=torch.int64).cuda()
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32).cuda()
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32).cuda()
        valid_lengths = torch.tensor(valid_lengths, dtype=torch.int32).cuda()
        position_ids = torch.cat(four_axis_positions, dim=1).cuda()
        set_context(
            run_type=RunType.PREFILL,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_q,
            slot_mapping=slot_mapping,
            state_slots=self._state_slots(seqs),
            valid_lengths=valid_lengths,
            position_ids=position_ids,
            multimodal_payloads=[seq.multimodal_payload for seq in seqs],
            rope_deltas=[seq.rope_delta for seq in seqs],
            is_last_denoise_step=[False] * len(seqs),
            block_length=self.config.block_length
        )
        return input_ids, positions

    def prepare_denoise(self, seqs: list[Sequence]):
        input_ids, positions, cached_lens = [], [], []
        four_axis_positions, valid_lengths = [], []

        for seq in seqs:
            # The query is the current intermediate block
            q_tokens = seq.intermediate_block_tokens
            q_len = len(q_tokens)

            # The context (key/value) is the confirmed part of the sequence
            k_len = len(seq)

            input_ids.extend(q_tokens)
            positions.extend(range(k_len, k_len + q_len))
            cached_lens.append(k_len)
            valid_lengths.append(q_len)
            four_axis_positions.append(
                self._four_axis_positions(seq, start=k_len, length=q_len)
            )

        input_ids = torch.tensor(input_ids, dtype=torch.int64).cuda()
        positions = torch.tensor(positions, dtype=torch.int64).cuda()
        cached_lens = torch.tensor(cached_lens, dtype=torch.int32).cuda()
        valid_lengths = torch.tensor(valid_lengths, dtype=torch.int32).cuda()
        block_tables = self.prepare_block_tables(seqs)

        set_context(
            run_type=RunType.DENOISE,
            context_lens=cached_lens,
            block_tables=block_tables,
            state_slots=self._state_slots(seqs),
            valid_lengths=valid_lengths,
            position_ids=torch.cat(four_axis_positions, dim=1).cuda(),
            multimodal_payloads=[None] * len(seqs),
            rope_deltas=[seq.rope_delta for seq in seqs],
            block_length=self.config.block_length
        )

        return input_ids, positions

    def prepare_commit(self, seqs: list[Sequence]):
        input_ids, positions, cached_lens, slot_mapping = [], [], [], []
        four_axis_positions, valid_lengths = [], []
        for seq in seqs:
            if seq.pending_commit_tokens is None:
                raise RuntimeError("COMMIT requires pending commit tokens")
            commit_tokens = seq.pending_commit_tokens
            prefix_len = len(seq)
            commit_len = len(commit_tokens)
            input_ids.extend(commit_tokens)
            positions.extend(range(prefix_len, prefix_len + commit_len))
            cached_lens.append(prefix_len)
            valid_lengths.append(commit_len)
            slot_mapping.extend(self._slot_mapping(seq, prefix_len, commit_len))
            four_axis_positions.append(
                self._four_axis_positions(
                    seq, start=prefix_len, length=commit_len
                )
            )

        input_ids = torch.tensor(input_ids, dtype=torch.int64).cuda()
        positions = torch.tensor(positions, dtype=torch.int64).cuda()
        cached_lens = torch.tensor(cached_lens, dtype=torch.int32).cuda()
        valid_lengths = torch.tensor(valid_lengths, dtype=torch.int32).cuda()
        set_context(
            run_type=RunType.COMMIT,
            slot_mapping=torch.tensor(slot_mapping, dtype=torch.int32).cuda(),
            context_lens=cached_lens,
            block_tables=self.prepare_block_tables(seqs),
            state_slots=self._state_slots(seqs),
            valid_lengths=valid_lengths,
            position_ids=torch.cat(four_axis_positions, dim=1).cuda(),
            multimodal_payloads=[None] * len(seqs),
            rope_deltas=[seq.rope_delta for seq in seqs],
            block_length=self.config.block_length,
        )
        return input_ids, positions

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor):
        return self.model.compute_logits(self.model(input_ids, positions))

    def run(self, seqs: list[Sequence], run_type: RunType) -> torch.Tensor:
        if run_type == RunType.PREFILL:
            input_ids, positions = self.prepare_prefill(seqs)
        elif run_type == RunType.DENOISE:
            input_ids, positions = self.prepare_denoise(seqs)
        elif run_type == RunType.COMMIT:
            input_ids, positions = self.prepare_commit(seqs)
        else:
            return None

        try:
            logits = self.run_model(input_ids, positions)

            # ARM next-token to current-token alignment applies only to guesses.
            if run_type == RunType.DENOISE and self.config.arm_shift and logits is not None:
                bl = self.config.block_length
                T, V = logits.shape
                if T % bl == 0:
                    logits = logits.view(-1, bl, V).roll(dims=1, shifts=1).reshape(T, V)
        finally:
            reset_context()
        return logits if self.rank == 0 else None

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 256)
        max_global_bs = max_bs * self.config.block_length
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_global_bs, dtype=torch.int64)
        positions = torch.zeros(max_global_bs, dtype=torch.int64)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_global_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(run_type=RunType.DENOISE, context_lens=context_lens[:bs], block_tables=block_tables[:bs], block_length=self.config.block_length)
            global_bs = bs * self.config.block_length
            outputs[:global_bs] = self.model(input_ids[:global_bs], positions[:global_bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:global_bs] = self.model(input_ids[:global_bs], positions[:global_bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
