import atexit
from collections import Counter
from collections.abc import Mapping
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp
# Added imports for profiling
import torch
from torch import nn
from contextlib import nullcontext
import torch.profiler as torch_profiler

from jetengine_ext.config import Config
from jetengine_ext.sampling_params import SamplingParams
from jetengine_ext.engine.sequence import Sequence
from jetengine_ext.engine.scheduler import Scheduler
from jetengine_ext.engine.model_runner import ModelRunner
from jetengine_ext.utils.loader import load_from_hf_model
from jetengine_ext.models.factory import (
    create_model,
    load_input_processor,
    runtime_model_dtype,
)
from jetengine_ext.models.qwen3_5_multimodal import prepare_request


def _resolve_engine_mask_token(config, tokenizer) -> int:
    """Preserve the checkpoint-validated Qwen mask; keep legacy fallback only."""

    if config.hf_config.model_type == "qwen3_5":
        mask_token_id = int(config.mask_token_id)
        checkpoint_mask = getattr(config.hf_config, "mask_token_id", None)
        if checkpoint_mask is None or mask_token_id != int(checkpoint_mask):
            raise ValueError("Qwen3.5 mask_token_id must match the checkpoint config")
        if tokenizer.pad_token_id is not None and mask_token_id == int(tokenizer.pad_token_id):
            raise ValueError("Qwen3.5 mask_token_id must differ from pad_token_id")
        tokenizer_mask = getattr(tokenizer, "mask_token_id", None)
        if tokenizer_mask is not None and int(tokenizer_mask) != mask_token_id:
            raise ValueError("tokenizer mask_token_id disagrees with the Qwen3.5 checkpoint")
        return mask_token_id
    fallback = (
        tokenizer.mask_token_id
        if tokenizer.mask_token_id is not None
        else tokenizer.pad_token_id
    )
    if fallback is None:
        raise ValueError("Model tokenizer must have a mask_token_id or pad_token_id")
    return int(fallback)


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.processor = load_input_processor(config.model, config.hf_config)
        if self.processor is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model,
                use_fast=True,
                trust_remote_code=True,
            )
        else:
            self.tokenizer = self.processor.tokenizer
        config.eos = self.tokenizer.eos_token_id
        config.mask_token_id = _resolve_engine_mask_token(config, self.tokenizer)

        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)

        self.config = config
        self.scheduler = Scheduler(config)
        self.scheduler.consistent_sampling_params = False
        atexit.register(self.exit)

    def offload_parameters(self, include_buffers: bool = False):
        """
        Replace all parameter (and buffer) storages with meta tensors.
        Keeps shapes/dtypes, frees GPU/CPU memory.
        """

        self._require_single_rank_qwen_lifecycle("offload_parameters")

        def offload_parameters_keep_buffers(model: torch.nn.Module):
            """
            Move *parameters* to meta to free memory while keeping buffers unchanged.
            Works for any module tree.
            """
            # 1) Snapshot real buffers (module reference + buffer name + tensor)
            saved_buffers = []
            for mod in model.modules():
                for bname, buf in list(mod._buffers.items()):
                    if buf is not None:
                        saved_buffers.append((mod, bname, buf))

            # 2) Move everything to meta
            model.to_empty(device=torch.device("meta"))

            # 3) Restore the saved, real buffers
            for mod, bname, buf in saved_buffers:
                # Reattach the original tensor (device/dtype preserved)
                mod._buffers[bname] = buf

            torch.cuda.empty_cache()
        if include_buffers:
            self.model_runner.model.to_empty(device=torch.device("meta"))
        else:
            offload_parameters_keep_buffers(self.model_runner.model)

        print("Successfully cleaned old parameters (buffers kept)." if not include_buffers
              else "Successfully cleaned old parameters and buffers.")

    def reload_parameters(self, hf_model: nn.Module):
        self._require_single_rank_qwen_lifecycle("reload_parameters")
        mr = self.model_runner
        if hasattr(mr, "kv_cache"):
            device = mr.kv_cache.device
        else:
            device = next(hf_model.parameters()).device
        dtype = runtime_model_dtype(self.config.hf_config)
        mr.model = create_model(
            self.config.hf_config, device=device, dtype=dtype
        )
        load_from_hf_model(mr.model, hf_model=hf_model)
        if self.config.hf_config.model_type == "qwen3_5" and hasattr(mr, "gdn_state"):
            mr.model.bind_runtime_state(
                mr.gdn_state, mr.shortconv_state, mr.kv_cache
            )

    def sleep(self):
        """Free GPU memory (parameters + KV cache + CUDA graphs) for training."""
        self._require_single_rank_qwen_lifecycle("sleep")
        import gc
        mr = self.model_runner
        # 1. Reset and delete CUDA graphs FIRST (they pin all captured memory)
        if hasattr(mr, 'graphs'):
            for graph in mr.graphs.values():
                graph.reset()
            del mr.graphs
        if hasattr(mr, 'graph_pool'):
            del mr.graph_pool
        # 2. Clear per-layer KV cache references (views into kv_cache tensor)
        for module in mr.model.modules():
            if hasattr(module, 'k_cache'):
                module.k_cache = None
            if hasattr(module, 'v_cache'):
                module.v_cache = None
        # 3. Delete the main KV cache tensor
        if hasattr(mr, 'kv_cache'):
            del mr.kv_cache
        for state_name in ("gdn_state", "shortconv_state"):
            if hasattr(mr, state_name):
                delattr(mr, state_name)
        # 4. Delete model — fully remove from GPU
        del mr.model
        mr.model = None
        # 5. Force GC and release CUDA memory
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"JetEngine sleep: freed all GPU memory. Free: {free/1e9:.1f} GB / {total/1e9:.1f} GB")

    def wake_up(self, hf_model: nn.Module):
        """Recreate model from HF weights and re-allocate KV cache after training."""
        self._require_single_rank_qwen_lifecycle("wake_up")
        mr = self.model_runner
        hf_config = self.config.hf_config
        mr.model = create_model(
            hf_config, device=torch.device("cuda"), dtype=runtime_model_dtype(hf_config)
        )
        load_from_hf_model(mr.model, hf_model=hf_model)
        with torch.device("cuda"):
            mr.allocate_kv_cache()
            if not mr.enforce_eager:
                mr.capture_cudagraph()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"JetEngine wake_up: reloaded. Free: {free/1e9:.1f} GB / {total/1e9:.1f} GB")

    def wake_up_from_path(self, checkpoint_path: str):
        """Recreate model from safetensors checkpoint and re-allocate KV cache.

        Uses JetEngine's own load_model (reads safetensors directly) to bypass
        DeepSpeed ZeRO-3 hooks that would intercept from_pretrained.
        """
        self._require_single_rank_qwen_lifecycle("wake_up_from_path")
        from jetengine_ext.utils.loader import load_model as je_load_model
        mr = self.model_runner
        hf_config = self.config.hf_config
        mr.model = create_model(
            hf_config, device=torch.device("cuda"), dtype=runtime_model_dtype(hf_config)
        )
        # Load directly from safetensors — bypasses DeepSpeed hooks
        je_load_model(mr.model, checkpoint_path, tp_size=1, tp_rank=0)
        # Warmup (triggers compilation, resets peak memory stats for KV budget)
        with torch.device("cuda"):
            if hf_config.model_type == "qwen3_5":
                mr.allocate_kv_cache()
            else:
                mr.warmup_model()
                mr.allocate_kv_cache()
            if not mr.enforce_eager:
                mr.capture_cudagraph()
        # Reset scheduler with new KV cache block count
        self.scheduler = Scheduler(self.config)
        self.scheduler.consistent_sampling_params = False
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"JetEngine wake_up_from_path: reloaded from {checkpoint_path}. Free: {free/1e9:.1f} GB / {total/1e9:.1f} GB")

    def _require_single_rank_qwen_lifecycle(self, operation: str) -> None:
        if (
            self.config.hf_config.model_type == "qwen3_5"
            and self.config.tensor_parallel_size > 1
        ):
            raise RuntimeError(
                f"Qwen3.5 {operation} requires worker-wide lifecycle propagation; "
                "tensor-parallel wake/reload/offload is not implemented"
            )

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(
        self,
        prompt: str | list[int] | Mapping[str, object],
        sampling_params: SamplingParams,
    ):
        multimodal_payload = None
        position_ids = None
        rope_delta = None
        if isinstance(prompt, Mapping):
            if self.processor is None or self.config.hf_config.model_type != "qwen3_5":
                raise ValueError("structured requests require a Qwen3.5 AutoProcessor")
            prepared = prepare_request(
                self.processor,
                prompt,
                self.config.hf_config,
            )
            prompt = prepared.token_ids
            multimodal_payload = prepared.multimodal_payload
            position_ids = prepared.position_ids
            rope_delta = prepared.rope_delta
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        if (
            isinstance(prompt, list)
            and self.config.hf_config.model_type != "qwen3_5"
        ):
            if self.tokenizer.pad_token_id in prompt:
                start = prompt.index(self.tokenizer.pad_token_id) + 1
                prompt = prompt[start:]
        seq = Sequence(
            prompt,
            self.config.mask_token_id,
            sampling_params,
            multimodal_payload=multimodal_payload,
            position_ids=position_ids,
            rope_delta=rope_delta,
        )
        seq.eos_token_id = self.tokenizer.eos_token_id
        self.scheduler.add(seq)

    def step(self):
        scheduled_seqs, run_type = self.scheduler.schedule()
        if scheduled_seqs is None:
            running = getattr(self.scheduler, "running", [])
            if running:
                block_manager = self.scheduler.block_manager
                needed = [seq.num_new_blocks_needed(block_manager.block_size) for seq in running]
                statuses = dict(Counter(seq.status.name for seq in running))
                raise RuntimeError(
                    "Scheduler stalled with active sequences but no schedulable batch: "
                    f"running={len(running)}, free_blocks={len(block_manager.free_block_ids)}, "
                    f"needed_blocks_min={min(needed)}, needed_blocks_max={max(needed)}, "
                    f"statuses={statuses}"
                )
            return [], 0 # Nothing to run

        try:
            logits = self.model_runner.call("run", scheduled_seqs, run_type)
        except Exception:
            self.scheduler.abort(scheduled_seqs)
            raise
        self.scheduler.postprocess(scheduled_seqs, logits, run_type)

        #finished_outputs = [(seq.seq_id, seq.completion_token_ids) for seq in scheduled_seqs if seq.is_finished]

        finished_outputs = [
            (seq.seq_id, seq.completion_token_ids, seq.first_unmask_steps)
            for seq in scheduled_seqs
            if seq.is_finished
        ]

        # Throughput calculation needs to be adapted for block-wise generation
        num_tokens = [self.scheduler.running[i].num_to_transfer if hasattr(self.scheduler.running[i], 'num_to_transfer') else 0 for i in range(len(self.scheduler.running))]
        return finished_outputs, sum(num_tokens)

    def is_finished(self):
        return self.scheduler.is_finished()




    def _clean_token_ids(self, token_ids):
        # Accept tensors, numpy ints, etc.
        try:
            token_ids = list(token_ids)
        except Exception:
            token_ids = [token_ids]

        vocab_size = getattr(self.tokenizer, "vocab_size", None)
        special_ids = set(getattr(self.tokenizer, "all_special_ids", []) or [])
        mask_id = getattr(self.config, "mask_token_id", None)

        cleaned = []
        for t in token_ids:
            if t is None or t < 0 or t == mask_id or t >= vocab_size:
                if t not in special_ids:
                    cleaned.append(0)
                    continue
            cleaned.append(t)
        return cleaned

    def _safe_decode(self, token_ids):
        ids = self._clean_token_ids(token_ids)
        # skip_special_tokens can be True or False; doesn't affect the None issue
        return self.tokenizer.decode(ids, skip_special_tokens=False)



    def generate(
        self,
        prompts: list[str | list[int] | Mapping[str, object]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
        # New optional profiling controls
        profile: bool = False,
        profile_dir: str | None = None,
    ) -> list[str]:
        # ... (This method remains largely the same, but the progress bar will update differently) ...
        # The logic inside the `while not self.is_finished()` loop correctly calls `self.step()`
        # and collects outputs.
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
            self.scheduler.consistent_sampling_params = True
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}

        total_generated_tokens = 0
        start_time = perf_counter()

        # Setup profiler context
        activities = [torch_profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch_profiler.ProfilerActivity.CUDA)
        trace_dir = profile_dir or "profiler_traces"
        prof_ctx = (
            torch_profiler.profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
                on_trace_ready=torch_profiler.tensorboard_trace_handler(trace_dir),
            )
            if profile else nullcontext()
        )

        with prof_ctx as prof:
            while not self.is_finished():
                output, num_processed = self.step()
                if profile:
                    prof.step()
                total_generated_tokens += num_processed

                throughput = total_generated_tokens / (perf_counter() - start_time)
                if use_tqdm:
                    pbar.set_postfix({"Throughput": f"{int(throughput)} tok/s"})

                #for seq_id, token_ids in output:
                #    outputs[seq_id] = token_ids
                for seq_id, token_ids, unmask_times in output:
                    outputs[seq_id] = {"token_ids": token_ids, "unmask_times": unmask_times}
                    if use_tqdm:
                        pbar.update(1)

        #outputs = [outputs[seq_id] for seq_id in sorted(outputs)]
        #outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        outputs = [outputs[seq_id] for seq_id in sorted(outputs)]
        outputs = [
            {
                "text": self._safe_decode(item["token_ids"]),
                "token_ids": self._clean_token_ids(item["token_ids"]),
                "first_unmask_times": item["unmask_times"],   # 与 token_ids 等长
            }
            for item in outputs
        ]

        if use_tqdm:
            pbar.close()
        return outputs

    def generate_streaming(
        self,
        prompts: list[str | list[int] | Mapping[str, object]],
        sampling_params: SamplingParams | list[SamplingParams],
        max_active: int | None = None,
        use_tqdm: bool = True,
        # New optional profiling controls
        profile: bool = False,
        profile_dir: str | None = None,
    ) -> list[str]:
        """
        Stream prompts through the engine while keeping up to `max_active` sequences running.
        As sequences finish, new prompts are added from the pending list to maximize GPU utilization.
        """
        total = len(prompts)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * total
            self.scheduler.consistent_sampling_params = True

        if max_active is None:
            max_active = getattr(self.scheduler, "max_num_seqs", 32)

        if use_tqdm:
            pbar = tqdm(total=total, desc="Generating", dynamic_ncols=True)

        outputs: dict[int, list[int]] = {}
        pending_idx = 0

        # Prime initial requests up to capacity
        initial = min(max_active, total)
        for i in range(initial):
            self.add_request(prompts[i], sampling_params[i])
        pending_idx = initial

        total_generated_tokens = 0
        start_time = perf_counter()

        # Setup profiler context
        activities = [torch_profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch_profiler.ProfilerActivity.CUDA)
        trace_dir = profile_dir or "profiler_traces"
        prof_ctx = (
            torch_profiler.profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
                on_trace_ready=torch_profiler.tensorboard_trace_handler(trace_dir),
            )
            if profile else nullcontext()
        )

        with prof_ctx as prof:
            while not self.is_finished() or pending_idx < total:
                # Top up to capacity before each step
                running = getattr(self.scheduler, "running", [])
                deficit = max_active - len(running)
                while deficit > 0 and pending_idx < total:
                    self.add_request(prompts[pending_idx], sampling_params[pending_idx])
                    pending_idx += 1
                    deficit -= 1

                output, num_processed = self.step()
                if profile:
                    prof.step()
                total_generated_tokens += num_processed

                if use_tqdm:
                    throughput = total_generated_tokens / (perf_counter() - start_time + 1e-6)
                    pbar.set_postfix({"Throughput": f"{int(throughput)} tok/s"})
                    pbar.update(len(output))

                #for seq_id, token_ids in output:
                #    outputs[seq_id] = token_ids
                for seq_id, token_ids, unmask_times in output:
                    outputs[seq_id] = {"token_ids": token_ids, "unmask_times": unmask_times}

        #outputs_list = [outputs[seq_id] for seq_id in sorted(outputs)]
        #results = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs_list]
        outputs_list = [outputs[seq_id] for seq_id in sorted(outputs)]
        results = [
            {
                "text": self._safe_decode(item["token_ids"]),
                "token_ids": self._clean_token_ids(item["token_ids"]),
                "first_unmask_times": item["unmask_times"],
            }
            for item in outputs_list
        ]

        if use_tqdm:
            pbar.close()
        return results
