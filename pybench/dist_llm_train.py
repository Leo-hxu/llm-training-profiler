"""
dist_llm_train.py

Distributed burn-in training loop for realistic power profiling.

Key features:
- multi-GPU / multi-node via Hugging Face Accelerate
- full / LoRA / QLoRA (auto fallback if PEFT/bitsandbytes missing)
- sync_mode:
    async = delay gradient sync until accumulation boundary (accelerator.accumulate)
    sync  = sync gradients every microbatch, manual accumulation
- sleep_every / sleep_sec to force cooldown phases for power profiling
- compatible with power logging via:
    nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,utilization.gpu,utilization.memory \
               --format=csv -lms 100 > power_log.csv
"""

import os
import platform
import time
from datetime import datetime
import argparse
from itertools import cycle

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoConfig
from accelerate import Accelerator

try:
    from transformers.utils import import_utils as _tf_import_utils
    if not hasattr(_tf_import_utils, "is_torch_fx_available"):
        def _is_torch_fx_available():
            return False
        _tf_import_utils.is_torch_fx_available = _is_torch_fx_available
except Exception:
    pass

try:
    from transformers.cache_utils import DynamicCache as _DynamicCache
    if not hasattr(_DynamicCache, "from_legacy_cache"):
        @classmethod
        def _from_legacy_cache(cls, past_key_values=None):
            cache = cls()
            if past_key_values is None:
                return cache
            if isinstance(past_key_values, cls):
                return past_key_values
            try:
                for layer_idx, layer_past in enumerate(past_key_values):
                    if layer_past is None or len(layer_past) < 2:
                        continue
                    key_states, value_states = layer_past[0], layer_past[1]
                    cache.update(key_states, value_states, layer_idx)
                return cache
            except Exception:
                return cache
        _DynamicCache.from_legacy_cache = _from_legacy_cache
except Exception:
    pass

# Optional PEFT imports (for LoRA / QLoRA)
try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

# =================================================
# Dtype / method selection
# =================================================


def get_device_map():
    # TP: single process sees multiple GPUs -> shard with "auto"
    # DP: one process per GPU -> pin to local_rank
    mode = os.getenv("PARALLEL_MODE", "tp").lower()
    if mode == "tp":
        return "auto", None
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return {"": local_rank}, local_rank


def pick_dtype_for_this_node() -> torch.dtype:
    """Pick dtype automatically based on GPU architecture."""
    mix = os.getenv("MIXED_PRECISION", "no").lower()

    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:
            return torch.bfloat16  # A100/H100
        else:
            return torch.float16   # RTX8000/V100/T4
    else:
        return torch.float16


def apply_lora(model, method, lora_r=64, lora_alpha=16, lora_dropout=0.05):
    """
    Add LoRA adapters if method is lora/qlora.
    qlora: also prep for k-bit fine-tuning.
    """
    if method == "full":
        # full fine-tune: do nothing
        print("[INFO] method=full, training all params (no LoRA).", flush=True)
        return model
    else:
        print(f"[INFO] method={method}, applying LoRA adapters.", flush=True)
        if method == "qlora":
            # prepare_model_for_kbit_training puts model in k-bit friendly state
            model = prepare_model_for_kbit_training(model)

        module_names = {name.split(".")[-1] for name, _ in model.named_modules() if name}
        preferred = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "wq", "wk", "wv", "wo", "w1", "w2", "w3",
            "query_key_value", "c_attn", "c_proj",
            "dense_h_to_4h", "dense_4h_to_h", "dense",
        ]
        target_modules = [name for name in preferred if name in module_names]
        if not target_modules:
            target_modules = "all-linear"
        print(f"[INFO] LoRA target_modules={target_modules}", flush=True)

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
        return model


def load_model_and_tokenizer(repo_id, method):
    """
    Load tokenizer + model.
    - full/lora: load in dtype
    - qlora: load_in_4bit + dtype
    """

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        repo_id,
        use_fast=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # load model
    device_map, local_rank = get_device_map()

    config = None
    try:
        config = AutoConfig.from_pretrained(
            repo_id,
            trust_remote_code=True,
        )
        rope_scaling = getattr(config, "rope_scaling", None)
        if isinstance(rope_scaling, dict) and "type" not in rope_scaling:
            rope_scaling = dict(rope_scaling)
            rope_scaling["type"] = rope_scaling.get("rope_type", "default")
            config.rope_scaling = rope_scaling
            print(
                f"[INFO] normalized rope_scaling.type={rope_scaling['type']} for {repo_id}",
                flush=True,
            )
    except Exception as error:
        print(f"[WARN] config normalization skipped for {repo_id}: {error}", flush=True)

    common_kwargs = dict(
        pretrained_model_name_or_path=repo_id,
        config=config,
        device_map=device_map,
        attn_implementation="eager",      # safest across envs
        low_cpu_mem_usage=True,           # stream weights on CPU side
        trust_remote_code=True,
    )

    def _safe_from_pretrained(**kwargs):
        try:
            return AutoModelForCausalLM.from_pretrained(**kwargs)
        except KeyError as error:
            missing_key = str(error).strip("'")
            cfg = kwargs.get("config", None)
            rope_scaling = getattr(cfg, "rope_scaling", None) if cfg is not None else None
            if missing_key in {"type", "factor"} and rope_scaling is not None:
                print(
                    f"[WARN] incompatible rope_scaling schema ({missing_key}) for {repo_id}; retrying with rope_scaling=None",
                    flush=True,
                )
                cfg.rope_scaling = None
                kwargs["config"] = cfg
                return AutoModelForCausalLM.from_pretrained(**kwargs)
            raise

    print(f"[INFO] loading {repo_id} with method={method}")
    if method in {"full", "lora"}:
        print(
            f"[INFO] Prefetching {repo_id} ({method}, FP16 base weights).", flush=True)
        model = _safe_from_pretrained(
            **common_kwargs,
            dtype=pick_dtype_for_this_node(),
        )
    elif method == "qlora":
        print(
            f"[INFO] Prefetching {repo_id} (QLoRA, 4-bit quant).", flush=True)
        if repo_id.startswith("openai"):
            model = _safe_from_pretrained(
                **common_kwargs,
            )
        else:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=pick_dtype_for_this_node(),
            )
            model = _safe_from_pretrained(
                **common_kwargs,
                quantization_config=bnb_cfg,
            )
    else:
        raise ValueError(
            f"Unknown method={method}. Use 'full' | 'lora' | 'qlora'.")

    # Apply (Q)LoRA if needed
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    model = apply_lora(model, method)

    # Sanity print
    first_param = next(model.parameters())
    print(f"[INFO] Model dtype: {first_param.dtype}", flush=True)

    return model, tokenizer

# =================================================
# Shared training utilities
# =================================================


def timestamp():
    """Return current time as HH:MM:SS string."""
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def log(stage, state, msg=""):
    """Unified logging helper with timestamp and stage labels."""
    print(f"[{timestamp()}][{stage.upper()}][{state.upper()}] {msg}", flush=True)


def info_env():
    """
    Print environment info once at the start.
    Helps when comparing across clusters/nodes later.
    """
    hf_home = os.environ.get(
        "HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    has_token = bool(os.environ.get("HUGGINGFACE_HUB_TOKEN"))

    print("========== ENV INFO ==========")
    print(f"[INFO] Python version          : {platform.python_version()}")
    print(f"[INFO] PyTorch version         : {torch.__version__}")
    print(f"[INFO] HF_HOME                 : {hf_home}")
    print(f"[INFO] HF token detected       : {'YES' if has_token else 'NO'}")

    print(f"[INFO] torch.cuda.is_available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(
            f"[INFO] bfloat16 supported      : {torch.cuda.is_bf16_supported()}")
        print(f"[INFO] cuda.device_count       : {torch.cuda.device_count()}")
        print(
            f"[INFO] cuda.device_name        : {torch.cuda.get_device_name(0)}")
        print(
            f"[INFO] cuda.device_memory      : {torch.cuda.get_device_properties(0).total_memory / (1024**3)}")
    chosen_dtype = pick_dtype_for_this_node()
    print(f"[INFO] chosen dtype            : {chosen_dtype}")
    print("================================")

# =================================================
# Dataset / DataLoader
# =================================================


class AlpacaDataset(Dataset):
    """
    Wraps 'tatsu-lab/alpaca'.

    Each sample has:
      instruction: "Explain X"
      input:       "" or some context
      output:      "Answer ..."

    We build a single prompt-response string and train the model to predict all tokens.
    For power profiling we don't need fancy masking.
    """

    def __init__(self, tokenizer, seq_len, split="train", size_limit=128):
        """
        tokenizer : HF tokenizer
        seq_len   : int, truncate/pad length
        split     : "train" (alpaca only has train but we keep arg for clarity)
        size_limit: how many samples to keep (we just need a small loop source)

        We'll repeat samples cyclically anyway.
        """
        raw = load_dataset("tatsu-lab/alpaca")[split]  # auto-download
        raw = raw.select(range(min(size_limit, len(raw))))
        self.samples = []

        for ex in raw:
            instr, inp, out = ex["instruction"], ex["input"], ex["output"]

            # A common supervised fine-tuning prompt style:
            # you can tune this formatting if you want to match a specific lab style
            if inp.strip():
                text = f"### Instruction:\n{instr}\n\n### Input:\n{inp}\n\n### Response:\n{out}"
            else:
                text = f"### Instruction:\n{instr}\n\n### Response:\n{out}"

            tok = tokenizer(
                text,
                truncation=True,
                max_length=seq_len,
                padding="max_length",
                return_tensors="pt",
            )

            input_ids = tok["input_ids"].squeeze(0)
            attention_mask = tok["attention_mask"].squeeze(0)
            # predict next token everywhere (simplest causal LM objective)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

            self.samples.append((input_ids, attention_mask, labels))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]


def make_loader(tokenizer, seq_len, batch_size, dataset_size_limit, pin_memory):
    """
    num_workers is fixed to 0 for HPC determinism.
    pin_memory optionally enables page-locked host memory for faster transfer.
    """
    ds = AlpacaDataset(
        tokenizer,
        seq_len=seq_len,
        split="train",
        size_limit=dataset_size_limit,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=pin_memory,
    )


# =================================================
# Main training loop (both modes)
# =================================================

def run_burn(
    accelerator,
    model,
    loader,
    total_steps,
    accum_steps,
    lr,
    warmup_steps,
    print_every,
    seq_len,
    batch_size,
    sleep_every,
    sleep_sec,
    sync_mode,
    ckpt_dir="checkpoints",
    ckpt_every=0,
    ckpt_mode="fullstate",
):
    """
    Unified burn loop.

    sync_mode = "async":
        - Use accelerator.accumulate(model).
        - Delay gradient sync until accumulation boundary.
        # You don't all-reduce every microbatch.

    sync_mode = "sync":
        - No accelerator.accumulate.
        - Manually do loss/accum_steps and accumulate grads.
        - Every backward() will sync gradients across processes immediately.
        - Only step optimizer after 'accum_steps' microbatches.

    sync_mode = "local":
        - Gradients never synchronize between ranks. Each rank trains on its own data.
        - Good for measuring pure per-GPU compute power with near-zero network cost.
    """

    model.train()

    # build optimizer + warmup scheduler
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: min(1.0, s / max(1, warmup_steps)))

    # Let Accelerate wrap everything for distributed execution.
    ddp_model, optimizer, loader, scheduler = accelerator.prepare(
        model, optimizer, loader, scheduler
    )

    data_iter = cycle(loader)

    running_loss = 0.0  # tracked only on main process for logging
    wall_start = time.time()

    if accelerator.is_main_process:
        print(f"[INFO] run_burn start sync_mode={sync_mode}", flush=True)
        print(
            f"[INFO] gradient_accumulation steps = {accum_steps}", flush=True)

    # helper: log + optional idle sleep
    def _log_and_maybe_sleep(step_idx, effective_accum):
        nonlocal running_loss, wall_start

        # log only on main process
        if accelerator.is_main_process and (step_idx % print_every == 0):
            elapsed = time.time() - wall_start
            avg_loss = running_loss / print_every if print_every > 0 else 0.0

            # rough tokens per printed block
            tokens = seq_len * batch_size * effective_accum * print_every
            tput = tokens / max(elapsed, 1e-6)

            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"[step {step_idx:04d}] "
                f"loss={avg_loss:.4f} "
                f"lr={lr_now:.2e} "
                f"tokens/s={tput:.1f}", flush=True
            )

            running_loss = 0.0
            wall_start = time.time()

        # optional idle pause for power profiling
        if sleep_every > 0 and (step_idx % sleep_every == 0):
            # sync CUDA work so the pause is "flat"
            accelerator.wait_for_everyone()
            torch.cuda.synchronize()

            log("SLEEP", "begin", f"sleeping {sleep_sec}s at step {step_idx}")
            t_sleep = time.perf_counter()
            time.sleep(sleep_sec)
            dt = time.perf_counter() - t_sleep
            log("SLEEP", "end",
                f"step={step_idx} | requested={sleep_sec}s | actual={dt:.3f}s")

    def _save_checkpoint(global_step, last_loss):
        # quick exits that are safe on all ranks
        if ckpt_every <= 0:
            return
        if global_step % ckpt_every != 0:
            return

        # path and start log
        os.makedirs(ckpt_dir, exist_ok=True)
        if ckpt_mode == "fullstate":
            path = os.path.join(ckpt_dir, f"step_{global_step:06d}.pt")
        else:
            path = os.path.join(ckpt_dir, f"step_{global_step:06d}")
        log("CKPT", "begin", f"step={global_step} | mode={ckpt_mode} | path={path}")
        t_ckpt = time.perf_counter()

        if ckpt_mode == "fullstate":
            # gather a consolidated model state (safe with DDP/FSDP)
            model_state = accelerator.get_state_dict(ddp_model)

            state = {
                "global_step": int(global_step),
                "loss": float(last_loss) if last_loss is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "model": model_state,
                "meta": {
                    "accum_steps": int(accum_steps),
                    "sync_mode": str(sync_mode),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            }

            # write once from rank 0; accelerator.save is safe with distributed setups
            accelerator.save(state, path)
        else:
            if accelerator.is_main_process:
                os.makedirs(path, exist_ok=True)
                unwrapped = accelerator.unwrap_model(ddp_model)
                unwrapped.save_pretrained(path, safe_serialization=True)
            accelerator.wait_for_everyone()

        dt = time.perf_counter() - t_ckpt
        log("CKPT", "end",
            f"step={global_step} | mode={ckpt_mode} | duration={dt:.3f}s | saved={path}")

    if accelerator.is_main_process:
        print(f"[INFO] run_burn start sync_mode={sync_mode}", flush=True)
        print(
            f"[INFO] gradient_accumulation steps = {accum_steps}", flush=True)

    if sync_mode == "async":
        global_step = 0  # count "real" optimizer steps

        # async mode: rely on accelerator.accumulate for accumulation + delayed sync
        for micro_step in range(1, total_steps + 1):
            with accelerator.accumulate(ddp_model):
                input_ids, attn, labels = next(data_iter)

                # Forward
                if accelerator.is_main_process:
                    log("FORWARD", "start", f"micro_step={micro_step}")
                    t_fwd = time.perf_counter()
                out = ddp_model(
                    input_ids=input_ids,
                    attention_mask=attn,
                    labels=labels,
                )
                if accelerator.is_main_process:
                    dt = time.perf_counter() - t_fwd
                    log("FORWARD", "end",
                        f"duration={dt:.3f}s | loss={out.loss.item():.4f}")

                # Backward
                if accelerator.is_main_process:
                    log("BACKWARD", "start")
                    t_bwd = time.perf_counter()
                # in async mode we DO NOT divide loss
                accelerator.backward(out.loss)
                if accelerator.is_main_process:
                    dt = time.perf_counter() - t_bwd
                    log("BACKWARD", "end", f"duration={dt:.3f}s")
                    # only rank 0 touches running_loss (and does .item()).
                    running_loss += out.loss.item()

                # Step
                if accelerator.sync_gradients:
                    if accelerator.is_main_process:
                        log("STEP", "begin")
                        t_step = time.perf_counter()
                    # only called at accumulation boundary
                    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                    global_step += 1  # one effective update
                    if accelerator.is_main_process:
                        dt = time.perf_counter() - t_step
                        log("STEP", "done",
                            f"duration={dt:.3f}s | global_step={global_step}")

                    if accelerator.is_main_process:
                        _save_checkpoint(global_step=global_step,
                                         last_loss=out.loss.item())

                        # log & sleep after each outer loop step_idx
                        _log_and_maybe_sleep(
                            step_idx=global_step,
                            effective_accum=accelerator.gradient_accumulation_steps,
                        )
                    torch.cuda.synchronize()
                    accelerator.wait_for_everyone()

    elif sync_mode == "sync":
        accum_count = 0
        global_step = 0  # counts real optimizer steps

        while global_step < total_steps:
            input_ids, attn, labels = next(data_iter)

            out = ddp_model(
                input_ids=input_ids,
                attention_mask=attn,
                labels=labels,
            )

            # average loss across microbatches
            loss = out.loss / accum_steps
            accelerator.backward(loss)

            # only main process tracks running_loss for printing
            if accelerator.is_main_process:
                running_loss += loss.item()

            accum_count += 1
            # Once we have accum_steps microbatches, we do a real optimizer step.
            if accum_count == accum_steps:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in ddp_model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

                global_step += 1
                accum_count = 0

                # log + optional sleep
                _log_and_maybe_sleep(
                    step_idx=global_step,
                    effective_accum=accelerator.gradient_accumulation_steps,
                )

    elif sync_mode == "local":
        accum_count = 0
        global_step = 0

        while global_step < total_steps:
            input_ids, attn, labels = next(data_iter)

            out = ddp_model(
                input_ids=input_ids,
                attention_mask=attn,
                labels=labels,
            )

            loss = out.loss / accum_steps

            # keep *everything* inside no_sync, including step, so we promise
            # "never talk to other ranks at all"
            with accelerator.no_sync(ddp_model):
                loss.backward()

                if accelerator.is_main_process:
                    running_loss += loss.item()

                accum_count += 1
                if accum_count == accum_steps:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in ddp_model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                    global_step += 1
                    accum_count = 0

                    _log_and_maybe_sleep(
                        step_idx=global_step,
                        effective_accum=accum_steps,
                    )

    else:
        raise ValueError(
            f"Unknown sync_mode '{sync_mode}', expected async|sync|local")


# =========================================================
# Argparse
# =========================================================

def parse_args():
    p = argparse.ArgumentParser()

    # model mode
    p.add_argument("--model", type=str, required=True,
                   help="Hugging Face model ID, e.g. mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--method", type=str, default="full",
                   choices=["full", "lora", "qlora"],
                   help="Training mode: full / lora / qlora")
    p.add_argument("--pin_memory", action="store_true",
                   help="Use page-locked CPU memory for quicker GPU data loading")
    p.add_argument("--sync_mode", type=str, default="async",
                   choices=["async", "sync", "local"],
                   help='async = delayed gradient sync using accelerator.accumulate; '
                        'sync = sync every microbatch and step only after accum_steps')
    p.add_argument("--sleep_every", type=int, default=0,
                   help="Sleep every N steps (0 = disable)")
    p.add_argument("--sleep_sec", type=float, default=0.0,
                   help="Seconds to sleep when triggered")

    # data / shape
    p.add_argument("--seq_len", type=int, default=512,
                   help="tokenized sequence length")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Microbatch size per process")
    p.add_argument("--dataset_size", type=int, default=128,
                   help="how many Alpaca samples to load")

    # training schedule
    p.add_argument("--accum_steps", type=int, default=4,
                   help="gradient accumulation steps")
    p.add_argument("--total_steps", type=int, default=200,
                   help="Number of training steps to run")

    # optimization
    p.add_argument("--lr", type=float, default=2e-4, help="base learning rate")
    p.add_argument("--warmup_steps", type=int,
                   default=5, help="linear warmup steps")
    p.add_argument("--print_every", type=int,
                   default=10, help="logging interval")
    p.add_argument("--ckpt_every", type=int, default=0,
                   help="save checkpoint every N optimizer steps (0 disables)")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints",
                   help="checkpoint directory")
    p.add_argument("--ckpt_mode", type=str, default="fullstate",
                   choices=["light", "fullstate"],
                   help="light: save model/adapters only; fullstate: save optimizer+scheduler+model")

    return p.parse_args()

# =================================================
# Main
# =================================================


if __name__ == "__main__":
    # info_env()

    args = parse_args()

    # Pick dtype and resolve method (full / lora / qlora with fallbacks)
    dtype = pick_dtype_for_this_node()

    # load model + tokenizer according to method
    model, tokenizer = load_model_and_tokenizer(
        repo_id=args.model,
        method=args.method,
    )

    # build dataloader
    loader = make_loader(
        tokenizer=tokenizer,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        dataset_size_limit=args.dataset_size,
        pin_memory=args.pin_memory
    )

    # build Accelerator (this sets up distributed world)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.accum_steps,
    )

    # burn loop
    run_burn(
        accelerator=accelerator,
        model=model,
        loader=loader,
        total_steps=args.total_steps,
        accum_steps=args.accum_steps,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        print_every=args.print_every,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        sleep_every=args.sleep_every,
        sleep_sec=args.sleep_sec,
        sync_mode=args.sync_mode,
        ckpt_dir=args.ckpt_dir,
        ckpt_every=args.ckpt_every,
        ckpt_mode=args.ckpt_mode,
    )
