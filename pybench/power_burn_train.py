"""
power_burn_train.py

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
import argparse
from itertools import cycle

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from accelerate import Accelerator
from transformers import BitsAndBytesConfig

# Optional PEFT imports (for LoRA / QLoRA)
try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

# =================================================
# Dtype / method selection
# =================================================


def pick_dtype_for_this_node() -> torch.dtype:
    """Pick dtype automatically based on GPU architecture."""
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:
            return torch.bfloat16  # A100/H100
        else:
            return torch.float16   # RTX8000/V100/T4
    else:
        return torch.float16


def check_train_method(method: str):
    """
    Unified logic for full / lora / qlora:
    - Checks PEFT availability for LoRA/QLoRA.
    - Checks bitsandbytes for QLoRA.
    - Returns (final_method, use_4bit)
    """
    try:
        import bitsandbytes as bnb  # noqa
        BNB_AVAILABLE = True
    except ImportError:
        BNB_AVAILABLE = False

    if method in ("lora", "qlora") and not PEFT_AVAILABLE:
        print("[WARN] PEFT not installed. Falling back to full fine-tune.")
        return "full", False

    if method == "qlora":
        if not BNB_AVAILABLE:
            print("[WARN] bitsandbytes not installed. Fallback to LoRA (no 4-bit).")
            return "lora", False
        return "qlora", True

    if method == "lora":
        return "lora", False

    return "full", False


def apply_lora(model, method, lora_r=64, lora_alpha=16, lora_dropout=0.05):
    """
    Add LoRA adapters if method is lora/qlora.
    qlora: also prep for k-bit fine-tuning.
    """
    if method == "full":
        # full fine-tune: do nothing
        print("[INFO] method=full → training all params (no LoRA).")
        return model
    else:
        print(f"[INFO] method={method} → applying LoRA adapters.")
        if method == "qlora":
            # prepare_model_for_kbit_training puts model in k-bit friendly state
            model = prepare_model_for_kbit_training(model)

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
        return model


def load_model_and_tokenizer(repo_id, method, dtype, use_4bit):
    """
    Load tokenizer + model.
    - full/lora: load in dtype
    - qlora: load_in_4bit + dtype
    """

    tokenizer = AutoTokenizer.from_pretrained(
        repo_id,
        use_fast=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {}

    # In distributed mode (WORLD_SIZE>1), do NOT use device_map="auto".
    # Let Accelerate/DDP place parameters on the correct local GPU.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    dm_raw = os.environ.get("DEVICE_MAP")
    dm = None if (not dm_raw or dm_raw.lower() == "none") else dm_raw


    if world_size == 1:
        # single-process: allow explicit DEVICE_MAP, else use auto
        load_kwargs["device_map"] = dm if dm else "auto"
    else:
        # multi-process: avoid passing device_map at all
        # (only keep it if user explicitly sets a non-auto map)
        if dm and dm.lower() not in ("auto", "none"):
            load_kwargs["device_map"] = dm


    # qlora means: load model in 4-bit with bitsandbytes to save memory
    if method == "qlora":
        # 4-bit quantized base, then LoRA
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,   # dtype 是 torch.bfloat16 / torch.float16
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs.update({
            "quantization_config": bnb_config,
            "torch_dtype": dtype,
        })
        # 多卡 DDP/Accelerate 时，别用 device_map="auto"
        load_kwargs.pop("device_map", None)
    else:
        load_kwargs.update({
            "torch_dtype": dtype,
    })
    print(f"[INFO] loading {repo_id} with method={method}")
    model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs)
    model = apply_lora(model, method)
    return model, tokenizer

# =================================================
# Shared training utilities
# =================================================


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
    use_8bit = os.environ.get("USE_8BIT_ADAM", "0") == "1"
    if use_8bit:
        from bitsandbytes.optim import AdamW8bit
        optimizer = AdamW8bit(model.parameters(), lr=lr)
        if accelerator.is_main_process:
            print("[INFO] optimizer = AdamW8bit (bitsandbytes)")
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        if accelerator.is_main_process:
            print("[INFO] optimizer = AdamW (torch)")

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: min(1.0, s / max(1, warmup_steps)),
    )

    # Let Accelerate wrap everything for distributed execution.
    # We wrap model/optimizer/loader/scheduler the same way for both modes.
    model, optimizer, loader, scheduler = accelerator.prepare(
        model, optimizer, loader, scheduler
    )
    ddp_model = model
    data_iter = cycle(loader)

    # optimizer step counter and checkpoint directory
    opt_step = 0
    run_tag = os.environ.get("RUN_TAG", "run")
    ckpt_dir = os.path.join(args.ckpt_root, run_tag)
    os.makedirs(ckpt_dir, exist_ok=True)

    running_loss = 0.0  # tracked only on main process for logging
    wall_start = time.time()

    if accelerator.is_main_process:
        print(f"[INFO] run_burn start sync_mode={sync_mode}")
        print(f"[INFO] gradient_accumulation steps = {accum_steps}")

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
                f"tokens/s={tput:.1f}"
            )

            running_loss = 0.0
            wall_start = time.time()

        # optional idle pause for power profiling
        if sleep_every > 0 and (step_idx % sleep_every == 0):
            # sync CUDA work so the pause is "flat"
            accelerator.wait_for_everyone()
            torch.cuda.synchronize()
            if accelerator.is_main_process:
                print(f"[INFO] sleeping {sleep_sec}s at step {step_idx}")
            time.sleep(sleep_sec)
            torch.cuda.synchronize()
            accelerator.wait_for_everyone()

    if sync_mode == "async":
        # async mode: rely on accelerator.accumulate for accumulation + delayed sync
        for step_idx in range(1, total_steps + 1):
            with accelerator.accumulate(ddp_model):
                input_ids, attn, labels = next(data_iter)

                out = ddp_model(
                    input_ids=input_ids,
                    attention_mask=attn,
                    labels=labels,
                )

                # in async mode we DO NOT divide loss
                loss = out.loss
                accelerator.backward(loss)

                # only main process touches running_loss
                if accelerator.is_main_process:
                    # only rank 0 touches running_loss (and does .item()).
                    running_loss += loss.item()

                if accelerator.sync_gradients:
                    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

                    if args.ckpt_every and (opt_step % args.ckpt_every == 0):
                        accelerator.wait_for_everyone()

                        if args.ckpt_mode == "fullstate":
                            accelerator.save_state(
                                output_dir=os.path.join(ckpt_dir, f"optstep_{opt_step:06d}")
                            )
                        else:
                            if accelerator.is_main_process:
                                out = os.path.join(ckpt_dir, f"optstep_{opt_step:06d}")
                                os.makedirs(out, exist_ok=True)
                                unwrapped = accelerator.unwrap_model(model)
                                unwrapped.save_pretrained(out, safe_serialization=True)

                        accelerator.print(f"[CKPT] saved opt_step={opt_step} mode={args.ckpt_mode}")

                    scheduler.step()

                # log & sleep after each outer loop step_idx
                _log_and_maybe_sleep(
                    step_idx=step_idx,
                    effective_accum=accelerator.gradient_accumulation_steps,
                )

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
                   choices=["async", "sync"],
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

    p.add_argument("--ckpt_mode", type=str, default="light",
                   choices=["light","fullstate"],
                   help="light: save model weights only on rank0; fullstate: accelerator.save_state")

    p.add_argument("--ckpt_root", type=str, default="checkpoints",
                   help="root dir for checkpoints")
    return p.parse_args()

# =================================================
# Main
# =================================================


if __name__ == "__main__":
    info_env()

    args = parse_args()

    # Pick dtype and resolve method (full / lora / qlora with fallbacks)
    dtype = pick_dtype_for_this_node()
    method, use_4bit = check_train_method(args.method)

    # load model + tokenizer according to method
    model, tokenizer = load_model_and_tokenizer(
        repo_id=args.model,
        method=method,
        dtype=dtype,
        use_4bit=use_4bit,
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
    )
