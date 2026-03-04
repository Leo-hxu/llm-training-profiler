import os
import torch
import deepspeed
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    torch.cuda.set_device(local_rank)

    model_id = "deepseek-ai/deepseek-llm-7b-chat"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)

    engine = deepspeed.init_inference(
        model=model,
        dtype=torch.float16,
        tensor_parallel={"tp_size": world_size},
        replace_with_kernel_inject=False,
    )

    prompt = "TP smoke test"
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(local_rank) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = engine(**inputs)

    logits_shape = tuple(outputs.logits.shape)
    print(f"[TP_SMOKE_OK] rank={local_rank}/{world_size} logits_shape={logits_shape}")


if __name__ == "__main__":
    main()
