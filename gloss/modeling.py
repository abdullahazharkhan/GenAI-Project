"""Model loading and batched greedy generation."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def quantization_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def apply_chat_template(tokenizer, messages, **kwargs):
    """apply_chat_template, disabling thinking on models that support it (e.g. Qwen3.x)."""
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name, adapter=None, load_4bit=True):
    """Load the base model for inference, optionally with a LoRA adapter on top."""
    tokenizer = load_tokenizer(model_name)
    kwargs = {"device_map": "auto", "torch_dtype": torch.bfloat16}
    if load_4bit:
        kwargs["quantization_config"] = quantization_config()
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_chat(model, tokenizer, conversations, max_new_tokens, batch_size=4, progress=True,
                  on_batch=None):
    """Greedy-decode one answer per conversation.

    conversations: list of chat message lists.
    max_new_tokens: an int, or one int per conversation.
    on_batch: optional callback(completed_indices, outputs) after each batch,
        used by callers that want to checkpoint partial results.
    """
    from tqdm import tqdm

    if isinstance(max_new_tokens, int):
        max_new_tokens = [max_new_tokens] * len(conversations)
    tokenizer.padding_side = "left"
    prompts = [
        apply_chat_template(tokenizer, c, tokenize=False, add_generation_prompt=True)
        for c in conversations
    ]
    # Batch prompts of similar length together to waste less padding.
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [""] * len(prompts)
    batches = range(0, len(order), batch_size)
    for start in tqdm(batches, disable=not progress, desc="generate"):
        idx = order[start:start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=max(max_new_tokens[i] for i in idx),
            do_sample=False, temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, text in zip(idx, texts):
            outputs[i] = text.strip()
        if on_batch is not None:
            on_batch(idx, outputs)
    return outputs
