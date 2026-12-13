def load_quantized_model(model_config: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check the NVIDIA driver and CUDA PyTorch build."
        )
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This project requires a CUDA GPU with native BF16 support.")

    model_id = model_config["id"]
    revision = model_config["revision"]
    # Pin weights and tokenizer together so the vocabulary and chat template match.
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    # NF4 shrinks weight storage. Operations use BF16, and double quantization
    # compresses the scaling constants used to reconstruct the weights.
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",  # NF4 is the default quantization type for LLaMA and Qwen models.
        bnb_4bit_compute_dtype=torch.bfloat16,  # BF16 is the compute type used for operations in those quantized layers.
        bnb_4bit_use_double_quant=True,
    )
    torch.cuda.reset_peak_memory_stats(0)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        use_safetensors=True,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    return tokenizer, model, quantization
