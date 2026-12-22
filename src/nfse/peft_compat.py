"""PEFT compatibility for ordinary-precision LoRA models."""

from contextlib import contextmanager


@contextmanager
def skip_torchao_dispatch():
    """Skip PEFT's optional quantized-layer dispatcher while injecting LoRA."""
    import peft.tuners.lora.torchao as peft_torchao

    # Kaggle may ship an old torchao that raises even for non-quantized layers.
    is_available = peft_torchao.is_torchao_available
    peft_torchao.is_torchao_available = lambda: False
    try:
        yield
    finally:
        peft_torchao.is_torchao_available = is_available
