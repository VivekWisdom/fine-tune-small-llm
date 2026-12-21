"""Fine-tune the model with LoRA."""

import json
import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from config import ADAPTER_DIR, DATA_DIR, MODEL_NAME, RESULTS_DIR, SEED, build_messages


def to_chat(example):
    """The trainer learns to produce 'completion' when it sees 'prompt'."""
    return {
        "prompt": build_messages(example["schema"], example["question"]),
        "completion": [{"role": "assistant", "content": example["sql"]}],
    }


def main():
    on_gpu = torch.cuda.is_available()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data = load_dataset(
        "json",
        data_files={s: f"{DATA_DIR}/{s}.jsonl" for s in ("train", "val")},
    )
    data = data.map(to_chat, remove_columns=data["train"].column_names)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)

    lora = LoraConfig(
        r=16,               # size of the small matrices we train
        lora_alpha=32,      # how strongly they affect the output
        lora_dropout=0.05,
        target_modules=[    # which layers get an adapter
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    settings = SFTConfig(
        output_dir="checkpoints",
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        max_length=768,
        fp16=on_gpu,        # half precision: faster, and the free T4 GPU supports it
        bf16=False,         # newer GPUs can use this format instead, the T4 cannot
        use_cpu=not on_gpu,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=125,
        save_strategy="no",
        report_to="none",
        seed=SEED,
    )

    trainer = SFTTrainer(
        model=model,
        args=settings,
        train_dataset=data["train"],
        eval_dataset=data["val"],
        processing_class=tokenizer,
        peft_config=lora,
    )

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"training {trainable:,} of {total:,} weights ({100 * trainable / total:.2f}%)")

    result = trainer.train()
    trainer.save_model(ADAPTER_DIR)

    adapter_mb = os.path.getsize(f"{ADAPTER_DIR}/adapter_model.safetensors") / 1e6
    summary = {
        "trainable_weights": trainable,
        "total_weights": total,
        "minutes": round(result.metrics["train_runtime"] / 60, 1),
        "adapter_mb": round(adapter_mb, 1),
        "gpu": torch.cuda.get_device_name(0) if on_gpu else "cpu",
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if on_gpu else 0,
        "log": trainer.state.log_history,
    }
    with open(f"{RESULTS_DIR}/training.json", "w") as f:
        json.dump(summary, f, indent=2)
    print({k: v for k, v in summary.items() if k != "log"})


if __name__ == "__main__":
    main()
