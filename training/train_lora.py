"""QLoRA Fine-Tuning Script for Qwen2.5-7B-Instruct (or 3B) on Fuerte Developers Data.

Run on a GPU machine (e.g., L4 24GB / A10G 24GB / RTX 3090/4090 / Google Colab T4 with 3B):
  pip install torch transformers peft trl datasets bitsandbytes accelerate
  python training/train_lora.py --model Qwen/Qwen2.5-3B-Instruct --epochs 3

Output:
  ./training/fuerte-lora-adapter/  (LoRA adapter weights)
  ./training/fuerte-merged/        (optional merged model for vLLM / llama.cpp GGUF -> Ollama)
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Fine-tune open-source Qwen2.5 on Fuerte data with QLoRA")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Base HuggingFace model ID")
    parser.add_argument("--dataset", default=str(Path(__file__).parent / "fuerte_training_data.jsonl"))
    parser.add_argument("--output", default=str(Path(__file__).parent / "fuerte-lora-adapter"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
        from trl import SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            f"Missing GPU training dependency: {exc}\n"
            "Install on a GPU server or Colab: pip install torch transformers peft trl datasets bitsandbytes accelerate"
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
    )

    dataset = load_dataset("json", data_files=args.dataset, split="train")

    def format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

    dataset = dataset.map(format_chat)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=5,
        save_strategy="epoch",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=1024,
    )

    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"LoRA adapter saved to: {args.output}")
    print("Next: merge adapter -> convert to GGUF (llama.cpp) -> `ollama create fuerte-riya -f training/Modelfile`")


if __name__ == "__main__":
    main()
