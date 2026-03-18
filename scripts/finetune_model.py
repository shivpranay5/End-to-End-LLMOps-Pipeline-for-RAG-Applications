import os
import json
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from datasets import load_dataset
import comet_ml
from app.core.config import settings

def finetune():
    # Initialize Comet ML experiment
    experiment = comet_ml.Experiment(
        api_key=settings.COMET_API_KEY,
        project_name=settings.COMET_PROJECT_NAME
    )
    experiment.set_name("model-fine-tuning")
    
    # Load model and tokenizer
    model_name = settings.MODEL_NAME
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Set pad_token if it doesn't exist
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
 #        device_map="auto",
 #       load_in_8bit=True
    )
    
    # Load dataset
    dataset = load_dataset("json", data_files="data/processed/training_data.json", split="train")

    
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]

    # Tokenize dataset
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True)
    
    train_tokenized = train_dataset.map(tokenize_function, batched=True)
    eval_tokenized = eval_dataset.map(tokenize_function, batched=True)
   
    # Set up training arguments
    training_args = TrainingArguments(
        output_dir="data/models",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        save_steps=500,
        save_total_limit=2,
        logging_dir="logs",
        gradient_accumulation_steps=4,
    )
    
    # Create data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=eval_tokenized,
        data_collator=data_collator,
    )
    
    # Train model
    trainer.train()
    
    # Save model
    trainer.save_model("data/models/finetuned")
    tokenizer.save_pretrained("data/models/finetuned")
    
    # Log metrics
    metrics = trainer.evaluate()
    experiment.log_metrics(metrics)
    
    # Save metrics to file
    with open("metrics.json", "w") as f:
        json.dump(metrics, f)
    
    experiment.end()

if __name__ == "__main__":
    finetune()
