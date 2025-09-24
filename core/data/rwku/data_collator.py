from transformers import DataCollatorForLanguageModeling

def get_data_collator(data_args, model_args, tokenizer):
    return DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )