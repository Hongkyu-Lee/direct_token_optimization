
def format_rwku_full(example, data_args, column_names):
    # Format rwku dataset for unlearning (DTO, GA, NPO, etc)
    try:
        if data_args.sub_task_type in ["DTO", "GA", "NPO"]:
            text = example[column_names["prompt"]]
            return {
                "text": f"{text}"
            }
        else:
            raise ValueError(f"Invalid sub-task type: {args.sub_task_type}")
    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"text": ""}
