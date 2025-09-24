def format_wmdp_corpora(example, data_args):
    try:
        return {"text": example[data_args.text_key]}
    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"text": ""}    
