import os
import json
import torch

class DetectorData:
    """
    Dataset for storing detectors
    """
    def __init__(self, args, size=1):
        if args.load_detectordata:
            self.data = self.load(args.detectordata_path)
        else:
            self.data = list()
            for _ in range(size):
                self.data.append({
                    "target_tokens": None
                })
        # For saving
        self.detectordata_path = args.detectordata_path
        self.save_data = args.save_detectordata


    def __len__(self):
        return len(self.data)
    
    def insert(self, idx, data):
        for k, v in data.items():
            self.data[idx][k] = v
    
    # def save(self):
    #     """
    #     Save self.data to a file using torch.save
    #     """

    #     os.makedirs(self.detectordata_path, exist_ok=True)
    #     torch.save(self.data, os.path.join(self.detectordata_path, "detectordata.pt"))

    def save(self):
        """
        Save the self.data in a json format (Not a torch.tensors)
        """
        import json
        
        os.makedirs(self.detectordata_path, exist_ok=True)
        
        # Serialize all inputs
        serialized = list()
        for _data in self.data:
            _dict = dict()
            for key, value in _data.items():
                print(key, value)
                if key == "target_tokens":
                    _dict[key] = value.to(torch.int).tolist()
            serialized.append(_dict)

        # Save to JSON file
        json_path = os.path.join(self.detectordata_path, "detectordata.json")
        with open(json_path, 'w') as f:
            json.dump(serialized, f, indent=2)
        
        print(f"Saved quantized data to {json_path}")

    def load_serialized(self):
        """
        Load the serialized data from JSON and convert back to torch tensors
        """
        import json
        
        json_path = os.path.join(self.detectordata_path, "detectordata.json")
        
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Serialized data file not found: {json_path}")
        
        with open(json_path, 'r') as f:
            serialized_data = json.load(f)
        
        # Convert back to torch tensors
        self.data = []
        for _data in serialized_data:
            _dict = {}
            for key, value in _data.items():
                if "tokens" in key:
                    # Convert back to int tensor
                    _dict[key] = torch.tensor(value, dtype=torch.int)
                elif "weight" in key:
                    # Convert back to bfloat16 tensor
                    _dict[key] = torch.tensor(value, dtype=torch.bfloat16)
                else:
                    # Keep other data types as-is
                    _dict[key] = value
            self.data.append(_dict)
        
        print(f"Loaded serialized data from {json_path}")
        return self.data

    
    def load(self, filepath):
        """
        Load self.data from a file using torch.load
        """
        self.data = torch.load(filepath)

        
    def get_target_batch(self, idxs, attn_masks):
        """
        idxs : tensor of indices we need to get
        seq_len :  seq_len of the input_ids
        """
        seq_len = attn_masks.size(1)-1
        target_masks = list()
        for _idx, _attn_mask in zip(idxs, attn_masks):
            if self.data[_idx]["target_weights"] is not None:
                _mask = torch.zeros(seq_len)
                _mask[self.data[_idx]["target_tokens"]] = self.data[_idx]["target_weights"]
            else:
                _mask = torch.zeros(seq_len)
                _mask[self.data[_idx]["target_tokens"]] = 1
            target_masks.append(_mask)
            
        return torch.stack(target_masks, 0)

    def get_non_target_batch(self, idxs, attn_masks):
        """
        idxs : tensor of indices we need to get
        seq_len :  seq_len of the input_ids
        """
        seq_len = attn_masks.size(1)-1

        non_target_masks = list()
        for _idx, _attn_mask in zip(idxs, attn_masks):
            if self.data[_idx]["non_target_tokens"] is not None:
                print("non_target_tokens", self.data[_idx]["non_target_tokens"], self.data[_idx]["non_target_tokens"].dtype)
                _mask = torch.zeros(seq_len, dtype=attn_masks.dtype, device=attn_masks.device)
                _mask[self.data[_idx]["non_target_tokens"]] = 1
                _mask = _mask  * _attn_mask[:-1]
                non_target_masks.append(_mask)
            else:
                _mask = torch.ones(seq_len, dtype=attn_masks.dtype, device=attn_masks.device)
                _mask[self.data[_idx]["target_tokens"]] = 0
                _mask = _mask * _attn_mask[:-1]
                non_target_masks.append(_mask)
        
        if "retain_logit" in self.data[idxs[0]]:
            retain_labels = list()
            for _idx in idxs:
                retain_labels.append(self.data[_idx]["retain_logit"])
            retain_labels = torch.stack(retain_labels, dim=0)
        else:
            retain_labels = None    
                
        return torch.stack(non_target_masks, 0), retain_labels
    
        
        
