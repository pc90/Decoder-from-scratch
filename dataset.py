from typing import Any
import torch
import torch.nn as nn
from torch.utils.data import Dataset

class CausalDataset(Dataset):

    def __init__(self, ds, tokenizer, seq_len) -> None:
        super().__init__()

        self.ds = ds
        self.tokenizer = tokenizer
        self.seq_len = seq_len

        self.sos_token = torch.tensor([tokenizer.token_to_id('[SOS]')], dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer.token_to_id('[EOS]')], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer.token_to_id('[PAD]')], dtype=torch.int64)

    def __len__(self):
        return len(self.ds)
    
    def __getitem__(self, index: Any) -> Any:
        text = self.ds[index]
        text = text['text']

        decoder_input_tokens = self.tokenizer.encode(text).ids

        num_padding_tokens = self.seq_len - len(decoder_input_tokens) - 1

        if num_padding_tokens < 0:
            raise ValueError('Sentence is too long')
        
        # Add SOS to the decoder input
        decoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(decoder_input_tokens, dtype=torch.int64),
                torch.tensor([self.pad_token] * num_padding_tokens, dtype=torch.int64)
            ]
        )

        # Add EOS to the label (what we expect as output from the decoder)
        label = torch.cat(
            [
                torch.tensor(decoder_input_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * num_padding_tokens, dtype=torch.int64)
            ]
        )

        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        return {
            "decoder_input": decoder_input, # (seq_len)
            "decoder_mask": (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int() & causal_mask(decoder_input.size(0)), # (1, 1, seq_len) & (1, seq_len, seq_len)
            "label": label, # (seq_len)
            "text": text,
        }
    
def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int) 
    return mask == 0

