"""Frozen sequence-only language-model inference for the web application."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from .model_io import Blocked


def prepare_transformers():
    app = Path(__file__).resolve().parent
    for directory in (app, app.parent.parent):
        package_dir = directory / ".plm_packages"
        if (package_dir / "transformers" / "__init__.py").is_file():
            if str(package_dir) not in sys.path:
                sys.path.insert(0, str(package_dir))
            return


class SaProt:
    def __init__(self, directory, device):
        prepare_transformers()
        from transformers import EsmForMaskedLM, EsmTokenizer

        self.tokenizer = EsmTokenizer.from_pretrained(str(directory), local_files_only=True)
        self.model = EsmForMaskedLM.from_pretrained(str(directory), local_files_only=True).esm.to(device).eval()
        self.device = device
        if self.model.config.hidden_size != 480:
            raise Blocked("SaProt checkpoint is incompatible with frozen 480-dimensional CRNN input")
        for amino_acid in "ACDEFGHIKLMNPQRSTVWY":
            token = f"{amino_acid}#"
            if self.tokenizer.tokenize(token) != [token] or self.tokenizer.convert_tokens_to_ids(token) == self.tokenizer.unk_token_id:
                raise Blocked(f"SaProt vocabulary does not contain {token}")

    def sequence_tokens(self, sequence, preserve_residues):
        pairs = [amino_acid + "#" for amino_acid in sequence]
        return pairs if preserve_residues else self.tokenizer.tokenize("".join(pairs))

    @torch.inference_mode()
    def __call__(self, sequences, preserve_residues=True):
        tokenizer = self.tokenizer
        tokens = [self.sequence_tokens(seq, preserve_residues) for seq in sequences]
        ids = [[tokenizer.cls_token_id, *tokenizer.convert_tokens_to_ids(row), tokenizer.eos_token_id]
               for row in tokens]
        batch = tokenizer.pad({"input_ids": ids}, return_tensors="pt", padding=True).to(self.device)
        hidden = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        return [hidden[index, 1:len(row) + 1].half() for index, row in enumerate(tokens)]


class ProtT5:
    def __init__(self, directory, device, dtype="float32"):
        prepare_transformers()
        from transformers import T5EncoderModel, T5Tokenizer

        self.tokenizer = T5Tokenizer.from_pretrained(str(directory), local_files_only=True)
        self.model = T5EncoderModel.from_pretrained(str(directory), local_files_only=True,
                                                     torch_dtype=getattr(torch, dtype)).to(device).eval()
        self.device = device
        if self.model.config.d_model != 1024:
            raise Blocked("ProtT5 checkpoint is incompatible with 1024-dimensional frozen CRNN input")

    @torch.inference_mode()
    def __call__(self, sequences):
        batch = self.tokenizer([" ".join(sequence) for sequence in sequences],
                               return_tensors="pt", padding=True).to(self.device)
        # Step0_DataGenerate.py contains the legacy alphabet-to-ID mapping.
        ids = dict(zip("ACDEFGHIKLMNPQRSTVWYX", [3, 22, 10, 9, 15, 5, 20, 12, 14, 4, 19, 17, 13, 16, 8, 7, 11, 6, 21, 18, 23]))
        for tensor, sequence in zip(batch["input_ids"], sequences):
            if tensor[:len(sequence) + 1].tolist() != [*(ids[aa] for aa in sequence), 1]:
                raise ValueError("ProtT5 vocabulary differs from the historical mapping")
        hidden = self.model(**batch).last_hidden_state
        return [hidden[index, :len(seq)].float() for index, seq in enumerate(sequences)]
