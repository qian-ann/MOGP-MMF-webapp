"""Inference architecture for the bundled CRNN checkpoints."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils

from .model_io import AA, SOURCES

LABELS_NUM = 8
OUT_CHANNELS = 256
LRI_SIZE = 512
LRI_SIZE1 = 256
HIDDEN_SIZE = 256
KERNEL_SIZE = 9
BIDIRECTIONAL = True


class CNNLayer(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        pad_len = (KERNEL_SIZE - 1) // 2
        self.conv = nn.Sequential(
            nn.Conv1d(
                OUT_CHANNELS,
                OUT_CHANNELS,
                kernel_size=KERNEL_SIZE,
                stride=1,
                padding=pad_len,
            ),
            nn.ReLU(),
        )
        self.layernorm = nn.LayerNorm(OUT_CHANNELS)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.conv(values.permute(0, 2, 1)).permute(0, 2, 1)
        values = self.relu(self.layernorm(values + residual))
        return self.dropout(values)


class RNNLayer(nn.Module):
    def __init__(self, layer_count: int, dropout: float):
        super().__init__()
        self.layer_count = layer_count
        self.directions = 2 if BIDIRECTIONAL else 1
        self.rnn = nn.LSTM(
            OUT_CHANNELS,
            HIDDEN_SIZE,
            layer_count,
            batch_first=True,
            bidirectional=BIDIRECTIONAL,
            dropout=dropout,
        )

    def forward(
        self, values: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        batch_size, sequence_length = values.shape[:2]
        hidden = torch.zeros(
            self.layer_count * self.directions,
            batch_size,
            HIDDEN_SIZE,
            device=values.device,
        )
        packed = rnn_utils.pack_padded_sequence(
            values, lengths.cpu(), batch_first=True, enforce_sorted=True
        )
        packed, _ = self.rnn(packed, (hidden, hidden.clone()))
        output, _ = rnn_utils.pad_packed_sequence(packed, batch_first=True)
        if output.shape[1] < sequence_length:
            padding = output.new_zeros(
                batch_size, sequence_length - output.shape[1], output.shape[2]
            )
            output = torch.cat([output, padding], dim=1)
        return output


class CRNNModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        input_size: int,
        dropout_lri: float,
        dropout_conv: float,
    ):
        super().__init__()
        self.model_name = model_name
        self.layer_count = int(model_name[-1])
        self.fc0 = nn.Sequential(nn.Linear(input_size, OUT_CHANNELS), nn.ReLU())
        if "CNN" in model_name:
            self.cnn_layers = nn.ModuleList(
                CNNLayer(dropout_conv) for _ in range(self.layer_count)
            )
            middle_size = OUT_CHANNELS
        else:
            # The original code sets recurrent dropout to zero for bidirectional
            # models, including the two-layer model.
            self.rnn_layer = RNNLayer(self.layer_count, dropout=0.0)
            middle_size = HIDDEN_SIZE * 2
        self.fc1 = nn.Sequential(
            nn.Linear(middle_size, LRI_SIZE),
            nn.ReLU(),
            nn.Linear(LRI_SIZE, LRI_SIZE1),
            nn.ReLU(),
        )
        self.dropout_lri = nn.Dropout(p=dropout_lri)
        self.fc2 = nn.Linear(LRI_SIZE1, LABELS_NUM)

    def forward(
        self, values: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        values = self.fc0(values)
        if "CNN" in self.model_name:
            for layer in self.cnn_layers:
                values = layer(values)
        else:
            values = self.rnn_layer(values, lengths)
        hidden = self.dropout_lri(self.fc1(values))
        logits = self.fc2(hidden)
        return logits, hidden


SOURCE_WIDTHS = {"HMM": 20, "PSSM": 21, "T5": 1024, "Sa": 480}


class FeatureAnnotator:
    @torch.inference_mode()
    def features(self, sequences, source_features):
        feature_blocks = []
        for index, sequence in enumerate(sequences):
            length = len(sequence)
            lengths = torch.tensor([length], dtype=torch.int64)
            # Keep the original 22-channel one-hot and 700-residue padding layout.
            one_hot = torch.zeros((1, 700, 22), device=self.device)
            aa_ids = torch.tensor([AA.index(aa) for aa in sequence], device=self.device)
            one_hot[0, :length] = torch.nn.functional.one_hot(aa_ids, 22)
            one_hot[0, length:, 21] = 1
            packed = {}
            for source, matrices in source_features.items():
                matrix = matrices[index]
                width = SOURCE_WIDTHS[source]
                if matrix.shape != (length, width):
                    raise ValueError(f"{source} features did not align with the sequence.")
                padded = torch.zeros((1, 700, width), device=self.device)
                padded[0, :length] = matrix
                blocks = (padded, one_hot) if source == "HMM" else (one_hot, padded)
                packed[source] = torch.cat(blocks, dim=-1)
            features = {}
            for name, extractor in self.extractors.items():
                source = next(source for source in SOURCES if name.startswith(source))
                logits, hidden = extractor(packed[source], lengths)
                table = torch.cat((hidden[0, :length], logits[0, :length]), dim=-1)
                features[name] = torch.nn.functional.normalize(table, dim=-1, eps=1e-5).contiguous()
            feature_blocks.append(features)
        return feature_blocks
