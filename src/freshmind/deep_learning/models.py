"""Optional CPU LSTM with a small known-calendar branch."""

import torch
from torch import nn


class DemandLSTM(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.recurrent = nn.LSTM(2, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 4, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, sequence, calendar):
        _, (state, _) = self.recurrent(sequence)
        return self.head(torch.cat([state[-1], calendar], dim=1)).squeeze(1)
