"""Synthetic full-loss/repair probe using the actual DINOHead implementation."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from crish.lookahead import preserve_rng
from crish.rebuild import prototype_radii
from crish.state import SupervisionState
from gcd_runtime.config import ROOT, choose_device
from .config import CrishSettings
from .engine import CrishEngine
from .loss import default_loss
from gcd_runtime.worker import configure_environment


class FeatureFixture(Dataset):
    """Only synthetic features, legal labels and IDs. Never opens real data."""
    def __init__(self, features, labeled, targets):
        self.features = features.cpu()
        self.labeled = labeled.cpu()
        self.targets = torch.full((len(features),), -1, dtype=torch.long)
        self.targets[self.labeled] = targets.cpu()
        self.sample_ids = tuple(17+11*i for i in range(len(features)))

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        x = self.features[index]
        views = [x+torch.randn_like(x)*.005 for _ in range(2)]
        return views, self.targets[index], self.sample_ids[index], torch.tensor([self.labeled[index]])
