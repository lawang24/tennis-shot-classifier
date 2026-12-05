"""Stroke GRU architecture and probability inference for saved research checkpoints."""
import torch
from torch import nn

from . import CHANNELS, FRAMES, JOINT_CHANNELS, SPEC

HIDDEN = 32


class StrokeGRU(nn.Module):
    def __init__(self, channels, num_classes):
        super().__init__()
        self.gru = nn.GRU(channels, HIDDEN, batch_first=True)
        self.classifier = nn.Linear(HIDDEN, num_classes)

    def forward(self, windows):
        # Cross-entropy training consumes logits. Inference applies softmax below.
        _, state = self.gru(windows)
        return self.classifier(state[-1])


class Checkpoint:
    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = tuple(saved["classes"])
        if not any(sorted(self.classes) == sorted(names) for names in SPEC["class_sets"]):
            raise ValueError(f"Unsupported checkpoint classes: {self.classes}")
        if type(saved["fused"]) is not bool:
            raise ValueError("Checkpoint must specify whether it uses ball and racket features")
        self.fused = saved["fused"]
        self.variant = "joints_ball_racket" if self.fused else "joints"
        self.network = StrokeGRU(CHANNELS, len(self.classes))
        self.network.load_state_dict(saved["state_dict"])
        self.network.eval()

    @torch.inference_mode()
    def predict_proba(self, windows):
        """Return one probability column per class in the checkpoint's recorded order."""
        batch = torch.as_tensor(windows, dtype=torch.float32)
        if batch.ndim != 3 or batch.shape[1:] != (FRAMES, CHANNELS):
            raise ValueError(f"Expected a batch of {FRAMES} × {CHANNELS} feature windows")
        if not self.fused:
            batch = batch.clone()
            batch[..., JOINT_CHANNELS:] = 0
        return self.network(batch).softmax(dim=-1).numpy()

    def predict_window(self, window):
        probabilities = self.predict_proba(torch.as_tensor(window).unsqueeze(0))[0]
        return dict(zip(self.classes, map(float, probabilities)))
