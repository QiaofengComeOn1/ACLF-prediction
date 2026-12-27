"""Fusion of tissue components with optional clinical and quantitative CT inputs."""

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

METHODS = ("mean", "concatenation", "gated", "attention")


class TissueFusion(nn.Module):
    def __init__(self, method, tissues, components, variables):
        super().__init__()
        self.project = nn.Linear(components, 8)
        self.identity = nn.Parameter(torch.randn(1, tissues, 8) * 0.04)
        if method == "gated":
            self.gate = nn.Sequential(nn.Linear(8, 4), nn.Tanh(), nn.Linear(4, 1))
        else:
            self.attention = nn.MultiheadAttention(8, 2, dropout=0.1, batch_first=True)
        self.head = nn.Linear(8 + variables, 1)
        self.dropout = nn.Dropout(0.15)

    def forward(self, scores, present, variables):
        h = torch.tanh(self.project(scores) + self.identity)
        if hasattr(self, "gate"):
            logits = self.gate(h).squeeze(-1).masked_fill(~present, -torch.inf)
            weights = logits.softmax(dim=1)
        else:
            h = h + self.attention(h, h, h, key_padding_mask=~present, need_weights=False)[0]
            weights = present.float() / present.sum(dim=1, keepdim=True)
        pooled = (h * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(self.dropout(torch.cat((pooled, variables), dim=1))).flatten()


def preprocess():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


def neural_risk(method, scores, present, x, y, train, test):
    if x.shape[1]:
        x = preprocess().fit(x[train]).transform(x)
    inputs = (torch.as_tensor(scores), torch.as_tensor(present),
              torch.as_tensor(x, dtype=torch.float32))
    labels = torch.as_tensor(y[train], dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        net = TissueFusion(method, *scores.shape[1:], x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.018, weight_decay=0.045)
        loss = nn.BCEWithLogitsLoss()
        for _ in range(50):
            opt.zero_grad()
            pred = net(*(v[train] for v in inputs))
            loss(pred, labels).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            return net(*(v[test] for v in inputs)).sigmoid().numpy()


def risk(x, y, train, test, method, c, scores=None, present=None):
    if method == "mean":
        pooled = scores.sum(axis=1) / present.sum(axis=1, keepdims=True)
        x = np.column_stack((x, pooled))
    elif method == "concatenation":
        x = np.column_stack((x, scores.reshape(len(x), -1)))
    elif method in ("gated", "attention"):
        return neural_risk(method, scores, present, x, y, train, test)
    elif method != "clinical":
        raise ValueError("Unknown model.")
    model = make_pipeline(preprocess(), LogisticRegression(
        penalty="l2", C=c, solver="lbfgs", max_iter=500, random_state=42
    ))
    model.fit(x[train], y[train])
    return model.predict_proba(x[test])[:, 1]
