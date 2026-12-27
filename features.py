"""Tissue-specific CT embeddings and principal components."""

import numpy as np
import timm
import torch
from scipy.linalg import eigh
from torch.nn import functional as F

TISSUES = ("liver", "spleen", "skeletal_muscle", "subcutaneous_fat", "torso_fat")
BACKBONES = (
    "convnext_base", "densenet121", "efficientnet_b7", "inception_v3",
    "resnet101", "swin_base_patch4_window7_224", "vit_base_patch16_224",
)


def encoder(backbone, weights):
    net = timm.create_model(backbone, pretrained=False, in_chans=5, num_classes=2)
    net.load_state_dict(weights, strict=True)
    return net.requires_grad_(False).eval()


def standardise(image, mask):
    x = image.float() * (mask > 0)
    x = F.interpolate(x[None], size=(224, 224), mode="bilinear", align_corners=False)[0]
    sd = x.std()
    if not torch.isfinite(sd) or sd <= 0 or not torch.isfinite(mask).all():
        raise ValueError("Invalid CT input.")
    return (x - x.mean()) / sd.clamp_min(1e-6)


@torch.inference_mode()
def embed(net, images, masks):
    """Use CT windowed at 350/40 HU. Slice offsets are 0, +2, +4, -2, -4."""
    if images.ndim != 4 or images.shape[1] != 5 or images.shape != masks.shape:
        raise ValueError("Expected matching [batch, 5, height, width] tensors.")
    x = torch.stack([standardise(im, mask) for im, mask in zip(images.cpu(), masks.cpu())])
    x = x.to(next(net.parameters()).device)
    return net.forward_head(net.forward_features(x), pre_logits=True)


def tissue_pca(x, train, n=8):
    """Whiten scores using the training covariance in sample space."""
    observed = np.isfinite(x).all(axis=1)
    rows = train[observed[train]]
    if len(rows) <= n:
        raise ValueError("Insufficient tissue observations for PCA.")
    fit = x[rows].astype(float)
    mean, scale = fit.mean(axis=0), fit.std(axis=0)
    scale[scale < 1e-9] = 1
    z = np.zeros(x.shape, dtype=float)
    z[observed] = (x[observed] - mean) / scale
    gram = z[rows] @ z[rows].T
    values, vectors = eigh(gram, subset_by_index=(len(rows) - n, len(rows) - 1))
    values, vectors = values[::-1], vectors[:, ::-1]
    if values.min() <= 0:
        raise ValueError("Insufficient PCA rank.")
    loadings = z[rows].T @ vectors / np.sqrt(values)
    peaks = np.abs(loadings).argmax(axis=0)
    loadings *= np.sign(loadings[peaks, np.arange(n)])
    scores = z @ loadings / np.sqrt(values / (len(rows) - 1))
    return scores.astype(np.float32), observed


def components(embeddings, train):
    parts = [tissue_pca(embeddings[:, j], train) for j in range(len(TISSUES))]
    scores, present = zip(*parts)
    return np.stack(scores, axis=1), np.stack(present, axis=1)
