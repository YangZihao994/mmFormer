import math

import torch
import torch.nn.functional as F

from utils.brats_labels import logits_to_region_probs
from utils.full_modality_inference import cfg_get, forward_full_modality


def entropy_prob(P, dim=1, eps=1e-6, keepdim=False):
    P = torch.nan_to_num(P, nan=0.0, posinf=1.0, neginf=0.0).clamp(eps, 1.0 - eps)
    H = -(P * torch.log(P) + (1.0 - P) * torch.log(1.0 - P)).sum(dim=dim, keepdim=keepdim)
    return H


def compute_composition_proxy(region_probs):
    with torch.no_grad():
        P = region_probs.detach()
        H = entropy_prob(P, dim=1)
        P_wt = P[:, 0]
        P_tc = P[:, 1]
        P_et = P[:, 2]
        out = {
            "c_ET": float(P_et.mean().cpu()),
            "c_TC": float(P_tc.mean().cpu()),
            "c_nonET": float((P_tc * (1.0 - P_et)).mean().cpu()),
            "c_ED": float((P_wt * (1.0 - P_tc)).mean().cpu()),
            "c_uncore": float((H * P_tc).mean().cpu()),
            "c_amb": float((1.0 - torch.abs(P_tc - P_et)).mean().cpu()),
        }
    return out


def _drop_modality(x, modality_idx, mode):
    x_drop = x.clone()
    channel = x_drop[:, modality_idx:modality_idx + 1]
    if mode == "zero":
        channel.zero_()
    elif mode == "mean":
        nonzero = channel != 0
        if torch.any(nonzero):
            channel[:] = channel[nonzero].mean()
        else:
            channel.zero_()
    elif mode == "noise":
        nonzero = channel != 0
        if torch.any(nonzero):
            mean = channel[nonzero].mean()
            std = channel[nonzero].std().clamp_min(1e-6)
            channel[:] = torch.randn_like(channel) * std + mean
        else:
            channel[:] = torch.randn_like(channel) * 1e-3
    else:
        raise ValueError("Unsupported drop_mode: {}".format(mode))
    x_drop[:, modality_idx:modality_idx + 1] = channel
    return x_drop


def compute_sequence_contribution(model, x, region_probs_full, output_type, config):
    with torch.no_grad():
        tau_core = float(cfg_get(config, "tta.tau_core", 0.3))
        seq_eps = float(cfg_get(config, "tta.seq_eps", 0.05))
        seq_temperature = float(cfg_get(config, "tta.seq_temperature", 1.0))
        drop_mode = cfg_get(config, "tta.drop_mode", "zero")

        P_full = region_probs_full.detach()
        core_mask = P_full[:, 1:2] > tau_core
        if int(core_mask.sum().item()) == 0:
            a = torch.ones(x.size(1), device=x.device, dtype=x.dtype) / x.size(1)
            return a.detach(), []

        H_full = entropy_prob(P_full, dim=1, keepdim=True)
        scores = []
        P_drop_list = []

        for modality_idx in range(x.size(1)):
            x_drop = _drop_modality(x, modality_idx, drop_mode)
            logits_drop = forward_full_modality(model, x_drop, config=config)
            P_drop = logits_to_region_probs(logits_drop, output_type=output_type)
            P_drop_list.append(P_drop.detach())

            H_drop = entropy_prob(P_drop, dim=1, keepdim=True)
            delta = (H_drop - H_full)[core_mask].mean()
            delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
            scores.append(delta)

        s = torch.stack(scores)
        if not torch.isfinite(s).all():
            s = torch.zeros_like(s)

        a = seq_eps / x.size(1) + (1.0 - seq_eps) * F.softmax(s / max(seq_temperature, 1e-6), dim=0)
        return a.detach(), P_drop_list


def _kl_map(p, q, eps=1e-6):
    p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0).clamp(eps, 1.0 - eps)
    q = torch.nan_to_num(q, nan=0.0, posinf=1.0, neginf=0.0).clamp(eps, 1.0 - eps)
    foreground = p * (torch.log(p) - torch.log(q))
    background = (1.0 - p) * (torch.log(1.0 - p) - torch.log(1.0 - q))
    return (foreground + background).mean(dim=1, keepdim=True)


def _normalize_weight(w):
    w = torch.nan_to_num(w, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1e6)
    dims = tuple(range(2, w.dim()))
    denom = w.amax(dim=dims, keepdim=True).clamp_min(1e-6)
    return (w / denom).clamp(0.0, 1.0).detach()


def compute_region_weights(P0, P_aug, P_drop_list):
    with torch.no_grad():
        P0 = torch.nan_to_num(P0.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp(1e-6, 1.0)
        P_aug = torch.nan_to_num(P_aug.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp(1e-6, 1.0)
        C = P0.size(1)

        conf = P0.max(dim=1, keepdim=True)[0]
        H_norm = entropy_prob(P0, dim=1, keepdim=True) / (C * math.log(2.0))
        kl_aug = _kl_map(P0, P_aug)
        st_aug = torch.exp(-kl_aug)

        if P_drop_list:
            kl_seq_maps = torch.stack([_kl_map(P0, P_drop.detach()) for P_drop in P_drop_list], dim=0)
            kl_seq = kl_seq_maps.mean(dim=0)
        else:
            kl_seq = torch.zeros_like(kl_aug)
        st_seq = torch.exp(-kl_seq)

        w_R = conf * st_aug * st_seq * (1.0 - H_norm)

        core_prob = P0[:, 1:2]
        A_TCET = 1.0 - torch.abs(P0[:, 1:2] - P0[:, 2:3])
        w_S = core_prob * H_norm * A_TCET * (kl_seq + kl_aug)

        return _normalize_weight(w_R), _normalize_weight(w_S)
