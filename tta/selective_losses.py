import torch

from models.selective_lora import (
    disable_tta_adapters,
    update_params_include_lora_ab,
    update_params_include_norm_affine,
)
from utils.brats_labels import logits_to_region_probs
from utils.full_modality_inference import cfg_get, forward_full_modality


def teacher_ensemble_region_probs(teacher_model, x, config):
    output_type = cfg_get(config, "model.output_type", "class")
    flips = cfg_get(config, "tta.teacher_ensemble_flips", [])
    flip_dims = {
        "h": (-3,),
        "w": (-2,),
        "d": (-1,),
        "hw": (-3, -2),
        "hd": (-3, -1),
        "wd": (-2, -1),
    }
    views = [()]
    for name in flips:
        key = str(name).lower()
        if key in flip_dims:
            views.append(flip_dims[key])

    probs = []
    teacher_model.eval()
    with torch.no_grad():
        for dims in views:
            x_view = torch.flip(x, dims=dims) if dims else x
            logits = forward_full_modality(teacher_model, x_view, config=config)
            p = logits_to_region_probs(logits, output_type=output_type)
            probs.append(torch.flip(p, dims=dims) if dims else p)
    return torch.stack(probs, dim=0).mean(dim=0).detach()


def reliability_mask_from_pseudo_target(pseudo_target, config, eps=1e-6):
    p = pseudo_target.clamp(eps, 1.0 - eps)
    entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
    entropy = entropy.mean(dim=1, keepdim=True) / torch.log(torch.tensor(2.0, device=p.device, dtype=p.dtype))
    max_entropy = float(cfg_get(config, "tta.max_reliable_entropy", 0.55))
    min_wt_prob = float(cfg_get(config, "tta.min_reliable_wt_prob", 0.10))
    reliable = (entropy <= max_entropy) & (pseudo_target[:, 0:1] >= min_wt_prob)
    return reliable.float().detach(), float(reliable.float().mean().cpu()), float(entropy.mean().cpu())


def _weighted_mean(value, weight, eps=1e-6):
    weight = torch.nan_to_num(weight.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp_min(0.0)
    return (value * weight).sum() / weight.sum().clamp_min(eps)


def prediction_quality_stats(model, x, x_aug, pseudo_target, reliable_weight, config, eps=1e-6):
    """Return unlabeled quality signals used to accept or reject an online update."""
    output_type = cfg_get(config, "model.output_type", "class")
    with torch.no_grad():
        p = logits_to_region_probs(forward_full_modality(model, x, config=config), output_type=output_type)
        p_aug = logits_to_region_probs(forward_full_modality(model, x_aug, config=config), output_type=output_type)
        p_safe = p.clamp(eps, 1.0 - eps)
        entropy_map = -(p_safe * torch.log(p_safe) + (1.0 - p_safe) * torch.log(1.0 - p_safe))
        entropy_map = entropy_map.mean(dim=1, keepdim=True) / torch.log(
            torch.tensor(2.0, device=p.device, dtype=p.dtype)
        )
        pseudo_mae_map = torch.abs(p - pseudo_target.detach()).mean(dim=1, keepdim=True)
        return {
            "entropy": float(_weighted_mean(entropy_map, reliable_weight).cpu()),
            "consistency": float(weighted_kl(p_aug, p, reliable_weight).cpu()),
            "pseudo_kl": float(weighted_kl(p, pseudo_target, reliable_weight).cpu()),
            "pseudo_mae": float(_weighted_mean(pseudo_mae_map, reliable_weight).cpu()),
        }


def weak_aug(x):
    noise = torch.randn_like(x) * 0.005
    return x + noise


def strong_aug(x):
    noise = torch.randn_like(x) * 0.03
    scale = 1.0 + torch.randn(x.size(0), x.size(1), 1, 1, 1, device=x.device, dtype=x.dtype) * 0.05
    shift = torch.randn(x.size(0), x.size(1), 1, 1, 1, device=x.device, dtype=x.dtype) * 0.02
    return x * scale + shift + noise


def weighted_kl(p, q, weight, eps=1e-6):
    """Weighted Bernoulli KL(q || p) over overlapping WT/TC/ET regions."""
    p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0).clamp(eps, 1.0 - eps)
    q = torch.nan_to_num(q.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp(eps, 1.0 - eps)
    foreground = q * (torch.log(q) - torch.log(p))
    background = (1.0 - q) * (torch.log(1.0 - q) - torch.log(1.0 - p))
    kl = (foreground + background).mean(dim=1, keepdim=True)
    weight = torch.nan_to_num(weight.detach(), nan=0.0, posinf=1.0, neginf=0.0).clamp_min(0.0)
    numerator = (kl * weight).sum()
    denominator = weight.sum().clamp_min(eps)
    return numerator / denominator


def _lora_beta_regularization(model, device):
    reg = torch.zeros((), device=device)
    for module in model.modules():
        if hasattr(module, "lora_beta"):
            reference = getattr(module, "lora_beta_initial", torch.zeros_like(module.lora_beta))
            reg = reg + torch.sum((module.lora_beta - reference) ** 2)
    return reg


def _lora_adapter_drift_regularization(model, device):
    reg = torch.zeros((), device=device)
    for module in model.modules():
        if hasattr(module, "lora_A_initial"):
            reg = reg + torch.mean((module.lora_A - module.lora_A_initial) ** 2)
            reg = reg + torch.mean((module.lora_B - module.lora_B_initial) ** 2)
    return reg


def _norm_affine_regularization(model, device):
    reg = torch.zeros((), device=device)
    for module in model.modules():
        if hasattr(module, "tta_norm_weight_initial"):
            reg = reg + torch.mean((module.weight - module.tta_norm_weight_initial) ** 2)
            reg = reg + torch.mean((module.bias - module.tta_norm_bias_initial) ** 2)
    return reg


def selective_consistency_loss(
    student_model,
    online_teacher,
    x,
    w_R,
    w_S,
    config,
    pseudo_target=None,
    reliable_mask=None,
    source_teacher=None,
):
    output_type = cfg_get(config, "model.output_type", "class")
    lambda_s = float(cfg_get(config, "tta.lambda_s", 1.0))
    lambda_reg = float(cfg_get(config, "tta.lambda_reg", 1e-4))
    lambda_ab_anchor = float(cfg_get(config, "tta.lambda_ab_anchor", 1.0))
    lambda_source_anchor = float(cfg_get(config, "tta.lambda_source_anchor", 0.0))
    update_params = cfg_get(config, "tta.update_params", "beta_only")
    num_views = int(cfg_get(config, "tta.num_views", 3))

    if pseudo_target is None:
        pseudo_target = teacher_ensemble_region_probs(online_teacher, x, config)
    if reliable_mask is None:
        reliable_mask, _, _ = reliability_mask_from_pseudo_target(pseudo_target, config)
    reliable_weight = w_R * reliable_mask

    x_s = strong_aug(x)
    logits_s = forward_full_modality(student_model, x_s, config=config)
    P_s = logits_to_region_probs(logits_s, output_type=output_type)
    L_reliable = weighted_kl(P_s, pseudo_target, reliable_weight)

    views = []
    for _ in range(max(num_views, 1)):
        logits_i = forward_full_modality(student_model, strong_aug(x), config=config)
        views.append(logits_to_region_probs(logits_i, output_type=output_type))
    P_bar = torch.stack([p.detach() for p in views], dim=0).mean(dim=0).detach()
    L_sensitive = torch.stack([weighted_kl(P_i, P_bar, w_S) for P_i in views]).mean()

    L_source = torch.zeros((), device=x.device)
    if lambda_source_anchor > 0:
        with torch.no_grad():
            if source_teacher is None:
                with disable_tta_adapters(student_model):
                    logits_source = forward_full_modality(student_model, x_s, config=config)
            else:
                logits_source = forward_full_modality(source_teacher, x_s, config=config)
            P_source = logits_to_region_probs(logits_source, output_type=output_type).detach()
        L_source = weighted_kl(P_s, P_source, w_R)

    L_reg = _lora_beta_regularization(student_model, device=x.device)
    if update_params_include_lora_ab(update_params):
        L_reg = L_reg + lambda_ab_anchor * _lora_adapter_drift_regularization(student_model, device=x.device)
    if update_params_include_norm_affine(update_params):
        L_reg = L_reg + float(cfg_get(config, "tta.lambda_norm_anchor", 1.0)) * _norm_affine_regularization(
            student_model,
            device=x.device,
        )
    total = L_reliable + lambda_s * L_sensitive + lambda_source_anchor * L_source + lambda_reg * L_reg

    return {
        "total": total,
        "reliable": L_reliable.detach(),
        "sensitive": L_sensitive.detach(),
        "source_anchor": L_source.detach(),
        "reg": L_reg.detach(),
    }
