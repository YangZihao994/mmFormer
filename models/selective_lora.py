import warnings
import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


def _effective_delta_scales(weight, lora_A, lora_B, delta_ratio):
    with torch.no_grad():
        base_weight = weight.detach().reshape(weight.size(0), -1).float()
        base_rms = torch.sqrt(torch.mean(base_weight ** 2)).clamp_min(1e-8)
        scales = []
        for idx in range(lora_A.size(0)):
            delta_w = torch.matmul(lora_B[idx].detach().float(), lora_A[idx].detach().float())
            delta_rms = torch.sqrt(torch.mean(delta_w ** 2)).clamp_min(1e-12)
            scales.append(float(delta_ratio) * base_rms / delta_rms)
        return torch.stack(scales).to(device=weight.device, dtype=weight.dtype)


class SelectiveLoRALinear(nn.Module):
    def __init__(
        self,
        base,
        rank=4,
        num_modalities=4,
        init_scale=1e-3,
        delta_ratio=0.5,
        init_mode="frozen_random",
        lora_alpha=None,
        beta_init=None,
    ):
        super(SelectiveLoRALinear, self).__init__()
        self.base = base
        self.rank = rank
        self.num_modalities = num_modalities

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(num_modalities, rank, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.empty(num_modalities, base.out_features, rank, device=device, dtype=dtype))
        if beta_init is None:
            beta_init = 1.0 if init_mode == "trainable_zero" else 0.0
        self.lora_beta = nn.Parameter(torch.full((num_modalities,), float(beta_init), device=device, dtype=dtype))
        self.register_buffer("sequence_weights", torch.ones(num_modalities, device=device, dtype=dtype) / num_modalities)
        self.adapters_enabled = True

        if init_mode == "trainable_zero":
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
            scale = float(lora_alpha if lora_alpha is not None else rank) / float(rank)
            delta_scales = torch.full((num_modalities,), scale, device=device, dtype=dtype)
        elif init_mode == "frozen_random":
            nn.init.normal_(self.lora_A, mean=0.0, std=init_scale)
            nn.init.normal_(self.lora_B, mean=0.0, std=init_scale)
            delta_scales = _effective_delta_scales(base.weight, self.lora_A, self.lora_B, delta_ratio)
        else:
            raise ValueError("Unsupported LoRA init_mode: {}".format(init_mode))
        self.register_buffer("lora_A_initial", self.lora_A.detach().clone())
        self.register_buffer("lora_B_initial", self.lora_B.detach().clone())
        self.register_buffer("lora_beta_initial", self.lora_beta.detach().clone())
        self.register_buffer("lora_delta_scale", delta_scales)
        self.lora_A.requires_grad_(False)
        self.lora_B.requires_grad_(False)
        for param in self.base.parameters():
            param.requires_grad_(False)

    def forward(self, x):
        out = self.base(x)
        if not self.adapters_enabled:
            return out
        weights = self.sequence_weights.to(dtype=x.dtype, device=x.device) * self.lora_beta.to(dtype=x.dtype, device=x.device)

        delta = 0.0
        for idx in range(self.num_modalities):
            delta_w = self.lora_delta_scale[idx] * torch.matmul(self.lora_B[idx], self.lora_A[idx])
            delta = delta + weights[idx] * F.linear(x, delta_w, bias=None)
        return out + delta


class SelectiveLoRAConv1x1(nn.Module):
    def __init__(
        self,
        base,
        rank=4,
        num_modalities=4,
        init_scale=1e-3,
        delta_ratio=0.5,
        init_mode="frozen_random",
        lora_alpha=None,
        beta_init=None,
    ):
        super(SelectiveLoRAConv1x1, self).__init__()
        if base.groups != 1:
            raise ValueError("SelectiveLoRAConv only supports groups=1")
        self.base = base
        self.rank = rank
        self.num_modalities = num_modalities
        self.dim = 3 if isinstance(base, nn.Conv3d) else 2
        self.kernel_size = base.kernel_size if isinstance(base.kernel_size, tuple) else (base.kernel_size,)
        kernel_elements = 1
        for value in self.kernel_size:
            kernel_elements *= int(value)

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty(num_modalities, rank, base.in_channels * kernel_elements, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(torch.empty(num_modalities, base.out_channels, rank, device=device, dtype=dtype))
        if beta_init is None:
            beta_init = 1.0 if init_mode == "trainable_zero" else 0.0
        self.lora_beta = nn.Parameter(torch.full((num_modalities,), float(beta_init), device=device, dtype=dtype))
        self.register_buffer("sequence_weights", torch.ones(num_modalities, device=device, dtype=dtype) / num_modalities)
        self.adapters_enabled = True

        if init_mode == "trainable_zero":
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
            scale = float(lora_alpha if lora_alpha is not None else rank) / float(rank)
            delta_scales = torch.full((num_modalities,), scale, device=device, dtype=dtype)
        elif init_mode == "frozen_random":
            nn.init.normal_(self.lora_A, mean=0.0, std=init_scale)
            nn.init.normal_(self.lora_B, mean=0.0, std=init_scale)
            delta_scales = _effective_delta_scales(base.weight, self.lora_A, self.lora_B, delta_ratio)
        else:
            raise ValueError("Unsupported LoRA init_mode: {}".format(init_mode))
        self.register_buffer("lora_A_initial", self.lora_A.detach().clone())
        self.register_buffer("lora_B_initial", self.lora_B.detach().clone())
        self.register_buffer("lora_beta_initial", self.lora_beta.detach().clone())
        self.register_buffer("lora_delta_scale", delta_scales)
        self.lora_A.requires_grad_(False)
        self.lora_B.requires_grad_(False)
        for param in self.base.parameters():
            param.requires_grad_(False)

    def forward(self, x):
        out = self.base(x)
        if not self.adapters_enabled:
            return out
        weights = self.sequence_weights.to(dtype=x.dtype, device=x.device) * self.lora_beta.to(dtype=x.dtype, device=x.device)

        delta = 0.0
        for idx in range(self.num_modalities):
            delta_w = self.lora_delta_scale[idx] * torch.matmul(self.lora_B[idx], self.lora_A[idx])
            if self.dim == 3:
                delta_w = delta_w.view(self.base.out_channels, self.base.in_channels, *self.kernel_size)
                delta = delta + weights[idx] * F.conv3d(
                    x,
                    delta_w,
                    bias=None,
                    stride=self.base.stride,
                    padding=self.base.padding,
                    dilation=self.base.dilation,
                    groups=1,
                )
            else:
                delta_w = delta_w.view(self.base.out_channels, self.base.in_channels, *self.kernel_size)
                delta = delta + weights[idx] * F.conv2d(
                    x,
                    delta_w,
                    bias=None,
                    stride=self.base.stride,
                    padding=self.base.padding,
                    dilation=self.base.dilation,
                    groups=1,
                )
        return out + delta


def _is_supported_conv(module):
    if not isinstance(module, (nn.Conv2d, nn.Conv3d)):
        return False
    return module.groups == 1


def _matches(full_name, target_keywords):
    full_name = full_name.lower()
    return any(keyword.lower() in full_name for keyword in target_keywords)


def _update_param_flags(update_params):
    mode = str(update_params).lower()
    aliases = {
        "in_affine": "norm_affine",
        "instance_norm": "norm_affine",
        "instance_norm_affine": "norm_affine",
        "in_affine_only": "norm_affine",
        "norm_affine_only": "norm_affine",
        "beta_in_affine": "beta_norm_affine",
        "ab_beta_in_affine": "ab_beta_norm_affine",
    }
    mode = aliases.get(mode, mode)
    if mode not in ["beta_only", "ab_beta", "norm_affine", "beta_norm_affine", "ab_beta_norm_affine"]:
        raise ValueError("Unsupported TTA update_params: {}".format(update_params))
    return {
        "mode": mode,
        "lora_beta": mode in ["beta_only", "ab_beta", "beta_norm_affine", "ab_beta_norm_affine"],
        "lora_ab": mode in ["ab_beta", "ab_beta_norm_affine"],
        "norm_affine": mode in ["norm_affine", "beta_norm_affine", "ab_beta_norm_affine"],
    }


def update_params_include_lora_ab(update_params):
    return _update_param_flags(update_params)["lora_ab"]


def update_params_include_norm_affine(update_params):
    return _update_param_flags(update_params)["norm_affine"]


def _candidate_module_names(model):
    names = []
    for name, module in model.named_modules():
        low = name.lower()
        if any(token in low for token in ["decoder", "fusion", "rfm", "seg", "bottleneck", "multi"]):
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv3d)):
                names.append(name)
    return names[:80]


def inject_selective_lora(
    model,
    target_keywords,
    rank,
    num_modalities=4,
    init_scale=1e-3,
    delta_ratio=0.5,
    init_mode="frozen_random",
    lora_alpha=None,
    beta_init=None,
):
    target_keywords = list(target_keywords or ["fusion", "bottleneck", "decoder", "seg_head"])
    injected = []

    def replace_children(module, prefix=""):
        for child_name, child in list(module.named_children()):
            full_name = "{}.{}".format(prefix, child_name) if prefix else child_name
            if isinstance(child, (SelectiveLoRALinear, SelectiveLoRAConv1x1)):
                continue

            if _matches(full_name, target_keywords) and isinstance(child, nn.Linear):
                setattr(
                    module,
                    child_name,
                    SelectiveLoRALinear(
                        child,
                        rank=rank,
                        num_modalities=num_modalities,
                        init_scale=init_scale,
                        delta_ratio=delta_ratio,
                        init_mode=init_mode,
                        lora_alpha=lora_alpha,
                        beta_init=beta_init,
                    ),
                )
                injected.append(full_name)
                continue

            if _matches(full_name, target_keywords) and _is_supported_conv(child):
                setattr(
                    module,
                    child_name,
                    SelectiveLoRAConv1x1(
                        child,
                        rank=rank,
                        num_modalities=num_modalities,
                        init_scale=init_scale,
                        delta_ratio=delta_ratio,
                        init_mode=init_mode,
                        lora_alpha=lora_alpha,
                        beta_init=beta_init,
                    ),
                )
                injected.append(full_name)
                continue

            replace_children(child, full_name)

    replace_children(model)

    if injected:
        print("Injected Selective LoRA modules:")
        for name in injected:
            print("  {}".format(name))
    else:
        candidates = _candidate_module_names(model)
        warnings.warn(
            "No Selective LoRA modules matched keywords {}. Candidate names: {}".format(
                target_keywords, candidates
            )
        )

    return injected


def _parent_module_name(name):
    return name.rsplit(".", 1)[0] if "." in name else ""


def _unwrap_base_conv(module):
    return module.base if hasattr(module, "base") else module


def _infer_instance_norm_num_features(name, module_map):
    parent = module_map.get(_parent_module_name(name))
    if parent is None or not hasattr(parent, "conv"):
        return None
    conv = _unwrap_base_conv(parent.conv)
    if not hasattr(conv, "in_channels") or not hasattr(conv, "out_channels"):
        return None
    if parent.__class__.__name__ == "general_conv3d_prenorm":
        return int(conv.in_channels)
    if parent.__class__.__name__ == "general_conv3d":
        return int(conv.out_channels)
    return None


def enable_instance_norm_affine(model, target_keywords=None):
    """Add trainable affine parameters to selected InstanceNorm3d layers after checkpoint loading."""
    target_keywords = list(target_keywords or [])
    module_map = dict(model.named_modules())
    try:
        reference_param = next(model.parameters())
        default_device = reference_param.device
        default_dtype = reference_param.dtype
    except StopIteration:
        default_device = torch.device("cpu")
        default_dtype = torch.float32
    enabled = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.InstanceNorm3d):
            continue
        if target_keywords and not _matches(name, target_keywords):
            continue

        expected_features = _infer_instance_norm_num_features(name, module_map) or int(module.num_features)
        module.num_features = expected_features
        reset_affine = (
            module.weight is None
            or module.bias is None
            or module.weight.numel() != expected_features
            or module.bias.numel() != expected_features
        )
        if reset_affine:
            module.affine = True
            module.weight = nn.Parameter(
                torch.ones(expected_features, device=default_device, dtype=default_dtype)
            )
            module.bias = nn.Parameter(torch.zeros(expected_features, device=default_device, dtype=default_dtype))
        else:
            module.affine = True
        if module.weight.device != module.bias.device:
            module.bias.data = module.bias.data.to(device=module.weight.device, dtype=module.weight.dtype)

        if not hasattr(module, "tta_norm_weight_initial"):
            module.register_buffer("tta_norm_weight_initial", module.weight.detach().clone())
        if not hasattr(module, "tta_norm_bias_initial"):
            module.register_buffer("tta_norm_bias_initial", module.bias.detach().clone())
        module.weight.requires_grad_(False)
        module.bias.requires_grad_(False)
        enabled.append(name)
    if enabled:
        print("Enabled InstanceNorm affine adapters:")
        for name in enabled:
            print("  {}".format(name))
    return enabled


def freeze_all_except_beta(model):
    for name, param in model.named_parameters():
        param.requires_grad = "lora_beta" in name
    return model


def configure_lora_for_tta(model, update_params="beta_only"):
    flags = _update_param_flags(update_params)

    for param in model.parameters():
        param.requires_grad_(False)
    for name, param in model.named_parameters():
        if flags["lora_beta"] and "lora_beta" in name:
            param.requires_grad_(True)
        elif flags["lora_ab"] and ("lora_A" in name or "lora_B" in name):
            param.requires_grad_(True)
    if flags["norm_affine"]:
        for module in model.modules():
            if isinstance(module, nn.InstanceNorm3d) and hasattr(module, "tta_norm_weight_initial"):
                module.weight.requires_grad_(True)
                module.bias.requires_grad_(True)
    return model


def get_beta_parameters(model):
    return [param for name, param in model.named_parameters() if "lora_beta" in name]


def get_adaptation_parameters(model, update_params="beta_only"):
    configure_lora_for_tta(model, update_params=update_params)
    return [param for param in model.parameters() if param.requires_grad]


def reset_lora_beta(model):
    for module in model.modules():
        if hasattr(module, "lora_beta"):
            module.lora_beta.data.zero_()


def reset_lora_adapters(model, reset_beta=True, reset_ab=False, reset_norm_affine=False):
    for module in model.modules():
        if reset_beta and hasattr(module, "lora_beta"):
            if hasattr(module, "lora_beta_initial"):
                module.lora_beta.data.copy_(module.lora_beta_initial)
            else:
                module.lora_beta.data.zero_()
        if reset_ab and hasattr(module, "lora_A_initial"):
            module.lora_A.data.copy_(module.lora_A_initial)
            module.lora_B.data.copy_(module.lora_B_initial)
        if reset_norm_affine and isinstance(module, nn.InstanceNorm3d) and hasattr(module, "tta_norm_weight_initial"):
            module.weight.data.copy_(module.tta_norm_weight_initial)
            module.bias.data.copy_(module.tta_norm_bias_initial)


def set_sequence_weights(model, a):
    if not torch.is_tensor(a):
        a = torch.as_tensor(a, dtype=torch.float32)
    a = a.detach().flatten()
    if a.numel() == 0:
        return
    for module in model.modules():
        if hasattr(module, "sequence_weights"):
            weights = a.to(device=module.sequence_weights.device, dtype=module.sequence_weights.dtype)
            if weights.numel() != module.sequence_weights.numel():
                raise ValueError("Sequence weights size {} does not match {}".format(weights.numel(), module.sequence_weights.numel()))
            module.sequence_weights.copy_(weights)


def tta_adapter_parameter_names(model):
    names = set()
    for name, param in model.named_parameters():
        if any(token in name for token in ["lora_A", "lora_B", "lora_beta"]):
            names.add(name)
    for module_name, module in model.named_modules():
        if isinstance(module, nn.InstanceNorm3d) and hasattr(module, "tta_norm_weight_initial"):
            prefix = "{}.".format(module_name) if module_name else ""
            names.add(prefix + "weight")
            names.add(prefix + "bias")
    return names


@contextmanager
def disable_tta_adapters(model):
    """Expose the frozen checkpoint path without keeping a third model copy."""
    previous = []
    previous_norm = []
    for module in model.modules():
        if hasattr(module, "adapters_enabled"):
            previous.append((module, module.adapters_enabled))
            module.adapters_enabled = False
        if isinstance(module, nn.InstanceNorm3d) and hasattr(module, "tta_norm_weight_initial"):
            previous_norm.append((module, module.weight.detach().clone(), module.bias.detach().clone()))
            module.weight.data.copy_(module.tta_norm_weight_initial)
            module.bias.data.copy_(module.tta_norm_bias_initial)
    try:
        yield model
    finally:
        for module, enabled in previous:
            module.adapters_enabled = enabled
        for module, weight, bias in previous_norm:
            module.weight.data.copy_(weight)
            module.bias.data.copy_(bias)


disable_lora_adapters = disable_tta_adapters


def beta_norm(model):
    total = 0.0
    for param in get_beta_parameters(model):
        total = total + float(torch.sum(param.detach() ** 2).sqrt().cpu())
    return total


def beta_abs_max(model):
    params = get_beta_parameters(model)
    if not params:
        return 0.0
    return max(float(param.detach().abs().max().cpu()) for param in params)


def beta_drift_norm(model):
    total = 0.0
    for module in model.modules():
        if hasattr(module, "lora_beta"):
            reference = getattr(module, "lora_beta_initial", torch.zeros_like(module.lora_beta))
            total += float(torch.sum((module.lora_beta.detach() - reference) ** 2).cpu())
    return total ** 0.5


def adapter_drift_norm(model):
    total = 0.0
    for module in model.modules():
        if hasattr(module, "lora_A_initial"):
            total += float(torch.mean((module.lora_A.detach() - module.lora_A_initial) ** 2).cpu())
            total += float(torch.mean((module.lora_B.detach() - module.lora_B_initial) ** 2).cpu())
    return total ** 0.5


def norm_affine_drift_norm(model):
    total = 0.0
    for module in model.modules():
        if isinstance(module, nn.InstanceNorm3d) and hasattr(module, "tta_norm_weight_initial"):
            total += float(torch.mean((module.weight.detach() - module.tta_norm_weight_initial) ** 2).cpu())
            total += float(torch.mean((module.bias.detach() - module.tta_norm_bias_initial) ** 2).cpu())
    return total ** 0.5
