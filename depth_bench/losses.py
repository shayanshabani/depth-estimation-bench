"""Depth, gradient, and structural similarity loss for DenseDepth."""

import torch
from torch.nn.functional import avg_pool2d

from .data import MAX_DEPTH_M


def masked_mean(values, valid):
    return (values * valid).sum() / valid.sum().clamp_min(1)


def ssim_loss(prediction, target, valid):
    # Use 11 x 11 windows and leave out windows that include missing depth.
    window = 11
    moments = torch.cat((prediction, target, prediction.square(), target.square(), prediction * target), dim=1)
    x, y, x2, y2, xy = avg_pool2d(moments, window, stride=1).split(1, dim=1)
    var_x = x2 - x.square()
    var_y = y2 - y.square()
    covariance = xy - x * y
    c1, c2 = 0.01**2, 0.03**2
    similarity = ((2 * x * y + c1) * (2 * covariance + c2)) / (
        (x.square() + y.square() + c1) * (var_x + var_y + c2)
    )
    valid_windows = avg_pool2d(valid.float(), window, stride=1) > 1 - 1e-4
    return masked_mean(((1 - similarity) / 2).clamp(0, 1), valid_windows)


def densedepth_loss(prediction, target, valid):
    # Keep the loss in float32 and use the same 0–1 scale for all three terms.
    prediction = prediction.float() / MAX_DEPTH_M
    target = target.float() / MAX_DEPTH_M
    residual = prediction - target
    point_loss = masked_mean(residual.abs(), valid)
    horizontal = masked_mean(residual.diff(dim=-1).abs(), valid[..., 1:] & valid[..., :-1])
    vertical = masked_mean(residual.diff(dim=-2).abs(), valid[..., 1:, :] & valid[..., :-1, :])
    return 0.1 * point_loss + horizontal + vertical + ssim_loss(prediction, target, valid)


def silog_loss(prediction, target, valid):
    # Use the variance form of SiLog with lambda = 0.5.
    log_error = prediction.float().log() - target.float().clamp_min(1e-6).log()
    mean = masked_mean(log_error, valid)
    variance = masked_mean((log_error - mean).square(), valid)
    # Keep the gradient finite when the prediction is already exact.
    return (variance + 0.5 * mean.square() + 1e-6).sqrt() - 1e-3
