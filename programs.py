"""Typed operators used by the bundled GP programs."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from deap import gp

from .model_io import SOURCES


class Feature:
    pass


class FusedFeature:
    pass


class FilterWidth:
    pass


class Weight:
    pass


class WindowSize:
    pass


def normalize(values):
    return F.normalize(values, dim=-1, eps=1e-5)


def concatenate(*values):
    return normalize(torch.cat(values, dim=-1))


def concatenate3(first, second, third):
    return concatenate(first, second, third)


def weighted_add(left, left_weight, right, right_weight):
    return normalize(torch.add(left * left_weight, right * right_weight))


def weighted_subtract(left, left_weight, right, right_weight):
    return normalize(torch.subtract(left * left_weight, right * right_weight))


def multiply(left, right):
    return normalize(left * right)


def elementwise_max(left, right):
    return normalize(torch.max(left, right))


def elementwise_min(left, right):
    return normalize(torch.min(left, right))


def max_pool3(first, second, third):
    values = torch.cat((first, second, third), dim=-1)
    return normalize(F.max_pool1d(values.unsqueeze(1), kernel_size=3, stride=3).squeeze(1))


def max_pool2(first, second):
    values = torch.cat((first, second), dim=-1)
    return normalize(F.max_pool1d(values.unsqueeze(1), kernel_size=2, stride=2).squeeze(1))


def mean_filter(values, width):
    width = int(width)
    padding = width // 2
    padded = F.pad(values[None, None], (padding, padding, padding, padding))
    return normalize(F.avg_pool2d(padded, kernel_size=width, stride=1).squeeze(0).squeeze(0))


def cosine(values):
    return normalize(torch.cos(values))


def relu(values):
    return normalize(torch.relu(values))


def signed_log(values):
    # The archived GP primitive uses log(x + epsilon) on nonnegative inputs.
    magnitude = torch.log(torch.abs(values) + values.new_tensor(1e-4))
    return normalize(torch.where(values >= 0, magnitude, -magnitude))


def fft1(values, mode):
    transformed = torch.fft.fft(values, dim=0)
    return normalize(torch.abs(transformed) if int(mode) == 1 else torch.angle(transformed))


def gaussian_laplace(values, sigma):
    radius = math.ceil(3 * sigma)
    positions = torch.arange(2 * radius + 1) - radius
    gaussian = torch.exp(-0.5 * (positions / sigma) ** 2)
    gaussian = gaussian / gaussian.sum()
    gaussian_2d = (gaussian[:, None] @ gaussian[None, :]).to(values.device)
    laplace = values.new_tensor([[1, 1, 1], [1, -8, 1], [1, 1, 1]])
    padded = F.pad(values[None, None], (radius,) * 4)
    smoothed = F.conv2d(padded, gaussian_2d[None, None])
    filtered = F.conv2d(F.pad(smoothed, (1, 1, 1, 1)), laplace[None, None])
    return normalize(filtered).squeeze()


def primitive_set():
    names = [source + extractor for source in SOURCES
             for extractor in ("CNN1", "CNN2", "RNN1", "RNN2")]
    pset = gp.PrimitiveSetTyped("MAIN", [Feature] * len(names), FusedFeature)
    pset.renameArguments(**dict(zip(pset.arguments, names)))
    pset.addPrimitive(concatenate, [Feature], FusedFeature, name="Root1")
    pset.addPrimitive(concatenate, [Feature, Feature], FusedFeature, name="Root2")
    pset.addPrimitive(concatenate3, [Feature, Feature, Feature], FusedFeature, name="Root3")
    pset.addPrimitive(weighted_add, [Feature, Weight, Feature, Weight], Feature, name="W_Add")
    pset.addPrimitive(weighted_subtract, [Feature, Weight, Feature, Weight], Feature, name="W_Sub")
    pset.addPrimitive(multiply, [Feature, Feature], Feature, name="Mul")
    pset.addPrimitive(elementwise_max, [Feature, Feature], Feature, name="GRT")
    pset.addPrimitive(elementwise_min, [Feature, Feature], Feature, name="LET")
    pset.addPrimitive(max_pool2, [Feature, Feature], Feature, name="MaxPF2")
    pset.addPrimitive(max_pool3, [Feature, Feature, Feature], Feature, name="MaxPF3")
    pset.addPrimitive(mean_filter, [Feature, WindowSize], Feature, name="Mean")
    pset.addPrimitive(cosine, [Feature], Feature, name="Cos")
    pset.addPrimitive(relu, [Feature], Feature, name="ReLU")
    pset.addPrimitive(signed_log, [Feature], Feature, name="Log")
    pset.addPrimitive(fft1, [Feature, WindowSize], Feature, name="FFT")
    pset.addPrimitive(gaussian_laplace, [Feature, FilterWidth], Feature, name="LoGF")
    return pset
