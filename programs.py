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


def normalize(values):
    return F.normalize(values, dim=-1, eps=1e-5)


def concatenate(*values):
    return normalize(torch.cat(values, dim=-1))


def weighted_add(left, left_weight, right, right_weight):
    return normalize(torch.add(left * left_weight, right * right_weight))


def weighted_subtract(left, left_weight, right, right_weight):
    return normalize(torch.subtract(left * left_weight, right * right_weight))


def multiply(left, right):
    return normalize(left * right)


def elementwise_max(left, right):
    return normalize(torch.max(left, right))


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
    pset.addPrimitive(weighted_add, [Feature, Weight, Feature, Weight], Feature, name="W_Add")
    pset.addPrimitive(weighted_subtract, [Feature, Weight, Feature, Weight], Feature, name="W_Sub")
    pset.addPrimitive(multiply, [Feature, Feature], Feature, name="Mul")
    pset.addPrimitive(elementwise_max, [Feature, Feature], Feature, name="GRT")
    pset.addPrimitive(gaussian_laplace, [Feature, FilterWidth], Feature, name="LoGF")
    return pset
