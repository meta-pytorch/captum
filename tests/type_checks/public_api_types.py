#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Type-checker input, not a unit test: the "Typing" job in
# `.github/workflows/type-checks.yml` runs mypy, pyright and pyrefly on this
# file against the installed wheel and fails on any error. It covers the
# documented call patterns users write against Captum's public API.

import torch
from captum.attr import (
    ClassSummarizer,
    CommonStats,
    IntegratedGradients,
    LayerActivation,
    LayerConductance,
    LayerGradCam,
    LayerGradientXActivation,
    LayerIntegratedGradients,
    LayerLRP,
    ModelOutputWrapper,
    NeuronConductance,
    NeuronGradient,
    NoiseTunnel,
    Saliency,
    Summarizer,
    visualization as viz,
)
from captum.attr._models.base import InterpretableEmbeddingBase
from captum.metrics import infidelity, sensitivity_max
from torch import nn, Tensor
from typing_extensions import assert_type

model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
x = torch.randn(2, 3)


def takes_tensor(t: Tensor) -> Tensor:
    return t


# Results that follow from the arguments (FR2).
ig = IntegratedGradients(model)
assert_type(ig.attribute(x, target=0), Tensor)
assert_type(ig.attribute((x, x), target=0), tuple[Tensor, ...])
assert_type(
    ig.attribute(x, target=0, return_convergence_delta=True), tuple[Tensor, Tensor]
)

nt = NoiseTunnel(ig)
assert_type(nt.attribute(x, nt_type="smoothgrad", target=0), Tensor)
assert_type(nt.attribute((x, x), nt_type="smoothgrad", target=0), tuple[Tensor, ...])
assert_type(
    nt.attribute(x, nt_type="smoothgrad", target=0, return_convergence_delta=True),
    tuple[Tensor, Tensor],
)
assert_type(
    nt.attribute((x, x), target=0, return_convergence_delta=True),
    tuple[tuple[Tensor, ...], Tensor],
)
assert_type(NoiseTunnel(Saliency(model)).attribute(x, target=0), Tensor)
assert_type(
    IntegratedGradients(ModelOutputWrapper(model, lambda out: out)).attribute(
        x, target=0
    ),
    Tensor,
)
nt_layer = NoiseTunnel(LayerIntegratedGradients(model, model[0]))
takes_tensor(nt_layer.attribute(x, target=0))
nt_layer_attr, nt_layer_delta = nt_layer.attribute(
    x, target=0, return_convergence_delta=True
)
takes_tensor(nt_layer_attr)
assert_type(nt_layer_delta, Tensor)

# Layer outputs need no narrowing (FR4).
lig = LayerIntegratedGradients(model, model[0])
attr = lig.attribute(x, target=0)
takes_tensor(attr)
print(attr.shape, attr[:, 0].sum())
attr_d, delta = lig.attribute(x, target=0, return_convergence_delta=True)
assert_type(delta, Tensor)
takes_tensor(attr_d)

lig_multi = LayerIntegratedGradients(model, [model[0], model[2]])
attrs = lig_multi.attribute(x, target=0)
torch.stack([a.sum(dim=1) for a in attrs])
attrs_d, delta_m = lig_multi.attribute(x, target=0, return_convergence_delta=True)
assert_type(delta_m, Tensor)
print(len(attrs_d))

takes_tensor(LayerConductance(model, model[0]).attribute(x, target=0).sum(dim=1))
gc = LayerGradCam(model, model[0]).attribute(x, target=0)
takes_tensor(gc)
print(LayerGradCam.interpolate(gc, (4,)).shape)
act = LayerActivation(model, model[0]).attribute(x)
print(act.shape, act[:, 0])
acts = LayerActivation(model, [model[0], model[2]]).attribute(x)
print([a.shape for a in acts])
takes_tensor(LayerGradientXActivation(model, model[0]).attribute(x, target=0))
lrp_attr = LayerLRP(model, model[0]).attribute(x, target=0)
print(lrp_attr.shape)

# Neuron selectors written as lambdas (FR6).
nc = NeuronConductance(model, model[0])
assert_type(nc.attribute(x, neuron_selector=1, target=0), Tensor)
assert_type(nc.attribute(x, neuron_selector=lambda out: out[:, 0], target=0), Tensor)
assert_type(
    NeuronGradient(model, model[0]).attribute(x, lambda out: out.sum(1)), Tensor
)

# Layer set later, as TCAV does (FR6).
lig_later = LayerIntegratedGradients(model, None, multiply_by_inputs=False)

# Metrics accept attribution methods (FR3).
assert_type(sensitivity_max(ig.attribute, x, target=0), Tensor)
assert_type(sensitivity_max(nt.attribute, x, target=0), Tensor)


def perturb(inp: Tensor) -> tuple[Tensor, Tensor]:
    noise = torch.randn_like(inp)
    return noise, inp - noise


assert_type(infidelity(model, perturb, x, ig.attribute(x, target=0), target=0), Tensor)

# Summaries are usable without narrowing (FR5).
summ = Summarizer(CommonStats())
summ.update(x)
print(summ.summary["mean"].shape, summ.summary["count"])
class_summ = ClassSummarizer(CommonStats())
class_summ.update(x, torch.tensor([0, 1]))
print(class_summ.class_summaries[0]["mean"].shape)

# Visualization records accept tensors and strings (FR6).
rec = viz.VisualizationDataRecord(
    x[0], torch.tensor(0.9), torch.tensor(1), "label", "pos", x[0].sum(), ["a"], delta
)
fig, ax = viz.visualize_image_attr(x.numpy(), method="heat_map")

# Public callables are typed (FR7).
emb = InterpretableEmbeddingBase(nn.Embedding(5, 3), "embedding")
takes_tensor(emb.indices_to_embeddings(torch.tensor([[1, 2]])))
