#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from typing import Dict, Tuple

import torch
import torch.nn as nn
from captum.attr import (
    Deconvolution,
    DeepLift,
    FeatureAblation,
    GuidedBackprop,
    IntegratedGradients,
    LayerDeepLift,
    LayerIntegratedGradients,
    LRP,
    ModelOutputWrapper,
    NeuronGradient,
)
from captum.testing.helpers.basic import assertTensorAlmostEqual, BaseTest
from captum.testing.helpers.basic_models import BasicModel_MultiLayer
from torch import Tensor


class DictOutputModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = BasicModel_MultiLayer()

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        out = self.model(x)
        return {"logits": out, "score": out.sum(dim=1)}


class TupleOutputModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = BasicModel_MultiLayer()

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        out = self.model(x)
        return out, out.sum(dim=1)


class Test(BaseTest):
    def test_attribution_methods(self) -> None:
        inputs = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
        for model, extract_func in (
            (DictOutputModel(), lambda out: out["logits"]),
            (TupleOutputModel(), lambda out: out[0]),
        ):
            wrapped = ModelOutputWrapper(model, extract_func)
            for method in (
                DeepLift,
                GuidedBackprop,
                Deconvolution,
                LRP,
                FeatureAblation,
            ):
                with self.subTest(model=type(model).__name__, method=method.__name__):
                    assertTensorAlmostEqual(
                        self,
                        method(wrapped).attribute(inputs, target=1),
                        method(model.model).attribute(inputs, target=1),
                    )

    def test_layer_and_neuron_methods(self) -> None:
        model = DictOutputModel()
        wrapped = ModelOutputWrapper(model, lambda out: out["logits"])
        inputs = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
        for method in (LayerIntegratedGradients, LayerDeepLift):
            with self.subTest(method=method.__name__):
                assertTensorAlmostEqual(
                    self,
                    method(wrapped, model.model.linear1).attribute(inputs, target=1),
                    method(model.model, model.model.linear1).attribute(
                        inputs, target=1
                    ),
                )
        assertTensorAlmostEqual(
            self,
            NeuronGradient(wrapped, model.model.linear1).attribute(
                inputs, neuron_selector=2
            ),
            NeuronGradient(model.model, model.model.linear1).attribute(
                inputs, neuron_selector=2
            ),
        )

    def test_scalar_output(self) -> None:
        model = DictOutputModel()
        wrapped = ModelOutputWrapper(model, lambda out: out["score"])
        inputs = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
        assertTensorAlmostEqual(
            self,
            IntegratedGradients(wrapped).attribute(inputs),
            IntegratedGradients(lambda x: model.model(x).sum(dim=1)).attribute(inputs),
        )
