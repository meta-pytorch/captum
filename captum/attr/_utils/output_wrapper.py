#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from typing import Any, Callable

import torch.nn as nn
from torch import Tensor


class ModelOutputWrapper(nn.Module):
    def __init__(
        self, module_to_wrap: nn.Module, extract_func: Callable[[Any], Tensor]
    ) -> None:
        r"""
        This is a convenience class for models whose forward does not return a
        single tensor, e.g. models returning a tuple, a dictionary or a Hugging
        Face `ModelOutput`. It feeds the model's output to `extract_func` and
        returns the result, which is the tensor that gets attributed. Inputs are
        passed to the wrapped model unmodified.

        Unlike wrapping the model in a function such as `lambda x: model(x)[0]`,
        the wrapped model is still an `nn.Module`, so it can be used with
        attribution methods that register hooks on the model, such as DeepLift,
        GuidedBackprop and LRP. Layers of the original model can be passed as
        they are to layer and neuron attribution methods, e.g.
        `LayerIntegratedGradients(ModelOutputWrapper(model, extract_func), model.fc)`.

        Note: The tensor returned by `extract_func` must keep the batch as its
        first dimension, with the same batch size as the inputs. `extract_func`
        should only select from the model's output, not compute on it.
        Non-linearities applied inside `extract_func` are not handled by the
        rules of DeepLift or LRP, the same as other functional non-linearities
        (see the FAQ).

        Args:
            module_to_wrap (nn.Module):
                The model/module you want to wrap
            extract_func (Callable):
                A function that takes the output of `module_to_wrap` and
                returns the tensor to attribute, e.g. `lambda out: out[0]` or
                `lambda out: out.logits`.
        """
        super().__init__()
        self.module = module_to_wrap
        self.extract_func = extract_func

    def forward(self, *args: object, **kwargs: object) -> Tensor:
        return self.extract_func(self.module(*args, **kwargs))
