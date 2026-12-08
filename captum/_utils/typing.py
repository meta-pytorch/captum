#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from collections import UserDict
from typing import (
    Any,
    Literal,
    Optional,
    overload,
    Protocol,
    TYPE_CHECKING,
    TypeVar,
    Union,
)

from torch import Tensor
from torch.nn import Module

TensorOrTupleOfTensorsGeneric = TypeVar(
    "TensorOrTupleOfTensorsGeneric", Tensor, tuple[Tensor, ...]
)
TupleOrTensorOrBoolGeneric = TypeVar(
    "TupleOrTensorOrBoolGeneric", tuple[Tensor, ...], Tensor, bool
)
PassThroughOutputType = TypeVar("PassThroughOutputType")
ModuleOrModuleList = TypeVar("ModuleOrModuleList", Module, list[Module])
# Layer argument of the layer attribution classes that accept one layer or a
# list of layers. `None` means the layer is set later, as `TCAV` does. Their
# constructors also accept `Tensor | Module`, the type `Module.__getattr__`
# gives submodules reached through containers.
LayerOrLayers = TypeVar("LayerOrLayers", Module, list[Module], None)
TargetType = Union[None, int, tuple[int, ...], Tensor, list[tuple[int, ...]], list[int]]
BaselineTupleType = Union[None, tuple[Union[Tensor, int, float], ...]]
BaselineType = Union[None, Tensor, int, float, BaselineTupleType]

# Output of a layer attribution: a tensor, a tuple of tensors, or a list of
# those for several layers, depending on what the layers return at runtime.
# Type checkers cannot know which, so callers get `Tensor` completion without
# having to narrow.
LayerAttributionOutput = Tensor | Any

TensorLikeList1D = list[float]
TensorLikeList2D = list[TensorLikeList1D]
TensorLikeList3D = list[TensorLikeList2D]
TensorLikeList4D = list[TensorLikeList3D]
TensorLikeList5D = list[TensorLikeList4D]
TensorLikeList = Union[
    TensorLikeList1D,
    TensorLikeList2D,
    TensorLikeList3D,
    TensorLikeList4D,
    TensorLikeList5D,
]

if TYPE_CHECKING:
    SliceIntType = slice[int, int, int]
else:
    try:
        # Subscripted slice syntax is not supported in previous Python versions,
        # falling back to slice type.
        SliceIntType = slice[int, int, int]
    except TypeError:
        SliceIntType = slice

BatchEncodingType = UserDict[Union[int, str], object]


class TokenizerLike(Protocol):
    """A protocol for tokenizer-like objects that can be used with Captum
    LLM attribution methods."""

    @overload
    def encode(
        self, text: str, add_special_tokens: bool = ..., return_tensors: None = ...
    ) -> list[int]: ...

    @overload
    def encode(
        self,
        text: str,
        add_special_tokens: bool = ...,
        return_tensors: Literal["pt"] = ...,
    ) -> Tensor: ...

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_tensors: Optional[str] = None,
    ) -> Union[list[int], Tensor]: ...

    def decode(self, token_ids: Tensor) -> str: ...

    @overload
    def convert_ids_to_tokens(self, token_ids: list[int]) -> list[str]: ...
    @overload
    def convert_ids_to_tokens(self, token_ids: int) -> str: ...

    def convert_ids_to_tokens(
        self, token_ids: Union[list[int], int]
    ) -> Union[list[str], str]: ...

    @overload
    def convert_tokens_to_ids(self, tokens: str) -> int: ...
    @overload
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]: ...

    def convert_tokens_to_ids(
        self, tokens: Union[list[str], str]
    ) -> Union[list[int], int]: ...

    def __call__(
        self,
        text: Optional[Union[str, list[str], list[list[str]]]] = None,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> BatchEncodingType: ...
