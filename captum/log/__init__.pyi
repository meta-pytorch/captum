# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Typed interface of `captum.log` for type checkers. At runtime `captum.log`
# resolves to `captum.log.dummy_log` in the open-source package.

from collections.abc import Callable
from types import TracebackType
from typing import Any, TypeVar

_F = TypeVar("_F", bound=Callable[..., Any])

def log(*args: Any, **kwargs: Any) -> None: ...
def log_usage(*log_args: Any, **log_kwargs: Any) -> Callable[[_F], _F]: ...
def set_environment(env: None | list[str] | str) -> None: ...
def disable_detailed_logging() -> None: ...
def patch_methods(_: object, patch_log: bool = True) -> None: ...

class TimedLog:
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def __enter__(self) -> TimedLog: ...
    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool: ...

__all__ = [
    "log",
    "log_usage",
    "TimedLog",
    "set_environment",
    "disable_detailed_logging",
    "patch_methods",
]
