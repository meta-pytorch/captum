# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe
import tempfile
from typing import Callable

import torch
import torch.nn as nn
from captum.influence._core.tracincp import TracInCP
from captum.influence._core.tracincp_fast_rand_proj import (
    TracInCPFast,
    TracInCPFastRandProj,
)
from captum.testing.helpers import BaseTest
from captum.testing.helpers.basic import assertTensorAlmostEqual
from captum.testing.helpers.influence.common import (
    build_test_name_func,
    DataInfluenceConstructor,
    get_random_model_and_data,
)
from parameterized import parameterized


# pyrefly: ignore [invalid-inheritance]
class TestTracinValidator(BaseTest):

    param_list = [
        (
            "none",
            DataInfluenceConstructor(TracInCP, name="TracInCP"),
        ),
        (
            "mean",
            DataInfluenceConstructor(
                TracInCPFast,
                name="TracInCpFast",
            ),
        ),
    ]

    @parameterized.expand(
        param_list,
        name_func=build_test_name_func(),
    )
    def test_tracin_require_inputs_dataset(
        self,
        reduction: str,
        tracin_constructor: Callable,
    ) -> None:
        """
        This test verifies that tracinCP and tracinCPFast
        influence methods required `inputs_dataset`.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # pyrefly: ignore [bad-unpacking]
            (
                net,
                train_dataset,
                test_samples,
                test_labels,
            ) = get_random_model_and_data(tmpdir, unpack_inputs=False)

            criterion = nn.MSELoss(reduction=reduction)

            tracin = tracin_constructor(
                net,
                train_dataset,
                tmpdir,
                loss_fn=criterion,
                batch_size=1,
            )
            with self.assertRaisesRegex(AssertionError, "required."):
                tracin.influence(None, k=None)

    def test_tracincp_fast_rand_proj_inputs(self) -> None:
        """
        This test verifies that TracInCPFast should be initialized
        with a valid `final_fc_layer`.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # pyrefly: ignore [bad-unpacking]
            (
                net,
                train_dataset,
                test_samples,
                test_labels,
            ) = get_random_model_and_data(tmpdir, unpack_inputs=False)

            with self.assertRaisesRegex(
                ValueError, 'Invalid final_fc_layer str: "invalid_layer" provided!'
            ):
                TracInCPFast(
                    net,
                    "invalid_layer",  # type: ignore
                    train_dataset,
                    tmpdir,
                    loss_fn=nn.MSELoss(),
                    batch_size=1,
                )

    @parameterized.expand(
        param_list,
        name_func=build_test_name_func(),
    )
    def test_tracincp_input_checkpoints(
        self, reduction: str, tracin_constructor: Callable
    ) -> None:
        """
        This test verifies that tracinCP and tracinCPFast
        class should be initialized with valid `checkpoints`.
        """
        with tempfile.TemporaryDirectory() as invalid_tmpdir:
            with tempfile.TemporaryDirectory() as tmpdir:
                # pyrefly: ignore [bad-unpacking]
                (
                    net,
                    train_dataset,
                    test_samples,
                    test_labels,
                ) = get_random_model_and_data(tmpdir, unpack_inputs=False)

            with self.assertRaisesRegex(
                ValueError, "Invalid checkpoints provided for TracIn class: "
            ):
                tracin_constructor(
                    net,
                    train_dataset,
                    invalid_tmpdir,
                    loss_fn=nn.MSELoss(),
                    batch_size=1,
                )

    @parameterized.expand(
        [
            ("none", DataInfluenceConstructor(TracInCP, name="TracInCP")),
            ("sum", DataInfluenceConstructor(TracInCPFast, name="TracInCPFast")),
            (
                "sum",
                DataInfluenceConstructor(
                    TracInCPFastRandProj, name="TracInCPFastRandProj"
                ),
            ),
        ],
        name_func=build_test_name_func(),
    )
    def test_tracin_influence_default_k_is_influence_score_mode(
        self,
        reduction: str,
        tracin_constructor: Callable,
    ) -> None:
        """
        This test verifies that calling `influence` without `k` runs the
        influence score mode, as documented, so it returns the same scores as
        `k=None`.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # pyrefly: ignore [bad-unpacking]
            (
                net,
                train_dataset,
                test_samples,
                test_labels,
            ) = get_random_model_and_data(tmpdir, unpack_inputs=False)

            tracin = tracin_constructor(
                net,
                train_dataset,
                tmpdir,
                loss_fn=nn.MSELoss(reduction=reduction),
                batch_size=5,
            )
            default_scores = tracin.influence((test_samples, test_labels))
            explicit_scores = tracin.influence((test_samples, test_labels), k=None)

            self.assertIsInstance(default_scores, torch.Tensor)
            self.assertEqual(
                default_scores.shape, (len(test_samples), len(train_dataset))
            )
            assertTensorAlmostEqual(
                self, default_scores, explicit_scores, delta=0.0, mode="max"
            )
