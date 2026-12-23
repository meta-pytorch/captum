#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from typing import Tuple

import matplotlib
import numpy as np
import numpy.typing as npt
from captum.attr import visualization
from captum.testing.helpers import BaseTest
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure


class Test(BaseTest):
    def _attr_and_data(self) -> Tuple[npt.NDArray, npt.NDArray]:
        # 6 time steps, 2 channels (channels last)
        attr = np.array(
            [[0.1, -0.2], [0.4, 0.3], [-0.5, 0.6], [0.2, -0.1], [0.9, 0.7], [0.3, 0.5]]
        )
        data = np.arange(12, dtype=float).reshape(6, 2)
        return attr, data

    def test_visualize_timeseries_attr_overlay_individual(self) -> None:
        attr, data = self._attr_and_data()
        fig, axes = visualization.visualize_timeseries_attr(
            attr, data, method="overlay_individual", use_pyplot=False
        )

        self.assertIsInstance(fig, Figure)
        # one panel per channel, one shaded span per time step
        self.assertEqual(len(axes), 2)
        for axis in axes:
            self.assertEqual(len(axis.patches), 6)

    def test_visualize_timeseries_attr_overlay_combined(self) -> None:
        attr, data = self._attr_and_data()
        fig, axis = visualization.visualize_timeseries_attr(
            attr,
            data,
            method="overlay_combined",
            channel_labels=["a", "b"],
            show_colorbar=True,
            use_pyplot=False,
        )

        self.assertIsInstance(fig, Figure)
        self.assertEqual(len(axis.lines), 2)
        self.assertEqual(len(axis.patches), 6)

    def test_visualize_timeseries_attr_colored_graph_default_cmap(self) -> None:
        attr, data = self._attr_and_data()
        for sign, cmap_name in [
            ("absolute_value", "Blues"),
            ("positive", "Greens"),
            ("negative", "Reds"),
            ("all", "RdWhGn"),
        ]:
            _, axes = visualization.visualize_timeseries_attr(
                attr, data, method="colored_graph", sign=sign, use_pyplot=False
            )
            for axis in axes:
                line_collection = axis.collections[0]
                self.assertIsInstance(line_collection, LineCollection)
                self.assertEqual(line_collection.get_cmap().name, cmap_name)

    def test_visualize_timeseries_attr_custom_cmap(self) -> None:
        attr, data = self._attr_and_data()
        for cmap in ["viridis", matplotlib.colormaps["viridis"]]:
            _, axes = visualization.visualize_timeseries_attr(
                attr, data, method="colored_graph", cmap=cmap, use_pyplot=False
            )
            self.assertEqual(axes[0].collections[0].get_cmap().name, "viridis")

            _, axes = visualization.visualize_timeseries_attr(
                attr,
                data,
                method="overlay_individual",
                cmap=cmap,
                alpha_overlay=1.0,
                use_pyplot=False,
            )
            # The largest absolute attribution maps to the top of the colormap.
            # Channel 0 peaks at time step 4.
            expected = matplotlib.colormaps["viridis"](1.0)
            actual = axes[0].patches[4].get_facecolor()
            np.testing.assert_allclose(actual, expected)
