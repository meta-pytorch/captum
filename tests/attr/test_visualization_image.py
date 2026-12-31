#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import numpy as np
import numpy.typing as npt
from captum.attr import visualization
from captum.testing.helpers import BaseTest
from matplotlib.axes import Axes
from matplotlib.figure import Figure


class Test(BaseTest):
    def _attr(self) -> npt.NDArray:
        return np.array([[0.2, 0.4, 0.6], [0.8, 1.0, 1.2]])

    def _image(self) -> npt.NDArray:
        return np.arange(18, dtype=np.uint8).reshape(2, 3, 3)

    def test_visualize_image_attr_default_return_value(self) -> None:
        fig, ax = visualization.visualize_image_attr(
            self._attr(), method="heat_map", use_pyplot=False
        )

        self.assertIsInstance(fig, Figure)
        self.assertIsInstance(ax, Axes)

    def test_visualize_image_attr_return_numpy_heatmap(self) -> None:
        image_array = visualization.visualize_image_attr(
            self._attr(),
            method="heat_map",
            sign="all",
            use_pyplot=False,
            return_numpy=True,
        )

        self.assertEqual(image_array.shape, (2, 3, 4))
        self.assertEqual(image_array.dtype, np.uint8)

    def test_visualize_image_attr_return_numpy_image_methods(self) -> None:
        masked_image = visualization.visualize_image_attr(
            self._attr(),
            self._image(),
            method="masked_image",
            sign="absolute_value",
            use_pyplot=False,
            return_numpy=True,
        )
        alpha_scaled_image = visualization.visualize_image_attr(
            self._attr(),
            self._image(),
            method="alpha_scaling",
            sign="absolute_value",
            use_pyplot=False,
            return_numpy=True,
        )

        self.assertEqual(masked_image.shape, (2, 3, 3))
        self.assertEqual(alpha_scaled_image.shape, (2, 3, 4))

    def test_visualize_image_attr_return_numpy_blended_heatmap(self) -> None:
        image_array = visualization.visualize_image_attr(
            self._attr(),
            self._image(),
            method="blended_heat_map",
            sign="absolute_value",
            alpha_overlay=0.25,
            use_pyplot=False,
            return_numpy=True,
        )

        self.assertEqual(image_array.shape, (2, 3, 4))
        self.assertEqual(image_array.dtype, np.uint8)
        self.assertAlmostEqual(image_array[0, 0, 3] / 255.0, 0.25, delta=1 / 255)

    def test_visualize_image_attr_normalize_default_unchanged(self) -> None:
        default_image = visualization.visualize_image_attr(
            self._attr(),
            method="heat_map",
            sign="all",
            use_pyplot=False,
            return_numpy=True,
        )
        explicit_image = visualization.visualize_image_attr(
            self._attr(),
            method="heat_map",
            sign="all",
            use_pyplot=False,
            return_numpy=True,
            normalize=True,
        )
        np.testing.assert_array_equal(default_image, explicit_image)

    def test_visualize_image_attr_unnormalized_keeps_magnitude(self) -> None:
        # Normalized, maps differing only in scale render identically.
        strong = self._attr() * 10.0
        weak = self._attr()
        self.assertTrue(
            np.array_equal(
                visualization.visualize_image_attr(
                    strong,
                    method="heat_map",
                    sign="all",
                    use_pyplot=False,
                    return_numpy=True,
                ),
                visualization.visualize_image_attr(
                    weak,
                    method="heat_map",
                    sign="all",
                    use_pyplot=False,
                    return_numpy=True,
                ),
            )
        )
        # Unnormalized on a shared scale, they differ.
        strong_image = visualization.visualize_image_attr(
            strong,
            method="heat_map",
            sign="all",
            use_pyplot=False,
            return_numpy=True,
            normalize=False,
            vmin=-12.0,
            vmax=12.0,
        )
        weak_image = visualization.visualize_image_attr(
            weak,
            method="heat_map",
            sign="all",
            use_pyplot=False,
            return_numpy=True,
            normalize=False,
            vmin=-12.0,
            vmax=12.0,
        )
        self.assertFalse(np.array_equal(strong_image, weak_image))

    def test_visualize_image_attr_unnormalized_values_and_default_range(
        self,
    ) -> None:
        attr = np.array([[-3.0, 1.0], [2.0, -0.5]])
        expected = {
            "all": (attr, (-3.0, 3.0)),
            "positive": (np.maximum(attr, 0), (0.0, 2.0)),
            "negative": (np.abs(np.minimum(attr, 0)), (0.0, 3.0)),
            "absolute_value": (np.abs(attr), (0.0, 3.0)),
        }
        for sign, (values, clim) in expected.items():
            with self.subTest(sign=sign):
                _, ax = visualization.visualize_image_attr(
                    attr,
                    method="heat_map",
                    sign=sign,
                    use_pyplot=False,
                    normalize=False,
                )
                image = ax.images[-1]
                np.testing.assert_allclose(np.asarray(image.get_array()), values)
                self.assertEqual(image.get_clim(), clim)

    def test_visualize_image_attr_custom_vmin_vmax(self) -> None:
        for normalize in (True, False):
            with self.subTest(normalize=normalize):
                _, ax = visualization.visualize_image_attr(
                    self._attr(),
                    method="heat_map",
                    sign="all",
                    use_pyplot=False,
                    normalize=normalize,
                    vmin=-5.0,
                    vmax=5.0,
                )
                self.assertEqual(ax.images[-1].get_clim(), (-5.0, 5.0))

    def test_visualize_image_attr_unnormalized_all_zero(self) -> None:
        _, ax = visualization.visualize_image_attr(
            np.zeros((2, 3)),
            method="heat_map",
            sign="all",
            use_pyplot=False,
            normalize=False,
        )
        self.assertEqual(ax.images[-1].get_clim(), (-1.0, 1.0))

    def test_visualize_image_attr_unnormalized_image_methods_raise(self) -> None:
        for method in ("masked_image", "alpha_scaling"):
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    visualization.visualize_image_attr(
                        self._attr(),
                        self._image(),
                        method=method,
                        sign="absolute_value",
                        use_pyplot=False,
                        normalize=False,
                    )

    def test_visualize_image_attr_multiple_unnormalized(self) -> None:
        attr = np.stack([self._attr() * 10.0] * 3, axis=2)
        _, axes = visualization.visualize_image_attr_multiple(
            attr,
            self._image(),
            ["heat_map", "blended_heat_map"],
            ["all", "positive"],
            use_pyplot=False,
            normalize=False,
        )
        self.assertEqual(axes[0].images[-1].get_clim(), (-36.0, 36.0))
