# Copyright (c) 2010-2026 The Regents of the University of Michigan
# This file is from the freud project, released under the BSD 3-Clause License.

import matplotlib
import numpy as np
import numpy.testing as npt
import pytest
import rowan

import freud

matplotlib.use("agg")


class TestDiffractionPattern:
    def test_compute(self):
        dp = freud.diffraction.DiffractionPattern()
        box, positions = freud.data.UnitCell.fcc().generate_system(4)
        dp.compute((box, positions))

    @pytest.mark.parametrize("reset", [True, False])
    def test_reset(self, reset):
        dp_check = freud.diffraction.DiffractionPattern()
        dp_reference = freud.diffraction.DiffractionPattern()
        fcc = freud.data.UnitCell.fcc()
        box, positions = fcc.generate_system(4)

        for seed in range(2):
            # The check instance computes twice without resetting
            box, positions = fcc.generate_system(sigma_noise=1e-3, seed=seed)
            dp_check.compute((box, positions), reset=reset)

        # The reference instance computes once on the last system
        dp_reference.compute((box, positions))

        # If reset, then the data should be close. If not reset, the data
        # should be different.
        assert reset == np.allclose(dp_check.diffraction, dp_reference.diffraction)

    def test_attribute_access(self):
        grid_size = 234
        output_size = 123
        dp = freud.diffraction.DiffractionPattern(grid_size=grid_size)
        assert dp.grid_size == grid_size
        assert dp.output_size == grid_size
        dp = freud.diffraction.DiffractionPattern(
            grid_size=grid_size, output_size=output_size
        )
        assert dp.grid_size == grid_size
        assert dp.output_size == output_size

        box, positions = freud.data.UnitCell.fcc().generate_system(4)

        with pytest.raises(AttributeError):
            dp.diffraction
        with pytest.raises(AttributeError):
            dp.k_values
        with pytest.raises(AttributeError):
            dp.k_vectors
        with pytest.raises(AttributeError):
            dp.plot()

        dp.compute((box, positions), zoom=1, peak_width=4)
        diff = dp.diffraction
        vals = dp.k_values
        vecs = dp.k_vectors
        N = dp.N_points
        dp.plot()
        dp._repr_png_()

        # Make sure old data is not invalidated by new call to compute()
        box2, positions2 = freud.data.UnitCell.bcc().generate_system(3)
        dp.compute((box2, positions2), zoom=1, peak_width=4)
        assert not np.array_equal(dp.diffraction, diff)
        assert not np.array_equal(dp.k_values, vals)
        assert not np.array_equal(dp.k_vectors, vecs)
        assert not np.array_equal(dp.N_points, N)

    def test_attribute_shapes(self):
        grid_size = 234
        output_size = 123
        dp = freud.diffraction.DiffractionPattern(
            grid_size=grid_size, output_size=output_size
        )
        box, positions = freud.data.UnitCell.fcc().generate_system(4)
        dp.compute((box, positions))

        assert dp.diffraction.shape == (output_size, output_size)
        assert dp.k_values.shape == (output_size,)
        assert dp.k_vectors.shape == (output_size, output_size, 3)
        assert dp.to_image().shape == (output_size, output_size, 4)
        assert dp.N_points == len(positions)

    @pytest.mark.parametrize(
        ("box", "positions"),
        [
            freud.data.make_random_system(box_size=10, num_points=1000, seed=1),
            freud.data.UnitCell.bcc().generate_system(10),
        ],
    )
    @pytest.mark.parametrize("grid_size", [255, 256])
    @pytest.mark.parametrize("output_size", [255, 256])
    @pytest.mark.parametrize("view_orientation", rowan.random.rand(10))
    def test_center_ordered_unordered(
        self, box, positions, grid_size, output_size, view_orientation
    ):
        """Assert the center of the image is an intensity peak for an ordered
        or unordered system.
        """
        # Test different parities (odd/even) of grid_size and output_size
        dp = freud.diffraction.DiffractionPattern(
            grid_size=grid_size, output_size=output_size
        )

        # Use a random view orientation and a random zoom
        zoom = 1 + 10 * np.random.rand()
        dp.compute(
            system=(box, positions),
            view_orientation=view_orientation,
            zoom=zoom,
        )

        # Assert the pixel at the center (k=0) is the maximum value
        diff = dp.diffraction
        max_index = np.unravel_index(np.argmax(diff), diff.shape)
        center_index = (output_size // 2, output_size // 2)
        assert max_index == center_index

        # The value at k=0 should be N_points because of
        # normalization by the number of points
        npt.assert_allclose(dp.diffraction[center_index], len(positions))

    def test_repr(self):
        dp = freud.diffraction.DiffractionPattern()
        assert str(dp) == str(eval(repr(dp)))

        # Use non-default arguments for all parameters
        dp = freud.diffraction.DiffractionPattern(grid_size=123, output_size=234)
        assert str(dp) == str(eval(repr(dp)))

    @pytest.mark.parametrize("size", [2, 5, 10])
    def test_k_values_and_k_vectors(self, size):
        dp = freud.diffraction.DiffractionPattern()

        box, positions = freud.data.make_random_system(size, 1, seed=1)
        zoom = 4
        view_orientation = np.asarray([1, 0, 0, 0])
        dp.compute((box, positions), view_orientation=view_orientation, zoom=zoom)

        output_size = dp.output_size
        npt.assert_allclose(dp.k_values[output_size // 2], 0)
        center_index = (output_size // 2, output_size // 2)
        npt.assert_allclose(dp.k_vectors[center_index], [0, 0, 0])

        # Tests for the first and last k value bins. Uses the math for
        # np.fft.fftfreq and the _k_scale_factor to write an expression for
        # the first and last bins' k values and k vectors.

        scale_factor = 2 * np.pi * output_size / (np.max(box.to_matrix()) * zoom)

        if output_size % 2 == 0:
            first_k_value = -0.5 * scale_factor
            last_k_value = (0.5 - (1 / output_size)) * scale_factor
        else:
            first_k_value = (-0.5 + 1 / (2 * output_size)) * scale_factor
            last_k_value = (0.5 - 1 / (2 * output_size)) * scale_factor

        npt.assert_allclose(dp.k_values[0], first_k_value)
        npt.assert_allclose(dp.k_values[-1], last_k_value)

        first_k_vector = rowan.rotate(
            view_orientation, [first_k_value, first_k_value, 0]
        )
        last_k_vector = rowan.rotate(view_orientation, [last_k_value, last_k_value, 0])
        top_right_k_vector = rowan.rotate(
            view_orientation, [last_k_value, first_k_value, 0]
        )
        bottom_left_k_vector = rowan.rotate(
            view_orientation, [first_k_value, last_k_value, 0]
        )

        npt.assert_allclose(dp.k_vectors[0, 0], first_k_vector)
        npt.assert_allclose(dp.k_vectors[-1, -1], last_k_vector)
        npt.assert_allclose(dp.k_vectors[0, -1], top_right_k_vector)
        npt.assert_allclose(dp.k_vectors[-1, 0], bottom_left_k_vector)

        center = output_size // 2
        top_center_k_vector = rowan.rotate(view_orientation, [0, first_k_value, 0])
        bottom_center_k_vector = rowan.rotate(view_orientation, [0, last_k_value, 0])
        left_center_k_vector = rowan.rotate(view_orientation, [first_k_value, 0, 0])
        right_center_k_vector = rowan.rotate(view_orientation, [last_k_value, 0, 0])

        npt.assert_allclose(dp.k_vectors[0, center], top_center_k_vector)
        npt.assert_allclose(dp.k_vectors[-1, center], bottom_center_k_vector)
        npt.assert_allclose(dp.k_vectors[center, 0], left_center_k_vector)
        npt.assert_allclose(dp.k_vectors[center, -1], right_center_k_vector)

    def test_tetragonal_peaks(self):
        # Spacings (1, 2, 1) give peaks at kx = 2πh, ky = πl for a view along z.
        box, points = freud.data.UnitCell(freud.box.Box(1, 2, 1)).generate_system(
            num_replicas=(16, 8, 8)
        )
        # These settings place every analytic peak exactly on an image pixel.
        dp = freud.diffraction.DiffractionPattern(grid_size=256).compute(
            (box, points), zoom=4, peak_width=0
        )
        indices = dp.k_vectors[..., :2] / [2 * np.pi, np.pi]
        # Pixels whose reciprocal lattice indices are integers are the analytic peaks
        peaks = np.all(np.isclose(indices, np.rint(indices)), axis=-1)
        npt.assert_array_less(0.9 * len(points), dp.diffraction[peaks])

    def test_rotated_view_k_vectors(self):
        box, points = freud.data.UnitCell(freud.box.Box(1, 2, 1)).generate_system(
            num_replicas=(16, 8, 8)
        )
        # Rotate the view 30 degrees about z. The bug is invisible for angles
        # where twice the angle is a symmetry of the pattern (e.g. 45 degrees).
        dp = freud.diffraction.DiffractionPattern(grid_size=256).compute(
            (box, points),
            view_orientation=rowan.from_axis_angle([0, 0, 1], np.pi / 6),
            zoom=4,
            peak_width=0,
        )
        # Intense pixels must be reported at expected peak positions, not elsewhere
        # k = (2πh, πl, 0) in the simulation frame regardless of the view orientation
        bright = dp.diffraction > 0.9 * len(points)
        indices = dp.k_vectors[bright][:, :2] / [2 * np.pi, np.pi]
        npt.assert_allclose(indices, np.rint(indices), atol=0.05)

    def test_cubic_system(self):
        length = 1
        box, positions = freud.data.UnitCell.sc().generate_system(
            num_replicas=16, scale=length, sigma_noise=0.1 * length
        )
        # Pick a non-integer value for zoom, to ensure that peaks besides k=0
        # are not perfectly aligned on pixels.
        dp = freud.diffraction.DiffractionPattern(grid_size=512)
        dp.compute((box, positions), zoom=4.123)

        # Locate brightest areas of diffraction pattern
        # (intensity > threshold), and check that the ideal
        # diffraction peak locations, given by k * R = 2*pi*N
        # for some lattice vector R and integer N, are contained
        # within these regions.
        # This test only checks N in range [-2, 2].
        threshold = 0.2 * dp.N_points
        xs, ys = np.nonzero(dp.diffraction > threshold)
        xy = np.dstack((xs, ys))[0]

        ideal_peaks = {i: False for i in [-2, -1, 0, 1, 2]}

        lattice_vector = np.array([length, length, length])
        for peak in ideal_peaks:
            for x, y in xy:
                k_vector = dp.k_vectors[x, y]
                dot_prod = np.dot(k_vector, lattice_vector)

                if np.isclose(dot_prod, peak * 2 * np.pi, atol=1e-2):
                    ideal_peaks[peak] = True

        assert all(ideal_peaks.values())

    @pytest.mark.parametrize(
        "noncubic_box_params",
        [{"Lx": 3, "Ly": 4, "Lz": 1}, {"Lx": 3, "Ly": 3, "Lz": 3, "xy": 0.21}],
    )
    def test_noncubic_system(self, noncubic_box_params):
        box = freud.box.Box(**noncubic_box_params)
        points = [[0, 0, 0]]
        dp = freud.diffraction.DiffractionPattern()
        dp.compute((box, points))
        assert np.isclose(dp.diffraction[256, 256], 1)

    @pytest.mark.parametrize(
        "box",
        [freud.box.Box(3, 4, 5), freud.box.Box(3, 4, 5, xy=0.21)],
    )
    def test_rotated_box_projection(self, box):
        orientation = rowan.from_axis_angle([0, 0, 1], np.pi / 6)
        rotation = rowan.to_matrix(orientation)
        projected_box = (rotation @ box.to_matrix())[:2, :2]
        dp = freud.diffraction.DiffractionPattern()
        np.testing.assert_allclose(
            dp._calc_proj(orientation, box), np.linalg.inv(projected_box)
        )

        # Points translated by a projected box vector must have fractional
        # coordinates differing by an integer vector.
        points = np.array([[0, 0, 0], box.to_matrix()[:, 0]])
        projected = rowan.rotate(orientation, points)[:, :2]
        fractional = projected @ dp._calc_proj(orientation, box).T
        np.testing.assert_allclose(fractional[1] - fractional[0], [1, 0], atol=1e-7)

    def test_rotated_noncubic_lattice_peaks(self):
        box = freud.box.Box(16, 24, 8)
        points = np.stack(
            np.meshgrid(np.arange(16), np.arange(24), np.arange(8), indexing="ij"),
            axis=-1,
        ).reshape(-1, 3) - [7.5, 11.5, 3.5]
        orientation = rowan.from_axis_angle([0, 0, 1], np.pi / 6)
        dp = freud.diffraction.DiffractionPattern().compute(
            (box, points), view_orientation=orientation, zoom=4, peak_width=0
        )
        for vector in [[2 * np.pi, 0, 0], [0, 2 * np.pi, 0]]:
            k = rowan.rotate(orientation, vector)
            x = np.argmin(np.abs(dp.k_values - k[0]))
            y = np.argmin(np.abs(dp.k_values - k[1]))
            assert np.max(dp.diffraction[y - 2 : y + 3, x - 2 : x + 3]) > 0.8 * len(
                points
            )

    def test_weighted_diffraction(self):
        box = freud.box.Box(Lx=10, Ly=10, Lz=10)
        N = 40
        positions = np.random.uniform(-5, 5, (N, 3))
        weights = np.random.uniform(0, 10, N)
        dp = freud.diffraction.DiffractionPattern(grid_size=256)
        weighted_diffraction = dp.compute((box, positions), weights=weights, reset=True)

        assert np.allclose(weighted_diffraction.diffraction[128, 128], len(positions))

        dp = freud.diffraction.DiffractionPattern(grid_size=256)

        unweighted_diffraction = dp.compute((box, positions), reset=True)

        assert (
            unweighted_diffraction.diffraction != weighted_diffraction.diffraction
        ).any()
