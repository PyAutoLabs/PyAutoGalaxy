from abc import ABC, abstractmethod
import numpy as np
from typing import Callable, List, Optional, Tuple

import autoarray as aa


class CSESpec:
    def __init__(
        self,
        func: Callable,
        core_radii_from: Callable,
        sample_radii_from: Callable,
        total_cses: int,
        sample_points: int,
        amplitude: float = 1.0,
        fit_floor_from: Optional[Callable] = None,
    ):
        """
        How a mass profile's convergence is decomposed into cored steep ellipsoids (CSEs).

        A mass profile returns one from `MassProfileCSE.cse_spec`, and
        `MassProfileCSE.decompose_convergence_via_cse` fits the CSEs from it.

        Parameters
        ----------
        func
            The radial convergence function the CSEs are fitted to.
        core_radii_from
            The function of a number of CSEs which returns their core radii.
        sample_radii_from
            The function of a number of radii which returns the radii `func` is fitted at.
        total_cses
            The number of CSEs.
        sample_points
            The number of radii the fit samples (larger than `total_cses`).
        amplitude
            A factor the fitted CSE amplitudes are multiplied by. The fit is relative to
            `func`, so `func` cannot be zero; a profile whose normalisation can be zero
            gives `func` with unit normalisation and its normalisation here.
        fit_floor_from
            A function of radius which is added to `func` in the denominator of the relative
            error the fit minimises, so that radii where `func` is well below it are fitted
            to an absolute error. If `None`, every radius is fitted to its relative error.
        """
        self.func = func
        self.core_radii_from = core_radii_from
        self.sample_radii_from = sample_radii_from
        self.total_cses = total_cses
        self.sample_points = sample_points
        self.amplitude = amplitude
        self.fit_floor_from = fit_floor_from


class MassProfileCSE(ABC):
    r"""
    Cored Steep Ellipsoid (CSE) decomposition mixin for mass profiles.

    Provides the machinery to decompose an arbitrary projected convergence profile into
    a sum of cored steep ellipsoid (CSE) basis functions, enabling analytic deflection
    angle evaluation via Oguri (2021).

    The 1-D CSE convergence basis function (Oguri 2021 Eq. 14) is:

    .. math::

        \kappa_{\rm CSE}(r; s) = \frac{1}{2(s^2 + r^2)^{3/2}}

    where :math:`s` is the CSE core radius.  An arbitrary convergence profile
    :math:`\kappa(r)` is approximated as:

    .. math::

        \kappa(r) \approx \sum_{j} A_j \, \kappa_{\rm CSE}(r; s_j)

    The amplitudes :math:`A_j` and core radii :math:`s_j` are found by linear least
    squares on a log-spaced radial grid.  The deflection angles of each CSE component
    are computed analytically from Oguri (2021) Eq. 19–20, and the total deflection is
    their sum. The lensing potential of each component is also analytic, so a potential and
    deflections computed from the same CSEs agree exactly.

    References
    ----------
    - Oguri 2021, PASP, 133, 074504  (arXiv:2106.11464)
    """

    @staticmethod
    def convergence_cse_1d_from(
        grid_radii: np.ndarray, core_radius: float, xp=np
    ) -> np.ndarray:
        """
        One dimensional function which is solved to decompose a convergence profile in cored steep ellipsoids, given by
        equation (14) of Oguri 2021 (https://arxiv.org/abs/2106.11464).

        Parameters
        ----------
        grid_radii
            The 1D radial coordinates the decomposition is performed for.
        core_radius
            The core radius of the cored steep ellisoid used for this decomposition.

        """
        return 1.0 / (2.0 * (core_radius**2.0 + grid_radii**2.0) ** (1.5))

    @staticmethod
    def deflections_via_cse_from(
        term1: float,
        term2: float,
        term3: float,
        term4: float,
        axis_ratio_squared: float,
        core_radius: float,
        xp=np,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns the (y, x) deflection angles of a 1d cored steep ellisoid (CSE) profile, given by equation (19) and (20) of
        Oguri 2021 (https://arxiv.org/abs/2106.11464).

        To accelerate the deflection angle computation terms are computed separated, defined as term1, 2, 3, 4.

        Parameters
        ----------
        """
        phi = xp.sqrt(axis_ratio_squared * core_radius**2.0 + term1)
        Psi = (phi + core_radius) ** 2.0 + term2
        bottom = core_radius * phi * Psi
        defl_x = (term3 * (phi + axis_ratio_squared * core_radius)) / bottom
        defl_y = (term4 * (phi + core_radius)) / bottom
        return defl_y, defl_x

    @staticmethod
    def potential_via_cse_from(
        term1: float,
        term2: float,
        axis_ratio: float,
        core_radius: float,
        xp=np,
    ) -> np.ndarray:
        r"""
        Returns the lensing potential of a cored steep ellipsoid (CSE), following Oguri 2021
        (https://arxiv.org/abs/2106.11464):

        .. math::

            \psi = \frac{q}{2 s} \ln \frac{(\phi + s)^2 + (1 - q^2) x^2}{(1 + q)^2 s^2},
            \qquad \phi = \sqrt{q^2 (s^2 + x^2) + y^2}

        Its gradient is the deflection of `deflections_via_cse_from`, and it is zero at the
        centre.

        Parameters
        ----------
        term1
            The term :math:`q^2 x^2 + y^2`.
        term2
            The term :math:`(1 - q^2) x^2`.
        axis_ratio
            The axis ratio :math:`q`.
        core_radius
            The core radius :math:`s`.
        """
        phi = xp.sqrt(axis_ratio**2.0 * core_radius**2.0 + term1)

        # The argument of the logarithm minus one, written without the difference of nearly
        # equal numbers it is at radii well inside the core. The amplitudes of the CSEs
        # cancel, which would make that rounding error visible.
        excess = (
            term1
            + term2
            + 2.0 * core_radius * term1 / (phi + axis_ratio * core_radius)
        ) / ((1.0 + axis_ratio) * core_radius) ** 2.0

        return axis_ratio / (2.0 * core_radius) * xp.log1p(excess)

    @staticmethod
    def sum_over_cses_from(
        func: Callable, amplitude_list: np.ndarray, core_radius_list: np.ndarray, xp=np
    ) -> np.ndarray:
        """
        The sum over every cored steep ellipsoid (CSE) of its amplitude times `func`, a
        function of the core radius which returns values at the points of a grid.

        JAX evaluates all CSEs as one array of shape (total_cses, total_points). A
        Python loop would put one copy of `func` per CSE in the compiled program, and the
        second derivatives a critical curve needs then take minutes to compile. The sum is
        a matrix product because `xp.sum` over the CSEs takes twice the time and memory,
        and there is one product per component because stacking the components first makes
        the deflections slower.

        NumPy has nothing to compile, so it keeps the loop, which holds one CSE in memory
        at a time instead of all of them. Over-sampled grids can have millions of points.

        Parameters
        ----------
        func
            The function of the core radius, whose last axis is the points of the grid. It
            is called with one core radius (NumPy) or with all of them in an array of shape
            (total_cses, 1) (JAX), so it must broadcast. A quantity with components, such as
            the deflections, is returned as a tuple of them.
        amplitude_list
            The amplitude of every CSE.
        core_radius_list
            The core radius of every CSE.
        """
        if xp is np:
            return sum(
                amplitude * np.asarray(func(core_radius))
                for amplitude, core_radius in zip(amplitude_list, core_radius_list)
            )

        values = func(core_radius_list[:, None])

        if isinstance(values, tuple):
            return xp.stack([amplitude_list @ component for component in values])

        return amplitude_list @ values

    @abstractmethod
    def cse_spec(self, grid_radii: np.ndarray, xp=np) -> "CSESpec":
        """
        How this profile's convergence is decomposed into cored steep ellipsoids: the
        radial function fitted, the radial range of the fit and the numbers of CSEs and of
        sample points. A profile that uses the CSE decomposition overrides this method.

        Parameters
        ----------
        grid_radii
            The radial coordinates the decomposition will be evaluated on (some profiles
            set the fitted range from them).
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not define a CSE decomposition."
        )


    def decompose_convergence_via_cse(
        self, grid_radii: np.ndarray, xp=np
    ) -> Tuple[List, List]:
        """
        The amplitudes and core radii of the cored steep ellipsoids (CSEs) this profile's
        convergence is decomposed into, as `cse_spec` describes.

        Parameters
        ----------
        grid_radii
            The radial coordinates the decomposition will be evaluated on.
        """
        spec = self.cse_spec(grid_radii=grid_radii, xp=xp)

        amplitude_list, core_radius_list = self._decompose_convergence_via_cse_from(
            func=spec.func,
            core_radius_list=spec.core_radii_from(spec.total_cses),
            r_samples=spec.sample_radii_from(spec.sample_points),
            fit_floor_from=spec.fit_floor_from,
            xp=xp,
        )

        return spec.amplitude * amplitude_list, core_radius_list

    def _decompose_convergence_via_cse_from(
        self,
        func: Callable,
        core_radius_list: np.ndarray,
        r_samples: np.ndarray,
        fit_floor_from: Optional[Callable] = None,
        xp=np,
    ) -> Tuple[List, List]:
        """
        Decompose the convergence of a mass profile into cored steep elliptical (cse) profiles.

        This uses an input function `func` which is specific to the inherited mass profile, and defines the function
        which is solved for in order to decompose its convergence into cses.

        Parameters
        ----------
        func
            The function representing the profile that is decomposed into CSEs.
        core_radius_list
            The core radius of every CSE used to approximate the input func.
        r_samples
            The radii the input func is fitted at (there should be more of them than CSEs).
        fit_floor_from
            A function of radius added to `func` in the denominator of the relative error the
            fit minimises (see `CSESpec`).

        Returns
        -------
        Tuple[List, List]
            A list of amplitudes and core radii of every cored steep elliptical (cse) the mass profile is decomposed
            into.
        """
        error_sigma = 0.1  # error spread. Could be any value.

        y_samples = xp.ones_like(r_samples) / error_sigma
        y_samples_func = func(r_samples)

        if fit_floor_from is not None:
            scale = y_samples_func + fit_floor_from(r_samples)
            y_samples = y_samples * (y_samples_func / scale)
            y_samples_func = scale

        # Different from Masamune's (2106.11464) method, I set S to a series fixed values. So that
        # the decomposition can be solved linearly.
        #
        # The coefficient matrix is built vectorised (rather than the original
        # per-column / per-row Python loops that assigned into an ``np.zeros``
        # buffer) so the decomposition traces cleanly under ``jax.jit`` when
        # ``xp`` is ``jax.numpy`` — a Python loop writing into a NumPy array
        # cannot hold tracers. Element ``[k, j]`` matches the original:
        # ``convergence_cse_1d_from(r_samples[k], core_radius_list[j]) /
        # (y_samples_func[k] * error_sigma)``. Shape ``(sample_points, total_cses)``.
        coefficient_matrix = self.convergence_cse_1d_from(
            r_samples[:, None], core_radius_list[None, :], xp=xp
        ) / (y_samples_func[:, None] * error_sigma)

        # Solve the least-squares problem by QR factorisation with both
        # backends, so NumPy and JAX give the same fit. (Their QR routines
        # differ, so on this conditioning the amplitudes agree to about 1e-6
        # of the largest one; the deflections agree to 1e-7 or better at
        # r >= 1e-3.)
        #
        # Do not use an SVD-based ``lstsq`` here. The matrix is very
        # ill-conditioned (condition number 1e16 or more), and SciPy's
        # ``lstsq`` (gelsd) drops its small singular values, returning a
        # rank-deficient fit that misses the core: the central convergence
        # was wrong by up to a factor of ~40. Under JAX the SVD's reverse-mode
        # derivative is also NaN on this matrix, so ``jax.grad`` of the
        # deflections was NaN. The QR solve keeps every column, gives the
        # accurate amplitudes and has a finite derivative.
        if xp is np:
            from scipy.linalg import solve_triangular
        else:
            from jax.scipy.linalg import solve_triangular

        q_matrix, r_matrix = xp.linalg.qr(coefficient_matrix)
        amplitude_list = solve_triangular(r_matrix, q_matrix.T @ y_samples)

        return amplitude_list, core_radius_list

    @aa.decorators.to_vector_yx
    @aa.decorators.transform(rotate_back=True)
    def deflections_2d_via_cse_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The deflection angles of this profile via its CSE decomposition (see `cse_spec`).
        """
        return self._deflections_2d_via_cse_from(grid=grid, xp=xp, **kwargs)


    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def convergence_2d_via_cse_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The convergence of this profile via its CSE decomposition (see `cse_spec`).
        """
        elliptical_radii = self.elliptical_radii_grid_from(grid=grid, xp=xp, **kwargs)

        return self._convergence_2d_via_cse_from(grid_radii=elliptical_radii, xp=xp)

    def _convergence_2d_via_cse_from(
        self, grid_radii: np.ndarray, xp=np, **kwargs
    ) -> np.ndarray:
        """
        Calculate the projected 2D convergence from a grid of radial coordinates, by computing and summing the
        convergence of each individual cse used to decompose the mass profile.

        The cored steep elliptical (cse) decomposition of a given mass profile (e.g. `convergence_cse_1d_from`) is
        defined for every mass profile and defines how it is efficiently decomposed its cses.

        Parameters
        ----------
        grid_radii
            The grid of 1D radial arc-second coordinates the convergence is computed on.
        """

        amplitude_list, core_radius_list = self.decompose_convergence_via_cse(
            grid_radii=grid_radii, xp=xp
        )

        return self.sum_over_cses_from(
            func=lambda core_radius: self.convergence_cse_1d_from(
                grid_radii=grid_radii, core_radius=core_radius, xp=xp
            ),
            amplitude_list=amplitude_list,
            core_radius_list=core_radius_list,
            xp=xp,
        )

    def _deflections_2d_via_cse_from(self, grid: np.ndarray, xp=np, **kwargs) -> np.ndarray:
        """
        Calculate the projected 2D deflection angles from a grid of radial coordinates, by computing and summing the
        deflections of each individual cse used to decompose the mass profile.

        The cored steep elliptical (cse) decomposition of a given mass profile (e.g. `convergence_cse_1d_from`) is
        defined for every mass profile and defines how it is efficiently decomposed its cses.

        Parameters
        ----------
        grid_radii
            The grid of 1D radial arc-second coordinates the convergence is computed on.
        """

        amplitude_list, core_radius_list = self.decompose_convergence_via_cse(
            grid_radii=self.radial_grid_from(grid=grid, xp=xp, **kwargs), xp=xp
        )
        q = self.axis_ratio(xp)
        q2 = q**2.0
        grid_y = grid.array[:, 0]
        grid_x = grid.array[:, 1]
        gridx2 = grid_x**2.0
        gridy2 = grid_y**2.0
        term1 = q2 * gridx2 + gridy2
        term2 = (1.0 - q2) * gridx2
        term3 = q * grid_x
        term4 = q * grid_y

        # To accelarate deflection angle computation, I define term1, term2, term3, term4 to avoid
        # repeated matrix operation. There might be still space for optimization.

        deflections_2d = self.sum_over_cses_from(
            func=lambda core_radius: self.deflections_via_cse_from(
                axis_ratio_squared=q2,
                core_radius=core_radius,
                term1=term1,
                term2=term2,
                term3=term3,
                term4=term4,
                xp=xp,
            ),
            amplitude_list=amplitude_list,
            core_radius_list=core_radius_list,
            xp=xp,
        )

        return deflections_2d.T

    @aa.over_sample
    @aa.decorators.to_array
    @aa.decorators.transform
    def potential_2d_via_cse_from(self, grid: aa.type.Grid2DLike, xp=np, **kwargs):
        """
        The lensing potential of this profile via its CSE decomposition (see `cse_spec`).

        It sums the analytic potentials of the CSEs `deflections_2d_via_cse_from` uses, so
        its gradient is those deflections.

        Parameters
        ----------
        grid
            The grid of (y,x) arc-second coordinates the potential is computed on.
        """
        amplitude_list, core_radius_list = self.decompose_convergence_via_cse(
            grid_radii=self.radial_grid_from(grid=grid, xp=xp, **kwargs), xp=xp
        )
        q = self.axis_ratio(xp)
        q2 = q**2.0
        gridx2 = grid.array[:, 1] ** 2.0
        gridy2 = grid.array[:, 0] ** 2.0
        term1 = q2 * gridx2 + gridy2
        term2 = (1.0 - q2) * gridx2

        return self.sum_over_cses_from(
            func=lambda core_radius: self.potential_via_cse_from(
                term1=term1,
                term2=term2,
                axis_ratio=q,
                core_radius=core_radius,
                xp=xp,
            ),
            amplitude_list=amplitude_list,
            core_radius_list=core_radius_list,
            xp=xp,
        )
