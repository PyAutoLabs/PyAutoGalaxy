"""
`LensCalc` — a calculator that derives all secondary lensing quantities from a deflection callable.

Given any object that exposes `deflections_yx_2d_from` (a `MassProfile`, `Galaxy`, `Galaxies`, or
`Tracer`), `LensCalc` computes:

- **Hessian** (four components: H_yy, H_xy, H_yx, H_xx) — the matrix of second derivatives of the
  lensing potential, computed by finite differences (NumPy) or automatic differentiation (JAX).
- **Convergence via Hessian** — κ = 0.5 (H_yy + H_xx), independent of the analytic profile formula.
- **Shear** — γ₁ = 0.5 (H_xx − H_yy), γ₂ = 0.5 (H_xy + H_yx).
- **Magnification** — μ = 1 / det(I − H).
- **Critical curves** — image-plane loci where det(I − H) = 0, found via marching squares.
- **Caustics** — source-plane images of the critical curves.
- **Einstein radius** — the effective radius from the area enclosed by the tangential critical curve.
- **Fermat potential** — φ(θ) = ½|θ − β|² − ψ(θ), using the optional potential callable.

The class is constructed with `LensCalc.from_mass_obj(mass)` or `LensCalc.from_tracer(tracer)`.
"""
from functools import wraps
import importlib
import logging
import warnings
import numpy as np
from typing import List, Optional, Tuple, Union

from autonerves import conf

import autoarray as aa

from autogalaxy.util.shear_field import ShearYX2DIrregular

logger = logging.getLogger(__name__)

_OPTIONAL_DEP_WARNED: set = set()


def _maybe_optional_dep_warn(import_name: str, feature_name: str) -> bool:
    """
    Return True (and warn once per process for ``feature_name``) if the
    optional dependency ``import_name`` is not installed; False otherwise.

    Callers that get True must early-return a soft-fail value (NaN, empty
    list, etc.) — a search-killing raise here would discard the post-fit
    metric write of an otherwise-converged search. Mirrors PyAutoLens's
    ``_maybe_magzero_warn`` for the same reason.
    """
    try:
        importlib.import_module(import_name)
        return False
    except ModuleNotFoundError:
        if feature_name not in _OPTIONAL_DEP_WARNED:
            logger.warning(
                "Optional dependency '%s' not installed; '%s' returning "
                "NaN/empty. pip install %s to enable it.",
                import_name, feature_name, import_name,
            )
            _OPTIONAL_DEP_WARNED.add(feature_name)
        return True


class _Unfingerprintable(Exception):
    """Raised while building a Hessian cache key when an input cannot be keyed exactly (the call is not cached)."""


# Attributes that never change a deflection angle: model-object bookkeeping (``af.ModelObject`` ``id`` and
# ``_label``).
# Leaving them out of the key lets equal mass objects built separately share a cached Hessian.
_FINGERPRINT_SKIP_ATTRIBUTES = frozenset({"id", "_label"})

# Arrays up to this many bytes are keyed by their bytes, larger ones by a BLAKE2b digest of them.
_FINGERPRINT_INLINE_BYTES = 1024


def _is_jax_tracer(value) -> bool:
    """True if ``value`` is a JAX tracer (inside ``jax.jit`` / ``grad`` / ``vmap``). JAX is not imported here."""
    jax = __import__("sys").modules.get("jax")
    if jax is None:
        return False
    return isinstance(value, jax.core.Tracer)


def _has_slot_attributes(cls) -> bool:
    """True if ``cls`` keeps instance state in ``__slots__`` (outside ``__dict__``)."""
    for klass in cls.__mro__:
        slots = klass.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        if any(slot not in ("__dict__", "__weakref__") for slot in slots):
            return True
    return False


def _array_fingerprint(values) -> tuple:
    values = np.ascontiguousarray(values)
    if values.dtype.hasobject:
        raise _Unfingerprintable("object array")
    data = values.tobytes()
    if len(data) > _FINGERPRINT_INLINE_BYTES:
        import hashlib

        data = hashlib.blake2b(data, digest_size=32).digest()
    return ("ndarray", values.dtype.str, values.shape, data)


def _content_fingerprint(value, _active=None, _budget=None) -> tuple:
    """
    Returns a hashable key that is equal for two values if and only if they hold exactly the same content.

    Floats are keyed by ``float.hex`` (so ``0.0`` and ``-0.0`` differ and NaN equals NaN), numbers keep their
    type, arrays are keyed by dtype, shape and bytes, and objects by their class and every attribute in their
    ``__dict__`` (except the bookkeeping attributes in ``_FINGERPRINT_SKIP_ATTRIBUTES``). Anything that cannot be
    keyed exactly (a JAX tracer, a function, an object without ``__dict__``, a reference cycle, ...) raises
    ``_Unfingerprintable``, and the caller then does not cache.
    """
    if _active is None:
        _active = set()
        _budget = [200_000]

    _budget[0] -= 1
    if _budget[0] < 0:
        raise _Unfingerprintable("object too large to fingerprint")

    if value is None or isinstance(value, (bool, str, bytes)):
        return (type(value).__name__, value)
    if isinstance(value, float):
        return ("float", float.hex(value))
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, complex):
        return ("complex", float.hex(value.real), float.hex(value.imag))
    if isinstance(value, np.generic):
        return ("np", value.dtype.str, value.tobytes())
    if isinstance(value, np.ndarray):
        return _array_fingerprint(value)
    if _is_jax_tracer(value):
        raise _Unfingerprintable("JAX tracer")
    if type(value).__module__.split(".")[0] in ("jax", "jaxlib"):
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            return ("jax",) + _array_fingerprint(np.asarray(value))
        raise _Unfingerprintable(f"JAX object {type(value)}")
    if isinstance(value, type(np)):
        return ("module", value.__name__)

    if id(value) in _active:
        raise _Unfingerprintable("reference cycle")
    _active.add(id(value))
    try:
        if isinstance(value, (list, tuple)):
            return (type(value).__name__,) + tuple(
                _content_fingerprint(v, _active, _budget) for v in value
            )
        if isinstance(value, dict):
            items = []
            for k, v in value.items():
                if not isinstance(k, (str, int)):
                    raise _Unfingerprintable("dict key")
                items.append((type(k).__name__, k, _content_fingerprint(v, _active, _budget)))
            return ("dict", tuple(sorted(items, key=lambda item: (item[0], str(item[1])))))
        if callable(value) or isinstance(value, type):
            raise _Unfingerprintable(f"callable {type(value)}")
        attributes = getattr(value, "__dict__", None)
        if attributes is None or _has_slot_attributes(type(value)):
            raise _Unfingerprintable(f"state outside __dict__ {type(value)}")
        cls = type(value)
        return (
            "object",
            cls.__module__,
            cls.__qualname__,
            tuple(
                (name, _content_fingerprint(attributes[name], _active, _budget))
                for name in sorted(attributes)
                if name not in _FINGERPRINT_SKIP_ATTRIBUTES
            ),
        )
    finally:
        _active.discard(id(value))


def _callable_fingerprint(func) -> tuple:
    """
    The content key of a ``LensCalc`` deflection callable: a bound method keyed by its function and the content of
    the object it is bound to (a mass profile, galaxy, galaxies or tracer), a ``functools.partial`` (the
    multi-plane ``deflections_between_planes_from`` with ``plane_i`` / ``plane_j``) by that plus its bound
    arguments. Any other callable (a lambda, a closure) cannot be keyed and raises ``_Unfingerprintable``.
    """
    from functools import partial

    if isinstance(func, partial):
        return (
            "partial",
            _callable_fingerprint(func.func),
            _content_fingerprint(func.args),
            _content_fingerprint(dict(func.keywords)),
        )
    owner = getattr(func, "__self__", None)
    function = getattr(func, "__func__", None)
    if owner is None or function is None or isinstance(owner, type(np)):
        raise _Unfingerprintable(f"deflection callable {func!r}")
    return (
        "method",
        function.__module__,
        function.__qualname__,
        _content_fingerprint(owner),
    )


class _HessianCache:
    """
    A small least-recently-used cache of ``LensCalc.hessian_from`` results, keyed on content (see
    ``LensCalc._hessian_cache_key``).

    Visualization asks for the same Hessian many times through different ``LensCalc`` objects: every
    ``subplot_tracer`` of the same tracer builds a new one for its critical curves (a 10^6-point
    calculation on a cluster), and a point fit computes the Hessian at its observed positions once for the
    precision tensor and again for the magnifications, in ``visualize`` and again in ``visualize_combined``.
    Keying on the mass object's content rather than on the ``LensCalc`` object lets all of these share one
    calculation, with bit-identical results.

    It is bounded both by entry count and by bytes: one 10^6-point Hessian is 32 MB, while a Hessian at a
    handful of observed positions is a few hundred bytes. A result larger than ``max_bytes`` is not cached.
    """

    def __init__(self, max_entries: int = 64, max_bytes: int = 128 * 1024**2):
        from collections import OrderedDict

        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    def __len__(self):
        return len(self._entries)

    @property
    def nbytes(self) -> int:
        return self._bytes

    def clear(self):
        self._entries.clear()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key):
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry[0]

    def put(self, key, hessian):
        size = int(sum(getattr(component, "nbytes", 0) for component in hessian))
        if size > self.max_bytes:
            return
        if key in self._entries:
            self._bytes -= self._entries.pop(key)[1]
        self._entries[key] = (hessian, size)
        self._bytes += size
        while len(self._entries) > self.max_entries or self._bytes > self.max_bytes:
            _, (_, evicted) = self._entries.popitem(last=False)
            self._bytes -= evicted


_hessian_cache = _HessianCache()


def hessian_cache_clear():
    """Empty the content-keyed ``LensCalc.hessian_from`` cache (see ``_HessianCache``)."""
    _hessian_cache.clear()


def grid_scaled_2d_for_marching_squares_from(
    grid_pixels_2d: aa.Grid2D,
    shape_native: Tuple[int, int],
    mask: aa.Mask2D,
) -> aa.Grid2DIrregular:
    pixel_scales = mask.pixel_scales
    origin = mask.origin

    grid_scaled_1d = aa.util.geometry.grid_scaled_2d_slim_from(
        grid_pixels_2d_slim=grid_pixels_2d,
        shape_native=shape_native,
        pixel_scales=pixel_scales,
        origin=origin,
    )

    grid_scaled_1d[:, 0] -= pixel_scales[0] / 2.0
    grid_scaled_1d[:, 1] += pixel_scales[1] / 2.0

    return aa.Grid2DIrregular(values=grid_scaled_1d)


def evaluation_grid_origin_from(grid, zoom) -> Tuple[float, float]:
    """
    Returns the (y,x) centre, in scaled coordinates, of the zoomed region of a grid.

    ``zoom.offset_scaled`` is relative to the centre of the mask, so the mask's own origin is added to it. The
    coordinates of a grid can also be shifted from those of its mask, and a shift which is the same for every pixel is
    therefore added too.

    Parameters
    ----------
    grid
        The uniform grid, which may be masked, whose zoomed region is evaluated.
    zoom
        The ``Zoom2D`` of the mask of this grid.
    """
    mask = grid.mask

    origin = tuple(
        centre + offset for centre, offset in zip(mask.origin, zoom.offset_scaled)
    )

    if _is_jax_tracer(grid.array):
        return origin

    grid_of_mask = aa.util.grid_2d.grid_2d_slim_via_mask_from(
        mask_2d=np.array(mask), pixel_scales=mask.pixel_scales, origin=mask.origin
    )
    shift = np.asarray(grid.slim.array) - grid_of_mask
    shift_centre = 0.5 * (shift.min(axis=0) + shift.max(axis=0))

    # Coordinates which are not those of a shifted uniform grid (e.g. they are ray-traced) have no such centre, and
    # rounding errors are not a shift.
    is_shifted = np.max(np.abs(shift_centre)) > 1.0e-6 * mask.pixel_scale
    is_uniform = np.max(np.abs(shift - shift_centre)) < 1.0e-3 * mask.pixel_scale

    if not (is_shifted and is_uniform):
        return origin

    return tuple(float(centre + value) for centre, value in zip(origin, shift_centre))


def evaluation_grid_is_unmasked_from(mask, zoom, shape_native, pixel_scale):
    """
    Returns a 2D bool array which is ``True`` at the pixels of an evaluation grid that are inside an unmasked pixel of
    the original mask.

    The evaluation grid is the square around the unmasked pixels, so for example the corners around a circular mask are
    masked. It has no mask itself, because the eigen values are needed at all of its pixels to find contours.

    Parameters
    ----------
    mask
        The mask of the grid which is evaluated.
    zoom
        The ``Zoom2D`` of this mask, whose centre is the centre of the evaluation grid.
    shape_native
        The shape of the evaluation grid in pixels.
    pixel_scale
        The pixel scale of the evaluation grid.
    """
    index_list, is_inside_list = [], []

    for axis in range(2):
        offset = np.arange(shape_native[axis]) - (shape_native[axis] - 1) / 2.0
        index = zoom.centre[axis] + offset * pixel_scale / mask.pixel_scales[axis]
        index = np.rint(index).astype(int)
        is_inside_list.append((index >= 0) & (index < mask.shape_native[axis]))
        index_list.append(np.clip(index, 0, mask.shape_native[axis] - 1))

    return ~np.array(mask, dtype=bool)[np.ix_(*index_list)] & np.logical_and.outer(
        *is_inside_list
    )


def evaluation_grid(func):
    """Resample the effective zoom field, limiting both evaluation-grid axes.

    When capped, keep square pixels and the existing zoom centre. The longest
    axis spans its original physical field exactly; round the shorter axis up
    so it is not cropped (padding is less than one pixel in total). Below the
    cap, retain the requested spacing and existing integer rounding.
    """
    @wraps(func)
    def wrapper(
        lensing_obj, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ):
        if hasattr(grid, "is_evaluation_grid"):
            if grid.is_evaluation_grid:
                return func(lensing_obj, grid, pixel_scale)

        pixel_scale_ratio = grid.pixel_scale / pixel_scale

        zoom = aa.Zoom2D(mask=grid.mask)

        zoom_shape_native = zoom.shape_native
        shape_native = (
            int(pixel_scale_ratio * zoom_shape_native[0]),
            int(pixel_scale_ratio * zoom_shape_native[1]),
        )

        max_evaluation_grid_size = conf.instance["general"]["grid"][
            "max_evaluation_grid_size"
        ]

        if max(shape_native) > max_evaluation_grid_size:
            longest_axis = max(zoom_shape_native)
            pixel_scale = (
                grid.pixel_scale * longest_axis / max_evaluation_grid_size
            )
            # Integer ceiling avoids floating-point round-off adding a pixel
            # beyond the cap when an axis should land exactly on it.
            shape_native = tuple(
                (pixels * max_evaluation_grid_size + longest_axis - 1) // longest_axis
                for pixels in zoom_shape_native
            )

        is_unmasked = evaluation_grid_is_unmasked_from(
            mask=grid.mask,
            zoom=zoom,
            shape_native=shape_native,
            pixel_scale=pixel_scale,
        )

        grid = aa.Grid2D.uniform(
            shape_native=shape_native,
            pixel_scales=(pixel_scale, pixel_scale),
            origin=evaluation_grid_origin_from(grid=grid, zoom=zoom),
            respect_small_datasets=False,
        )

        grid.is_evaluation_grid = True
        grid.is_unmasked = is_unmasked

        return func(lensing_obj, grid, pixel_scale)

    return wrapper


def eigen_value_discriminant_from(hessian_yy, hessian_xy, hessian_yx, hessian_xx):
    r"""
    Returns :math:`\gamma_1^2 + \gamma_2^2 - \omega^2` from the Hessian components of ``LensCalc.hessian_from``.

    The eigen values of the lensing Jacobian (see ``eigen_value_from``) are complex where this is negative. It is
    never negative for a single lens plane, where the rotation :math:`\omega` is zero.
    """
    gamma_1 = 0.5 * (hessian_xx - hessian_yy)

    # gamma_2^2 - omega^2, for gamma_2 = (H_xy + H_yx) / 2 and omega = (H_xy - H_yx) / 2.
    return gamma_1**2 + hessian_xy * hessian_yx


def eigen_value_from(hessian_yy, hessian_xy, hessian_yx, hessian_xx, sign, xp=np):
    r"""
    Returns an eigen value of the lensing Jacobian, from the Hessian components of ``LensCalc.hessian_from``:

    .. math::

        1 - \kappa \mp \sqrt{\gamma_1^2 + \gamma_2^2 - \omega^2}

    The rotation :math:`\omega` is the antisymmetric part of the Hessian. It is zero for a single lens plane, but not for
    multi-plane deflections, which are not the gradient of a potential. The product of the two eigen values is the
    determinant of the Jacobian, so they are zero where the magnification diverges.

    Where the eigen values are complex (:math:`\omega` exceeds the shear) their real part is returned. The determinant
    is not zero where this real part is, so a zero contour there is not a critical curve (see
    ``LensCalc._critical_curve_list_from``).

    Parameters
    ----------
    sign
        -1 for the tangential and +1 for the radial eigen value.
    """
    convergence = 0.5 * (hessian_yy + hessian_xx)
    square = eigen_value_discriminant_from(
        hessian_yy, hessian_xy, hessian_yx, hessian_xx
    )

    # The square root of zero has no finite gradient, so it is never evaluated there.
    is_real = square > 0.0
    root = xp.where(is_real, xp.sqrt(xp.where(is_real, square, 1.0)), 0.0)

    return 1.0 - convergence + sign * root


def is_critical_curve_from(points, discriminant_from) -> bool:
    """
    Returns whether a zero contour of an eigen value is a critical curve, instead of a contour of the real part of
    complex eigen values.

    With more than one lens plane there are small regions where the eigen values are complex. Their real part,
    1 - convergence, can be zero there, but the determinant of the Jacobian is not, so the magnification is finite.
    A contour is a critical curve if the eigen values are real along at least half of its length. Contours which only
    partly cross such a region are common, and the part outside the region is a critical curve, so they are kept
    whole.

    Parameters
    ----------
    points
        The points of the contour in order, of shape (total_points, 2).
    discriminant_from
        A function which returns ``eigen_value_discriminant_from`` at points in the same coordinates.
    """
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    is_complex = np.asarray(discriminant_from(0.5 * (points[1:] + points[:-1]))) < 0.0

    return bool(np.sum(lengths[is_complex]) <= 0.5 * np.sum(lengths))


def einstein_radius_of_curves_from(einstein_radius_list) -> float:
    """
    Returns the one Einstein radius of a lens from the Einstein radii of its tangential critical curves.

    This is the largest of them, so the radius of the circle with the same area as the largest tangential critical
    curve. It is 0.0 if there are no curves. Every ``LensCalc`` method which returns one Einstein radius or
    Einstein mass follows this rule.
    """
    return max(einstein_radius_list, default=0.0)


def largest_region_boundary_from(is_region, xp=np):
    """
    Returns the cells next to the outer boundary, on both of its sides, of the largest connected region of ``True``
    cells of a 2D array.

    Holes count as part of the region which encloses them, so their boundaries are not returned. All cells are
    ``False`` if there is no region. The function can be traced by ``jax.jit``.
    """

    def neighbour_max(values, edge):
        padded = xp.pad(values, 1, constant_values=edge)
        return xp.maximum(
            xp.maximum(padded[:-2, 1:-1], padded[2:, 1:-1]),
            xp.maximum(padded[1:-1, :-2], padded[1:-1, 2:]),
        )

    def spread(values, allowed, edge):
        """Spread the largest value to every allowed cell connected to it."""

        def step(state):
            old = state[1]
            return old, xp.where(
                allowed, xp.maximum(old, neighbour_max(old, edge)), 0
            )

        def is_changing(state):
            return xp.any(state[0] != state[1])

        state = (xp.where(allowed, values, 0) - 1, xp.where(allowed, values, 0))

        if xp is np:
            while is_changing(state):
                state = step(state)
        else:
            import jax

            state = jax.lax.while_loop(is_changing, step, state)

        return state[1]

    # The cells which are connected to the edge of the array without crossing a region.
    exterior = spread(xp.zeros(is_region.shape, dtype=int), ~is_region, edge=1)

    index = xp.arange(1, is_region.size + 1).reshape(is_region.shape)
    region = spread(index, exterior == 0, edge=0)

    ordered = xp.sort(region.ravel())
    size = xp.searchsorted(ordered, region, side="right") - xp.searchsorted(
        ordered, region, side="left"
    )
    size = xp.where(region > 0, size, 0)
    largest = ((region > 0) & (region == region.ravel()[xp.argmax(size)])).astype(int)

    inner_side = largest * neighbour_max(exterior, edge=0)
    outer_side = exterior * neighbour_max(largest, edge=0)

    return (inner_side + outer_side) > 0


def area_within_padded_paths_from(paths, delta):
    """
    Returns the area within each closed path of an array of paths which are padded with NaNs, using JAX.

    ``ZeroSolver`` stops a path within about one step of where it began, without repeating its first point, so the
    segment which closes the path is included here. The function can be traced by ``jax.jit`` and differentiated.

    The straight segments between the points cut inside the curve. A segment of length c on a curve of curvature k
    misses an area of c^3 k / 12, and the sum of c k around any closed curve is 2 pi, so for steps of equal length the
    missing area is pi c^2 / 6 whatever the shape of the curve. This is added.

    Parameters
    ----------
    paths
        The points of every path in order, of shape (total_paths, total_points, 2). Points which are NaN are skipped.
        The area of a path with no finite points is zero.
    delta
        The length of the steps between the points.
    """
    import jax
    import jax.numpy as jnp

    is_valid = jnp.isfinite(paths).all(axis=-1)

    # Every NaN point is replaced by the last valid point before it (or by the first valid point of the path), which
    # adds segments of zero length.
    index = jnp.where(is_valid, jnp.arange(paths.shape[1]), -1)
    index = jax.lax.cummax(index, axis=1)
    index = jnp.where(index < 0, jnp.argmax(is_valid, axis=1)[:, None], index)

    points = jnp.take_along_axis(paths, index[..., None], axis=1)
    points = jnp.where(is_valid.any(axis=1)[:, None, None], points, 0.0)

    y, x = points[..., 0], points[..., 1]
    y_next, x_next = jnp.roll(y, -1, axis=1), jnp.roll(x, -1, axis=1)

    area = 0.5 * jnp.abs(jnp.sum(x * y_next - x_next * y, axis=1))

    return jnp.where(area > 0.0, area + jnp.pi * delta**2 / 6.0, area)


def _potential_of_deflections_from(mass_obj):
    """
    Returns the ``potential_2d_from`` whose gradient is the ``deflections_yx_2d_from`` of a mass object, or ``None`` if
    it has none.

    The potential of a PyAutoLens ``Tracer`` is the sum over all of its planes, but its deflections are ray-traced to
    the last plane. For two planes these are the deflections of the first plane. For more planes they are not the
    gradient of a potential.
    """
    planes = getattr(mass_obj, "planes", None)

    if planes is not None and len(planes) > 2:
        return None

    if planes is not None and len(planes) == 2:
        mass_obj = planes[0]

    return getattr(mass_obj, "potential_2d_from", None)


class LensCalc:
    """
    Computes lensing quantities from a deflection-angle callable and an optional potential callable.

    The deflection callable is used to compute the Hessian, Jacobian, convergence, shear,
    magnification, critical curves, caustics, and Einstein radius/mass.  If a potential
    callable is also supplied, ``fermat_potential_from`` is available as well.

    Parameters
    ----------
    deflections_yx_2d_from
        A callable with signature ``(grid, xp=np, **kwargs)`` that returns the 2D deflection
        angles on the given grid.  Typically a bound method of a ``MassProfile``, ``Galaxy``,
        or ``Galaxies`` instance.
    potential_2d_from
        Optional callable with signature ``(grid, xp=np, **kwargs)`` that returns the 2D
        lensing potential on the given grid.  Required only for ``fermat_potential_from``.
    """

    def __init__(self, deflections_yx_2d_from, potential_2d_from=None):
        self.deflections_yx_2d_from = deflections_yx_2d_from
        self.potential_2d_from = potential_2d_from
        # Maps (kind, pixel_scales, tol, max_newton) -> (f, ZeroSolver). Lets
        # repeat zero_contour calls reuse JAX's compile cache, since that
        # cache is keyed on callable identity.
        self._zero_contour_cache: dict = {}
        # The last NumPy Hessian computed on an evaluation grid, stored as
        # (key, grid values, hessian); see ``_eigen_value_hessian_from``.
        self._evaluation_grid_hessian: Optional[tuple] = None

    @classmethod
    def from_mass_obj(cls, mass_obj):
        """Construct from any object that has a ``deflections_yx_2d_from`` method.

        If the object also exposes ``potential_2d_from``, it is captured so that
        ``fermat_potential_from`` is available on the returned instance. A PyAutoLens
        ``Tracer`` with more than two planes has no such potential (see ``from_tracer``).
        """
        return cls(
            deflections_yx_2d_from=mass_obj.deflections_yx_2d_from,
            potential_2d_from=_potential_of_deflections_from(mass_obj),
        )

    @classmethod
    def from_tracer(
        cls, tracer, use_multi_plane: bool = True, plane_i: int = 0, plane_j: int = -1
    ):
        """
        Construct from a PyAutoLens ``Tracer`` object.

        The ``Tracer`` type is deliberately left unannotated: ``autogalaxy`` does not
        depend on ``autolens``, so no import of ``Tracer`` is performed here.  Callers
        (which live inside ``autolens``) are responsible for passing the correct object.

        ``fermat_potential_from`` is only available if the deflections are those of one lens plane, so
        for a tracer with two planes which are ``plane_i`` and ``plane_j``. The mass of the source plane
        is not included. With more planes the deflections are not the gradient of a potential, and the time
        delays are given by ``Tracer.time_delays_from``.

        Parameters
        ----------
        tracer
            A PyAutoLens ``Tracer`` instance.  Must expose ``deflections_yx_2d_from``
            and, when ``use_multi_plane=True``, ``deflections_between_planes_from``.
        use_multi_plane
            If ``True`` the stored callable is
            ``tracer.deflections_between_planes_from`` with ``plane_i`` and ``plane_j``
            bound via ``functools.partial``, matching the multi-plane ray-tracing path.
            If ``False`` the stored callable is ``tracer.deflections_yx_2d_from``,
            i.e. the standard two-plane path.
        plane_i
            Index of the first plane used by ``deflections_between_planes_from``.
            Ignored when ``use_multi_plane=False``.  Defaults to ``0`` (image plane).
        plane_j
            Index of the second plane used by ``deflections_between_planes_from``.
            Ignored when ``use_multi_plane=False``.  Defaults to ``-1`` (source plane).
        """
        potential_2d_from = _potential_of_deflections_from(tracer)

        if use_multi_plane:
            from functools import partial

            # Light is only deflected on its way from the first to the second plane.
            if (plane_i, plane_j) not in ((0, 1), (0, -1)) or len(tracer.planes) < 2:
                potential_2d_from = None

            return cls(
                deflections_yx_2d_from=partial(
                    tracer.deflections_between_planes_from,
                    plane_i=plane_i,
                    plane_j=plane_j,
                ),
                potential_2d_from=potential_2d_from,
            )
        return cls(
            deflections_yx_2d_from=tracer.deflections_yx_2d_from,
            potential_2d_from=potential_2d_from,
        )

    def time_delay_geometry_term_from(self, grid, xp=np) -> aa.Array2D:
        r"""
        Returns the geometric time delay term of the Fermat potential for a given grid of image-plane positions.

        This term is given by:

        .. math::
            \[\tau_{\text{geom}}(\boldsymbol{\theta}) = \frac{1}{2} |\boldsymbol{\theta} - \boldsymbol{\beta}|^2\]

        where:
        - \( \boldsymbol{\theta} \) is the image-plane coordinate,
        - \( \boldsymbol{\beta} = \boldsymbol{\theta} - \boldsymbol{\alpha}(\boldsymbol{\theta}) \) is the source-plane coordinate,
        - \( \boldsymbol{\alpha} \) is the deflection angle at each image-plane coordinate.

        This is the geometric term of one lens plane. With more, the light does not go straight from
        \( \boldsymbol{\theta} \) to \( \boldsymbol{\beta} \) and every plane has a term of its own, which
        PyAutoLens sums in `Tracer.time_delays_from`.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and time delay geometric term are computed
            on.

        Returns
        -------
        The geometric time delay term at each grid position.
        """
        deflections = self.deflections_yx_2d_from(grid=grid, xp=xp)

        src_y = grid[:, 0] - deflections[:, 0]
        src_x = grid[:, 1] - deflections[:, 1]

        delay = 0.5 * ((grid[:, 0] - src_y) ** 2 + (grid[:, 1] - src_x) ** 2)

        if isinstance(grid, aa.Grid2DIrregular):
            return aa.ArrayIrregular(values=delay)
        return aa.Array2D(values=delay, mask=grid.mask)

    def fermat_potential_from(self, grid, xp=np) -> aa.Array2D:
        """
        Returns the Fermat potential for a given grid of image-plane positions.

        This is the sum of the geometric time delay term and the gravitational (Shapiro) delay
        term (i.e. the lensing potential), and is given by:

        .. math::
            \\phi(\\boldsymbol{\\theta}) = \\frac{1}{2} |\\boldsymbol{\\theta} - \\boldsymbol{\\beta}|^2
            - \\psi(\\boldsymbol{\\theta})

        Requires that ``potential_2d_from`` was supplied at construction (e.g. via
        ``LensCalc.from_mass_obj`` or ``LensCalc.from_tracer``).

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the Fermat potential is computed on.
        xp
            The array module (``numpy`` or ``jax.numpy``).
        """
        if self.potential_2d_from is None:
            raise ValueError(
                "fermat_potential_from requires a potential_2d_from callable. "
                "Construct LensCalc with potential_2d_from, or use from_mass_obj / from_tracer. "
                "The deflections between the planes of a tracer only have such a potential if it has two planes and "
                "these are the first and the last. For more planes use Tracer.time_delays_from."
            )
        time_delay = self.time_delay_geometry_term_from(grid=grid, xp=xp)
        potential = self.potential_2d_from(grid=grid, xp=xp)
        fermat_potential = time_delay - potential
        if isinstance(grid, aa.Grid2DIrregular):
            return aa.ArrayIrregular(values=fermat_potential)
        return aa.Array2D(values=fermat_potential, mask=grid.mask)

    def tangential_eigen_value_from(self, grid, xp=np) -> aa.Array2D:
        """
        Returns the tangential eigen values of lensing jacobian, which are given by the expression:

        `tangential_eigen_value = 1 - convergence - sqrt(shear^2 - rotation^2)`   (see `eigen_value_from`)

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and tangential eigen values are computed
            on.
        xp
            The array module (``numpy`` or ``jax.numpy``). Passed through to ``hessian_from``. When ``xp`` is not
            ``numpy`` the result is a raw array rather than an ``aa.Array2D`` wrapper.
        """
        return self._eigen_value_2d_from(grid=grid, sign=-1.0, xp=xp)

    def radial_eigen_value_from(self, grid, xp=np) -> aa.Array2D:
        """
        Returns the radial eigen values of lensing jacobian, which are given by the expression:

        `radial_eigen_value = 1 - convergence + sqrt(shear^2 - rotation^2)`   (see `eigen_value_from`)

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and radial eigen values are computed on.
        xp
            The array module (``numpy`` or ``jax.numpy``). Passed through to ``hessian_from``. When ``xp`` is not
            ``numpy`` the result is a raw array rather than an ``aa.Array2D`` wrapper.
        """
        return self._eigen_value_2d_from(grid=grid, sign=1.0, xp=xp)

    def _eigen_value_2d_from(self, grid, sign, xp=np):
        if xp is np:
            hessian = self._eigen_value_hessian_from(grid=grid)
            return aa.Array2D(
                values=eigen_value_from(*hessian, sign=sign), mask=grid.mask
            )

        return eigen_value_from(*self.hessian_from(grid=grid, xp=xp), sign=sign, xp=xp)

    def _eigen_value_hessian_from(self, grid) -> Tuple:
        """
        Returns the NumPy Hessian used by the eigen values, reusing it on a repeated evaluation grid.

        A critical-curve figure asks for the tangential curve, the radial-curve area, the radial curve and
        both caustics. Each goes through the ``evaluation_grid`` decorator, which builds a new (but equal)
        grid every call, and each needs the same Hessian. On a cluster-scale lens that Hessian is a
        10^6-point adaptive finite-difference calculation taking minutes, so this instance keeps the last one
        computed on an evaluation grid and returns it when the next evaluation grid has the same shape,
        pixel scales, origin and coordinate values.

        Only grids flagged ``is_evaluation_grid`` are cached, so every other call goes straight to
        ``hessian_from``. The JAX path never comes here. The cache is per ``LensCalc`` instance; as the
        instance captures the mass object's deflection callable, build a new ``LensCalc`` if the mass
        object's parameters change.

        The cached arrays are returned as they are, so callers must not modify them in place.
        """
        if not getattr(grid, "is_evaluation_grid", False):
            return self.hessian_from(grid=grid, xp=np)

        key = (
            tuple(grid.shape_native),
            tuple(grid.pixel_scales),
            tuple(grid.origin),
        )
        values = np.asarray(grid.array)

        if self._evaluation_grid_hessian is not None:
            cached_key, cached_values, cached_hessian = self._evaluation_grid_hessian
            if cached_key == key and np.array_equal(cached_values, values):
                return cached_hessian

        hessian = self.hessian_from(grid=grid, xp=np)
        self._evaluation_grid_hessian = (key, values.copy(), hessian)
        return hessian

    def magnification_2d_from(self, grid, xp=np) -> aa.Array2D:
        """
        Returns the 2D magnification map of lensing object, which is computed as the inverse of the determinant of the
        lensing Jacobian, expressed via the Hessian components.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and magnification map are computed on.
        xp
            The array module (``numpy`` or ``jax.numpy``). Passed through to ``hessian_from``. When ``xp`` is
            not ``numpy`` the result is a raw array rather than an ``aa.Array2D`` wrapper.
        """
        hessian_yy, hessian_xy, hessian_yx, hessian_xx = self.hessian_from(
            grid=grid, xp=xp
        )

        det_A = (1 - hessian_xx) * (1 - hessian_yy) - hessian_xy * hessian_yx

        if xp is np:
            return aa.Array2D(values=1 / det_A, mask=grid.mask)
        return 1 / det_A

    def deflections_yx_scalar(self, y, x, pixel_scales):
        """
        Returns the deflection angles at a single (y, x) arc-second coordinate as a JAX array of
        shape (2,), where index 0 is the y-deflection and index 1 is the x-deflection.

        This is an internal method used by the critical-curve root finders to enable JAX auto-differentiation via
        `jax.jacfwd`. The function must accept y and x as two separate scalar inputs (rather than
        a single combined array) so that JAX treats the function as R² -> R² and computes a proper
        2x2 Jacobian matrix.

        Parameters
        ----------
        y
            The y arc-second coordinate (scalar).
        x
            The x arc-second coordinate (scalar).
        pixel_scales
            The pixel scales used to construct the internal (1, 1) Mask2D.
        """
        import jax.numpy as jnp

        mask = aa.Mask2D.all_false(shape_native=(1, 1), pixel_scales=pixel_scales)
        grid = aa.Grid2D(
            values=jnp.stack((y.reshape(1), x.reshape(1)), axis=-1), mask=mask
        )
        return self.deflections_yx_2d_from(grid, xp=jnp).squeeze()

    def hessian_from(self, grid, xp=np) -> Tuple:
        """
        Returns the Hessian of the lensing object, where the Hessian is the second partial derivatives of the
        potential (see equation 55 https://inspirehep.net/literature/419263):

        `hessian_{i,j} = d^2 / dtheta_i dtheta_j`

        The Hessian is returned as a 4-entry tuple reflecting its structure as a 2x2 matrix:
        (hessian_yy, hessian_xy, hessian_yx, hessian_xx).

        Two computational paths are available, selected via the `xp` parameter:

        - **NumPy** (``xp=np``, default): 2-point central finite-difference approximation,
          Richardson-extrapolated at step sizes ``h`` and ``h/2`` and combined as
          ``(4 * H(h/2) - H(h)) / 3``. This cancels the leading ``O(h^2)`` truncation term,
          giving ``O(h^4)`` accuracy. JAX is not imported.

          The step is **adaptive per grid point**, and convergence is judged on the change
          between **successive** extrapolants: ``R_k`` from the pair ``(h_k, h_k/2)`` and
          ``R_{k+1}`` from ``(h_k/2, h_k/4)``, which costs one new finite-difference evaluation
          because the half-step evaluation is reused. A point stops refining on either of two
          rules:

          1. **Tolerance** -- all four Hessian components satisfy
             ``|R_{k+1} - R_k| <= atol + rtol * |R_{k+1}|`` (defaults ``rtol=1e-7``,
             ``atol=1e-8``). ``R_{k+1}`` is returned.
          2. **Roundoff floor** -- the change has stopped shrinking (``|R_{k+1} - R_k|`` is
             larger, relatively, than ``|R_k - R_{k-1}|``) while already below
             ``roundoff_guard=1e-4`` relative. Halving further only feeds cancellation error, so
             ``R_k``, the estimate from before the growth, is returned. This is what keeps a
             configuration whose deflections are themselves evaluated numerically (a multi-plane
             trace, say, which can floor at ~3e-8 relative) from warning on every call.

          Neither rule warns. Points that reach ``max_halvings=20`` halvings while their change
          is still shrinking -- a genuine singularity, e.g. a grid point exactly on an isothermal
          centre, whose relative change never falls below the guard -- keep their final
          extrapolant and trigger a single ``UserWarning`` reporting how many points did not
          converge. Nothing is ever silently returned as converged, and no exception is raised.

          A smooth field settles after three finite-difference evaluations; only points near
          compact structure, where a fixed 0.01" step is far too coarse, iterate further.

        - **JAX** (``xp=jnp``): exact forward-mode derivatives of ``deflections_yx_2d_from``, evaluated
          on the whole grid at once (see ``_hessian_via_jax``).

        Both paths support uniform ``Grid2D`` and irregular ``Grid2DIrregular`` grids.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the Hessian is computed on.
        xp
            The array module (``numpy`` or ``jax.numpy``). Controls which computational path is
            used and the type of the returned arrays.

        Results computed from concrete inputs are kept in a small content-keyed cache (``_HessianCache``), so a
        repeat call for the same mass object content, ``LensCalc`` configuration, grid and ``xp`` -- even through
        a different ``LensCalc`` or a separately built but equal mass object -- returns the same values without
        recomputing them. Under ``jax.jit`` / ``grad`` / ``vmap`` (any JAX tracer in the inputs or outputs) the
        cache is bypassed entirely. NumPy results are returned as fresh copies, so callers may modify them.
        """
        key = self._hessian_cache_key(grid=grid, xp=xp)

        if key is not None:
            cached = _hessian_cache.get(key)
            if cached is not None:
                return self._hessian_cache_output(cached, xp=xp)

        if xp is np:
            hessian = self._hessian_via_richardson(grid=grid)
        else:
            hessian = self._hessian_via_jax(grid=grid, xp=xp)

        if key is not None and not any(_is_jax_tracer(component) for component in hessian):
            stored = tuple(
                np.array(component, copy=True) if xp is np else component
                for component in hessian
            )
            _hessian_cache.put(key, stored)
            return self._hessian_cache_output(stored, xp=xp)

        return hessian

    @staticmethod
    def _hessian_cache_output(hessian: Tuple, xp) -> Tuple:
        """Return a cached Hessian: NumPy components as copies (callers may modify them), JAX arrays as they are."""
        if xp is np:
            return tuple(np.array(component, copy=True) for component in hessian)
        return hessian

    def _hessian_cache_key(self, grid, xp) -> Optional[tuple]:
        """
        The content key of a ``hessian_from`` call, or ``None`` if the call must not be cached.

        The key holds the ``LensCalc`` class, the content of the deflection callable (the class and every
        parameter of the mass object it is bound to -- each mass-profile parameter, galaxy redshift, the
        cosmology and the plane structure of a tracer -- plus the bound ``plane_i`` / ``plane_j`` of a multi-plane
        ``LensCalc``), the grid (class, coordinate values, pixel scales, shape and origin) and ``xp``. ``None`` is
        returned when any of these holds a JAX tracer, or anything that cannot be keyed exactly.
        """
        values = grid.array if hasattr(grid, "array") else grid

        if _is_jax_tracer(values) or _is_jax_tracer(grid):
            return None

        try:
            grid_key = (
                type(grid).__module__,
                type(grid).__qualname__,
                _content_fingerprint(np.asarray(values)),
                _content_fingerprint(self._grid_attribute(grid, "pixel_scales")),
                _content_fingerprint(self._grid_attribute(grid, "shape_native")),
                _content_fingerprint(self._grid_attribute(grid, "origin")),
            )
            return (
                type(self).__module__,
                type(self).__qualname__,
                _callable_fingerprint(self.deflections_yx_2d_from),
                grid_key,
                getattr(xp, "__name__", repr(xp)),
            )
        except _Unfingerprintable:
            return None

    @staticmethod
    def _grid_attribute(grid, name):
        try:
            value = getattr(grid, name, None)
        except Exception:
            return None
        if value is None:
            return None
        return tuple(value) if isinstance(value, (list, tuple)) else value

    def _hessian_via_richardson(
        self,
        grid,
        buffer: float = 0.01,
        rtol: float = 1.0e-7,
        atol: float = 1.0e-8,
        max_halvings: int = 20,
        roundoff_guard: float = 1.0e-4,
    ) -> Tuple:
        """
        Returns the Hessian via Richardson-extrapolated central finite differences with a step
        size that adapts, per grid point, to the scale the deflection field actually varies on.

        A finite-difference pair ``H(h)``, ``H(h/2)`` gives the extrapolant
        ``R = (4 H(h/2) - H(h)) / 3``, which cancels the leading ``O(h^2)`` truncation term. The
        fixed-step implementation returned the first such ``R`` whatever the field looked like.
        Here the step keeps halving and each point stops on one of two rules, neither of which
        warns:

        1. **Tolerance.** ``R_k`` from ``(h_k, h_k/2)`` and ``R_{k+1}`` from ``(h_k/2, h_k/4)``
           agree on all four components: ``|R_{k+1} - R_k| <= atol + rtol * |R_{k+1}|``.
           ``R_{k+1}`` is kept.
        2. **Roundoff floor.** The relative change grew instead of shrinking, while already
           below ``roundoff_guard``. Finite differences fall as ``O(h^2)`` only until
           cancellation in ``(f(x+h) - f(x-h))`` takes over, after which halving makes the answer
           *worse*; the turning point is the best the arithmetic can do. ``R_k``, the estimate
           from before the growth, is kept.

        Because the half-step evaluation is reused as the next full-step one, each halving costs a
        single finite-difference evaluation, and only on the shrinking active subset.

        Judging on the extrapolants rather than on a pair's own error estimate
        ``|H(h/2) - H(h)| / 3`` matters: that estimate bounds the error of ``H(h/2)``, which is
        ``O(h^2)``, not of ``R``, which is ``O(h^4)``, so it declares non-convergence orders of
        magnitude past the point where the returned value has stopped moving.

        Rule 2 is guarded by ``roundoff_guard`` so that it cannot silence a genuine singularity:
        a grid point sitting exactly on an isothermal centre has a relative change that stays at
        ~0.5 forever, never entering the guard band, so it runs to ``max_halvings``, keeps its
        last extrapolant and raises a single ``UserWarning``. It is never silently accepted, and
        no exception is raised (a raise here would kill an otherwise-converged model fit).

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the Hessian is computed on.
        buffer
            The initial finite-difference step size in arc-seconds.
        rtol
            The relative tolerance the change between successive extrapolants must meet.
        atol
            The absolute tolerance the change between successive extrapolants must meet.
        max_halvings
            The maximum number of times the step is halved before points that are still refining
            are warned about and their last value kept.
        roundoff_guard
            The relative change below which a growing change is read as the roundoff floor rather
            than as a field the step has not resolved yet.
        """
        grid_values = grid.array if hasattr(grid, "array") else grid
        grid_values = np.array(grid_values, dtype=np.float64, copy=True)

        hessian_full = np.stack(
            self._hessian_via_finite_difference(grid=grid, buffer=buffer)
        ).astype(np.float64)
        hessian_half = np.stack(
            self._hessian_via_finite_difference(grid=grid, buffer=buffer / 2.0)
        ).astype(np.float64)

        richardson = (4.0 * hessian_half - hessian_full) / 3.0

        total = richardson.shape[1]
        relative_change = np.full(total, np.inf)
        refining = np.ones(total, dtype=bool)

        step = buffer
        halvings = 0

        while np.any(refining) and halvings < max_halvings:
            halvings += 1
            step /= 2.0

            index = np.flatnonzero(refining)

            grid_subset = aa.Grid2DIrregular(values=grid_values[index])

            full_subset = hessian_half[:, index]
            half_subset = np.stack(
                self._hessian_via_finite_difference(grid=grid_subset, buffer=step / 2.0)
            ).astype(np.float64)

            richardson_subset = (4.0 * half_subset - full_subset) / 3.0

            change = np.abs(richardson_subset - richardson[:, index])

            within_tolerance = np.all(
                change <= atol + rtol * np.abs(richardson_subset), axis=0
            )

            denominator = np.where(
                np.abs(richardson_subset) > 0.0, np.abs(richardson_subset), 1.0
            )
            change_relative = np.max(change / denominator, axis=0)

            at_roundoff_floor = (change_relative > relative_change[index]) & (
                relative_change[index] <= roundoff_guard
            )

            # Points at the roundoff floor keep R_k, the extrapolant from before the change
            # started growing, so their columns are left untouched; every other point adopts
            # the new extrapolant and the half-step evaluation that will seed its next pair.
            adopted = index[~at_roundoff_floor]

            richardson[:, adopted] = richardson_subset[:, ~at_roundoff_floor]
            hessian_half[:, adopted] = half_subset[:, ~at_roundoff_floor]
            relative_change[adopted] = change_relative[~at_roundoff_floor]

            refining = np.zeros(total, dtype=bool)
            refining[index] = ~(within_tolerance | at_roundoff_floor)

        if np.any(refining):
            number = int(np.count_nonzero(refining))
            largest = float(np.max(relative_change[refining]))
            warnings.warn(
                f"LensCalc Hessian: {number} of {total} points did not converge after "
                f"{max_halvings} halvings (largest relative error estimate "
                f"{largest:.2e}); values kept.",
                UserWarning,
            )

        return richardson[0], richardson[1], richardson[2], richardson[3]

    def _hessian_via_jax(self, grid, xp) -> Tuple:
        """
        The Hessian by forward-mode automatic differentiation of the deflection angles of the whole grid.

        The deflection angle at a coordinate depends on that coordinate alone, so differentiating every deflection
        with respect to all the y coordinates moving together gives each coordinate's own derivative, and the x
        coordinates likewise. The deflections are linearized once and that is applied to the two directions, so
        whatever they share is evaluated once.
        """
        import jax
        import jax.numpy as jnp

        y = jnp.array(grid[:, 0])
        x = jnp.array(grid[:, 1])

        def deflections_from(y, x):
            deflections = self.deflections_yx_2d_from(
                aa.Grid2DIrregular(values=jnp.stack((y, x), axis=-1), xp=jnp), xp=jnp
            )
            deflections = getattr(deflections, "array", deflections)
            return deflections[:, 0], deflections[:, 1]

        _, derivative_along = jax.linearize(deflections_from, y, x)

        ones, zeros = jnp.ones_like(y), jnp.zeros_like(y)

        hessian_yy, hessian_xy = derivative_along(ones, zeros)
        hessian_yx, hessian_xx = derivative_along(zeros, ones)

        return hessian_yy, hessian_xy, hessian_yx, hessian_xx

    def _hessian_via_finite_difference(self, grid, buffer: float = 0.01) -> Tuple:
        grid_values = grid.array if hasattr(grid, "array") else grid
        g0 = np.array(grid_values[:, 0], dtype=np.float64, copy=True)
        g1 = np.array(grid_values[:, 1], dtype=np.float64, copy=True)

        grid_shift_y_up = aa.Grid2DIrregular(
            values=np.stack([g0 + buffer, g1], axis=1)
        )
        grid_shift_y_down = aa.Grid2DIrregular(
            values=np.stack([g0 - buffer, g1], axis=1)
        )
        grid_shift_x_left = aa.Grid2DIrregular(
            values=np.stack([g0, g1 - buffer], axis=1)
        )
        grid_shift_x_right = aa.Grid2DIrregular(
            values=np.stack([g0, g1 + buffer], axis=1)
        )

        deflections_up = self.deflections_yx_2d_from(grid=grid_shift_y_up)
        deflections_down = self.deflections_yx_2d_from(grid=grid_shift_y_down)
        deflections_left = self.deflections_yx_2d_from(grid=grid_shift_x_left)
        deflections_right = self.deflections_yx_2d_from(grid=grid_shift_x_right)

        hessian_yy = 0.5 * (deflections_up[:, 0] - deflections_down[:, 0]) / buffer
        hessian_xy = 0.5 * (deflections_up[:, 1] - deflections_down[:, 1]) / buffer
        hessian_yx = 0.5 * (deflections_right[:, 0] - deflections_left[:, 0]) / buffer
        hessian_xx = 0.5 * (deflections_right[:, 1] - deflections_left[:, 1]) / buffer

        return hessian_yy, hessian_xy, hessian_yx, hessian_xx

    def jacobian_from(self, grid, xp=np) -> List:
        """
        Returns the lensing Jacobian of the lensing object as a 2x2 list of lists.

        The Jacobian is the matrix `A = I - H`, where `H` is the Hessian matrix of the
        deflection angles:

        ``A = [[1 - hessian_xx, -hessian_xy], [-hessian_yx, 1 - hessian_yy]]``

        It is computed from `hessian_from`, so it supports both uniform and irregular
        grids and accepts the same `xp` parameter for JAX acceleration.

        **Row/column convention**: the returned 2x2 list is in **(x, y)** row/column order
        (``a11``/``a22`` above are the xx/yy components), *not* the (y, x) order used by
        every position/grid array elsewhere in this project (e.g. ``grid[:, 0]`` is y).
        Callers that only use the scalar determinant (e.g. ``magnification_2d_via_hessian_from``)
        are unaffected, since ``det`` is invariant under a simultaneous row/column swap. Callers
        that use the individual components as a matrix alongside (y, x)-ordered vectors (e.g. a
        precision/covariance transform) must re-index first: `A_yx = [[a22, a21], [a12, a11]]`.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the Jacobian is computed on.
        xp
            The array module (``numpy`` or ``jax.numpy``). Passed through to
            ``hessian_from``.
        """
        hessian_yy, hessian_xy, hessian_yx, hessian_xx = self.hessian_from(
            grid=grid, xp=xp
        )

        a11 = 1 - hessian_xx
        a12 = -hessian_xy
        a21 = -hessian_yx
        a22 = 1 - hessian_yy

        return [[a11, a12], [a21, a22]]

    def convergence_2d_via_hessian_from(self, grid, xp=np) -> aa.ArrayIrregular:
        """
        Returns the convergence of the lensing object, which is computed from the 2D deflection angle map via the
        Hessian using the expression (see equation 56 https://inspirehep.net/literature/419263):

        `convergence = 0.5 * (hessian_{0,0} + hessian_{1,1}) = 0.5 * (hessian_xx + hessian_yy)`

        By going via the Hessian, the convergence can be calculated at any (y,x) coordinate therefore using either a
        2D uniform or irregular grid.

        This calculation of the convergence is independent of analytic calculations defined within `MassProfile` objects
        and can therefore be used as a cross-check.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and Hessian are computed on.
        xp
            The array module to use for the computation (e.g. `numpy` or `jax.numpy`). Passed through to
            `hessian_from`. When `xp` is not `numpy` (e.g. inside a `jax.jit` trace) the result is returned
            as a raw array rather than an `aa.ArrayIrregular` wrapper.
        """
        hessian_yy, hessian_xy, hessian_yx, hessian_xx = self.hessian_from(
            grid=grid, xp=xp
        )

        convergence = 0.5 * (hessian_yy + hessian_xx)

        if xp is np:
            return aa.ArrayIrregular(values=convergence)
        return convergence

    def shear_yx_2d_via_hessian_from(self, grid, xp=np) -> ShearYX2DIrregular:
        r"""
        Returns the 2D weak-lensing shear vector field of the lensing object, computed from the deflection-angle
        Hessian (see equation 57 of https://inspirehep.net/literature/419263):

        .. math::

            \gamma_1 = \tfrac{1}{2} (\partial^2 \psi / \partial x^2 - \partial^2 \psi / \partial y^2)
                     = 0.5 \, (H_{xx} - H_{yy})

            \gamma_2 = \partial^2 \psi / \partial x \partial y
                     = 0.5 \, (H_{xy} + H_{yx})

        where :math:`\psi(\theta)` is the lensing potential and :math:`H_{ij}` are its second partial derivatives,
        i.e. the components of the Hessian returned by ``hessian_from``.  The two components together encode the
        full distortion tensor of a background source: :math:`\gamma_1` is the stretch along the x/y axes and
        :math:`\gamma_2` is the stretch along the diagonals.

        Because the Hessian is computed numerically (Richardson-extrapolated finite differences in NumPy, or
        forward-mode derivatives in JAX), this routine works for **any** ``MassProfile``, ``Galaxy``, ``Galaxies`` or
        ``Tracer`` that exposes ``deflections_yx_2d_from`` — no per-profile analytic formula is required.  It can
        therefore be used as a numerical cross-check of analytic shear methods such as
        ``Isothermal.shear_yx_2d_from`` (see ``test_isothermal.py``).  It also accepts both uniform ``Grid2D`` and
        irregular ``Grid2DIrregular`` grids, which makes it the natural choice for simulating a weak-lensing
        shear field on either a regular pixel grid or at the discrete positions of background source galaxies.

        Convention
        ----------
        The result is returned as a ``ShearYX2DIrregular`` data structure of shape ``[total_shear_vectors, 2]``,
        where:

        - ``[:, 0]`` are the :math:`\gamma_2` values
        - ``[:, 1]`` are the :math:`\gamma_1` values

        Note therefore that the FIRST column is :math:`\gamma_2` and the SECOND column is :math:`\gamma_1`.  This
        ordering matches the ``[y, x]`` ordering used elsewhere in the project for vector fields, since
        :math:`\gamma_2` plays the role of the "y" component and :math:`\gamma_1` the "x" component when the shear
        field is treated as a 2D pseudo-vector.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and Hessian are computed on.
        xp
            The array module to use for the computation (e.g. ``numpy`` or ``jax.numpy``).  Passed through to
            ``hessian_from``.  When ``xp`` is not ``numpy`` (e.g. inside a ``jax.jit`` trace) the result is
            returned as a raw array of shape ``(N, 2)`` rather than a ``ShearYX2DIrregular`` wrapper, because
            ``ShearYX2DIrregular`` is not a registered JAX pytree.
        """

        hessian_yy, hessian_xy, hessian_yx, hessian_xx = self.hessian_from(
            grid=grid, xp=xp
        )

        gamma_1 = 0.5 * (hessian_xx - hessian_yy)
        gamma_2 = 0.5 * (hessian_xy + hessian_yx)

        shear_yx_2d = xp.stack([gamma_2, gamma_1], axis=-1)

        if xp is np:
            return ShearYX2DIrregular(values=shear_yx_2d, grid=grid)
        return shear_yx_2d

    def magnification_2d_via_hessian_from(self, grid, xp=np) -> aa.ArrayIrregular:
        """
        Returns the signed 2D magnification of the lensing object, which is computed from the 2D deflection angle
        map via the Hessian using the expressions (see equation 60 https://inspirehep.net/literature/419263):

        `magnification = 1.0 / det(A)`
        `det(A) = (1.0 - hessian_xx) * (1.0 - hessian_yy) - hessian_xy * hessian_yx`

        No absolute value is taken: the sign of the returned magnification is the image parity (positive for
        images at minima or maxima of the arrival-time surface, negative for saddle-point images). Take `abs()`
        for the unsigned magnification.

        By going via the Hessian, the magnification can be calculated at any (y,x) coordinate, therefore using either a
        2D uniform or irregular grid.

        This calculation of the magnification is independent of calculations using the Jacobian and can therefore be
        used as a cross-check.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and magnification map are computed on.
        """
        hessian_yy, hessian_xy, hessian_yx, hessian_xx = self.hessian_from(
            grid=grid, xp=xp
        )

        det_A = (1 - hessian_xx) * (1 - hessian_yy) - hessian_xy * hessian_yx

        if xp is np:
            return aa.ArrayIrregular(values=1.0 / det_A)
        return 1.0 / det_A

    def _sub_pixel_magnifications_from(self, mask: aa.Mask2D, sub_size: int):
        """
        The signed Hessian magnification at the centre of every sub-pixel of the mask's unmasked pixels, and the area
        of one sub-pixel, for the area magnification calculations below.
        """
        grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=sub_size)

        sub_pixel_centres = aa.Grid2DIrregular(
            values=np.asarray(grid.over_sampled.array)
        )

        magnifications = np.asarray(
            self.magnification_2d_via_hessian_from(grid=sub_pixel_centres)
        )

        # From the sub-pixels actually generated, not `sub_size`: the over-sampling can be capped (e.g. to 2
        # under PYAUTO_SMALL_DATASETS=1), and the areas must still sum to the unmasked pixels' area.
        sub_pixel_area = (
            mask.pixel_scales[0]
            * mask.pixel_scales[1]
            * grid.shape_slim
            / sub_pixel_centres.shape[0]
        )

        return magnifications, sub_pixel_area

    def source_plane_area_from(self, mask: aa.Mask2D, sub_size: int = 4) -> float:
        """
        Returns the area of the source-plane region that the unmasked pixels of an image-plane mask map from.

        Each small image-plane area `dA` maps from a source-plane area `dA / |mu|`, where `mu` is the local
        magnification. Splitting every unmasked pixel into `sub_size x sub_size` sub-pixels and summing their areas
        divided by the Hessian magnification at their centres gives the source-plane area (Eq. 7 of the LEGGOS II
        paper, arXiv:2606.20804):

        `A_src = sum_i A_pix,i / |mu_i|`

        For a mask that covers one lensed image of a source (e.g. an arc), this is the area of the part of the source
        that forms that image, which links the area magnification to the physical size of the source.

        A mask covering several images of the same source counts that source once per image; use
        `area_magnification_list_from` to split it into its images first.

        Parameters
        ----------
        mask
            The image-plane mask whose unmasked pixels define the region (e.g. one image of an arc).
        sub_size
            Each unmasked pixel is split into `sub_size x sub_size` sub-pixels, at whose centres the magnification is
            evaluated. Increase it until the result converges, which matters most for pixels close to a critical
            curve, where the magnification changes rapidly.
        """
        magnifications, sub_pixel_area = self._sub_pixel_magnifications_from(
            mask=mask, sub_size=sub_size
        )

        return float(np.sum(sub_pixel_area / np.abs(magnifications)))

    def area_magnification_from(self, mask: aa.Mask2D, sub_size: int = 4) -> float:
        """
        Returns the area magnification of the image-plane region defined by a mask: the area of the region divided by
        the area of the source-plane region it maps from (Eq. 6 of the LEGGOS II paper, arXiv:2606.20804):

        `mu_area = A_img / A_src`,  `A_src = sum_i A_pix,i / |mu_i|`

        This is the standard magnification of an arc in cluster lensing. It needs only the local magnification map
        (no source model and no forward ray-shooting of the source shape), and it is unsigned.

        The mask must cover ONE lensed image: for a mask spanning several images of the same source, `A_src` counts
        the source once per image and the ratio is not the magnification of any image. Use
        `area_magnification_list_from` to split such a mask into its images.

        Parameters
        ----------
        mask
            The image-plane mask whose unmasked pixels define the region (e.g. one image of an arc).
        sub_size
            Each unmasked pixel is split into `sub_size x sub_size` sub-pixels, at whose centres the magnification is
            evaluated (see `source_plane_area_from`).
        """
        magnifications, sub_pixel_area = self._sub_pixel_magnifications_from(
            mask=mask, sub_size=sub_size
        )

        image_plane_area = sub_pixel_area * magnifications.shape[0]
        source_plane_area = np.sum(sub_pixel_area / np.abs(magnifications))

        return float(image_plane_area / source_plane_area)

    def image_masks_from(self, mask: aa.Mask2D) -> List[aa.Mask2D]:
        """
        Splits the unmasked pixels of an image-plane mask into the separate lensed images they contain.

        Images of a source are separated by critical curves, across which the magnification changes sign (the image
        parity flips). Pixels are grouped by the sign of the Hessian magnification at their centres, and each group
        is split into connected regions (pixels sharing an edge). Each region is returned as its own mask, largest
        first.

        Two images of the same parity that touch, or one image cut by the mask edge into separate pieces, are not
        distinguished by this rule; check the returned masks for such cases.

        Parameters
        ----------
        mask
            The image-plane mask whose unmasked pixels contain one or more lensed images.
        """
        from scipy import ndimage

        grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=1)

        magnifications = np.asarray(
            self.magnification_2d_via_hessian_from(
                grid=aa.Grid2DIrregular(values=np.asarray(grid.array))
            )
        )

        unmasked = ~np.asarray(mask)
        parity = np.zeros(mask.shape_native)
        parity[unmasked] = np.sign(magnifications)

        image_masks = []

        for sign in (1.0, -1.0):
            labels, total = ndimage.label(parity == sign)

            for label in range(1, total + 1):
                image_masks.append(
                    aa.Mask2D(
                        mask=labels != label,
                        pixel_scales=mask.pixel_scales,
                        origin=mask.origin,
                    )
                )

        return sorted(
            image_masks,
            key=lambda image_mask: np.sum(~np.asarray(image_mask)),
            reverse=True,
        )

    def area_magnification_list_from(
        self, mask: aa.Mask2D, sub_size: int = 4
    ) -> List[float]:
        """
        Returns the area magnification of every lensed image in an image-plane mask, in the order of
        `image_masks_from` (largest image first).

        The mask is split into its images with `image_masks_from`, and `area_magnification_from` is computed for each.

        Parameters
        ----------
        mask
            The image-plane mask whose unmasked pixels contain one or more lensed images.
        sub_size
            Each unmasked pixel is split into `sub_size x sub_size` sub-pixels, at whose centres the magnification is
            evaluated (see `source_plane_area_from`).
        """
        return [
            self.area_magnification_from(mask=image_mask, sub_size=sub_size)
            for image_mask in self.image_masks_from(mask=mask)
        ]

    def source_plane_magnification_from(
        self,
        mask: aa.Mask2D,
        source_shape_native: Tuple[int, int] = (50, 50),
        source_extent: Optional[Tuple[float, float, float, float]] = None,
        sub_size: int = 16,
    ) -> aa.Array2D:
        """
        Returns the source-plane magnification on a uniform grid of square source-plane pixels.

        Every unmasked pixel of `mask` is split into `sub_size x sub_size` sub-pixels, which are traced to the source
        plane (the grid minus the deflection angles). The image-plane area landing in each square source-plane pixel,
        divided by that pixel's area, is its magnification: how much the lens magnifies that region of the source,
        summed over all of its images. It is the square-pixel counterpart of a pixelized source's
        `Mapper.mesh_magnification`.

        The map is a count of traced sub-pixels, so it is noisy where few land in a source pixel: a source pixel of
        magnification `mu` and side `s` receives about `mu * s**2 / (pixel_scale / sub_size)**2` of them. The
        defaults give a few hundred for `mu ~ 5` on a 0.1" image over a ~2.5" source-plane box.

        Only image-plane area inside `mask` is counted, so the mask should contain every image of the source region
        of interest; a source pixel whose images fall partly outside it is underestimated. Source pixels no image
        area lands in have a magnification of zero.

        Parameters
        ----------
        mask
            The image-plane mask whose unmasked area is traced to the source plane.
        source_shape_native
            The number of square source-plane pixels along (y, x). The pixels are square, so the shorter side of the
            extent is padded.
        source_extent
            The `[xmin, xmax, ymin, ymax]` of the source-plane grid. `None` uses the box containing the central 98%
            of the traced sub-pixels along each axis.
        sub_size
            The number of sub-pixels per image pixel along each axis.
        """
        image_grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=sub_size)
        sub_grid = np.asarray(image_grid.over_sampled.array)

        deflections = self.deflections_yx_2d_from(
            grid=aa.Grid2DIrregular(values=sub_grid)
        )
        traced = sub_grid - np.asarray(deflections)

        if source_extent is None:
            y_lo, y_hi = np.percentile(traced[:, 0], [1.0, 99.0])
            x_lo, x_hi = np.percentile(traced[:, 1], [1.0, 99.0])
        else:
            x_lo, x_hi, y_lo, y_hi = source_extent

        pixel_scale = max(
            (y_hi - y_lo) / source_shape_native[0],
            (x_hi - x_lo) / source_shape_native[1],
        )
        origin = (0.5 * (y_lo + y_hi), 0.5 * (x_lo + x_hi))
        half_y = 0.5 * pixel_scale * source_shape_native[0]
        half_x = 0.5 * pixel_scale * source_shape_native[1]

        sub_area = mask.pixel_scales[0] * mask.pixel_scales[1] / sub_size**2

        image_area, _, _ = np.histogram2d(
            traced[:, 0],
            traced[:, 1],
            bins=source_shape_native,
            range=[
                [origin[0] - half_y, origin[0] + half_y],
                [origin[1] - half_x, origin[1] + half_x],
            ],
            weights=np.full(traced.shape[0], sub_area),
        )

        # `histogram2d` puts the lowest y in its first row; an `Array2D` puts the highest y first.
        return aa.Array2D.no_mask(
            values=image_area[::-1, :] / pixel_scale**2,
            pixel_scales=float(pixel_scale),
            origin=origin,
        )

    def contour_list_from(self, grid, contour_array):
        grid_contour = aa.Grid2DContour(
            grid=grid,
            pixel_scales=grid.pixel_scales,
            shape_native=grid.shape_native,
            contour_array=contour_array.native,
        )

        return grid_contour.contour_list

    def _critical_curve_list_from(self, grid, sign) -> List[aa.Grid2DIrregular]:
        """
        Returns the critical curves of the regions of negative eigen value which are at least partly inside a grid and,
        if they reach its edge, at least partly inside the mask it was made from.

        The critical curves of such a region are only complete if the region is entirely inside the grid. If it reaches
        the edge of the grid (e.g. because a mask cuts through the critical curve) its contours are open arcs, or
        there are none at all, and their areas are meaningless. The calculation is then repeated on a grid of the same
        resolution which extends two and then four times as far.

        A region which reaches the edge without overlapping an unmasked pixel (e.g. of a neighbouring galaxy which is
        only in the corner of the square around a circular mask) is not part of the lens which is studied, and its
        curves are not returned. A region with any unmasked pixel is, however small the overlap.

        If the curves are still not complete, or the extended grid would exceed ``max_evaluation_grid_size``, a warning
        is given and the incomplete curves of the input grid are returned.

        Parameters
        ----------
        grid
            The uniform evaluation grid the eigen values are computed on.
        sign
            -1 for the tangential and +1 for the radial eigen value.
        """
        is_unmasked = getattr(grid, "is_unmasked", None)
        if is_unmasked is None:
            is_unmasked = np.ones(grid.shape_native, dtype=bool)

        curve_list, is_complete, is_of_interest = self._critical_curves_of_grid_from(
            grid=grid, sign=sign, is_unmasked=is_unmasked
        )

        if is_complete:
            return curve_list

        max_evaluation_grid_size = conf.instance["general"]["grid"][
            "max_evaluation_grid_size"
        ]

        for factor in (2, 4):
            # The same number of pixels is added to every side, so the pixels of the input grid are unchanged.
            padding = (factor - 1) * max(grid.shape_native) // 2 + 1
            shape_native = tuple(pixels + 2 * padding for pixels in grid.shape_native)

            if max(shape_native) > max_evaluation_grid_size:
                break

            extended_grid = aa.Grid2D.uniform(
                shape_native=shape_native,
                pixel_scales=grid.pixel_scales,
                origin=grid.origin,
                respect_small_datasets=False,
            )
            extended_grid.is_evaluation_grid = True

            extended_curve_list, is_complete, _ = self._critical_curves_of_grid_from(
                grid=extended_grid,
                sign=sign,
                is_of_interest=np.pad(is_of_interest, padding),
            )

            if is_complete:
                return extended_curve_list

        kind = "tangential" if sign < 0 else "radial"

        warnings.warn(
            f"The {kind} critical curves extend beyond the grid or mask they are computed on and could not be "
            f"completed, so they and their caustics are incomplete. Areas, Einstein radii and Einstein masses computed "
            f"from them are wrong. Use a larger grid or mask, or a coarser `pixel_scale`."
        )

        return curve_list

    def _critical_curves_of_grid_from(
        self, grid, sign, is_unmasked=None, is_of_interest=None
    ) -> Tuple[List[aa.Grid2DIrregular], bool, np.ndarray]:
        """
        Returns the zero contours of an eigen value on a grid which are critical curves (see
        ``is_critical_curve_from``), whether all of them are complete, and a 2D bool array of the pixels in the regions
        of negative eigen value which they belong to.

        They are complete if none of these regions reaches the edge of the grid.

        Parameters
        ----------
        grid
            The uniform evaluation grid the eigen values are computed on.
        sign
            -1 for the tangential and +1 for the radial eigen value.
        is_unmasked
            If input, the regions which are used are those which do not reach the edge of the grid and those which
            overlap a ``True`` pixel of this 2D array.
        is_of_interest
            If input instead, the regions which are used are only those which overlap a ``True`` pixel of this 2D array.
        """
        from scipy.ndimage import label, map_coordinates
        from skimage import measure

        if sign < 0:
            eigen_values = self.tangential_eigen_value_from(grid=grid)
        else:
            eigen_values = self.radial_eigen_value_from(grid=grid)

        vals = eigen_values.native

        if vals.min() > -1e-6:
            return [], True, np.zeros(vals.shape, dtype=bool)

        # Diagonal neighbours are connected, as they are for `find_contours`.
        labels, _ = label(vals.array < 0.0, structure=np.ones((3, 3)))

        labels_of_edge = np.unique(
            np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
        )

        if is_of_interest is None:
            labels_of_interest = np.union1d(
                np.setdiff1d(labels, labels_of_edge), labels[is_unmasked]
            )
        else:
            labels_of_interest = labels[is_of_interest]

        labels_of_interest = np.setdiff1d(labels_of_interest, 0)
        is_of_interest = np.isin(labels, labels_of_interest)

        is_complete = not np.any(np.isin(labels_of_interest, labels_of_edge))
        is_any_ignored = np.any((labels > 0) & ~is_of_interest)

        if vals.max() < 1e-6:
            return [], is_complete, is_of_interest

        curve_list = self.contour_list_from(grid=grid, contour_array=eigen_values)

        discriminant = aa.Array2D(
            values=eigen_value_discriminant_from(
                *self._eigen_value_hessian_from(grid=grid)
            ),
            mask=grid.mask,
        ).native.array

        is_any_complex = np.any(discriminant < 0.0)

        if not is_any_complex and not is_any_ignored:
            return curve_list, is_complete, is_of_interest

        def discriminant_from(pixels):
            return map_coordinates(discriminant, pixels.T, order=1, mode="nearest")

        def is_used(pixels):
            # Every point of a contour is on the line between a negative and a positive pixel, or on a pixel which is
            # exactly zero, which is in no region. All points are therefore checked.
            lower, upper = np.floor(pixels).astype(int), np.ceil(pixels).astype(int)
            return np.any(is_of_interest[tuple(lower.T)]) or np.any(
                is_of_interest[tuple(upper.T)]
            )

        # The contours of `curve_list`, in the same order, in pixel coordinates.
        pixels_list = measure.find_contours(np.array(vals.array), 0)

        curve_list = [
            curve
            for curve, pixels in zip(curve_list, pixels_list)
            if (not is_any_ignored or is_used(pixels))
            and (not is_any_complex or is_critical_curve_from(pixels, discriminant_from))
        ]

        return curve_list, is_complete, is_of_interest

    @evaluation_grid
    def tangential_critical_curve_list_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns all tangential critical curves of the lensing system, which are computed as follows:

        1) Compute the tangential eigen values for every coordinate on the input grid via the Jacobian.
        2) Find contours of all values in the tangential eigen values that are zero using a marching squares algorithm.
        3) Remove contours which are not critical curves, because the eigen values are complex there. These only occur
           for lenses with mass in more than one plane (see `is_critical_curve_from`).
        4) If a critical curve is cut by the edge of the grid, repeat this on a grid which extends further, so that the
           curve is complete. A warning is given if it cannot be completed (see `_critical_curve_list_from`).

        Due to the use of a marching squares algorithm that requires the zero values of the tangential eigen values to
        be computed, critical curves can only be calculated using the Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and tangential eigen values are computed
            on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            critical curve to be computed more accurately using a higher resolution grid.
        """
        return self._critical_curve_list_from(grid=grid, sign=-1)

    @evaluation_grid
    def radial_critical_curve_list_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns all radial critical curves of the lensing system, which are computed as follows:

        1) Compute the radial eigen values for every coordinate on the input grid via the Jacobian.
        2) Find contours of all values in the radial eigen values that are zero using a marching squares algorithm.
        3) Remove contours which are not critical curves, because the eigen values are complex there. These only occur
           for lenses with mass in more than one plane (see `is_critical_curve_from`).
        4) If a critical curve is cut by the edge of the grid, repeat this on a grid which extends further, so that the
           curve is complete. A warning is given if it cannot be completed (see `_critical_curve_list_from`).

        Due to the use of a marching squares algorithm that requires the zero values of the radial eigen values to
        be computed, this critical curves can only be calculated using the Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and radial eigen values are computed
            on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            critical curve to be computed more accurately using a higher resolution grid.
        """
        return self._critical_curve_list_from(grid=grid, sign=1)

    @evaluation_grid
    def tangential_caustic_list_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns all tangential caustics of the lensing system, which are computed as follows:

        1) Compute the tangential eigen values for every coordinate on the input grid via the Jacobian.
        2) Find contours of all values in the tangential eigen values that are zero using a marching squares algorithm.
        3) Compute the lensing system's deflection angles at the (y,x) coordinates of the tangential critical curve
           contours and ray-trace it to the source-plane, therefore forming the tangential caustics.

        Due to the use of a marching squares algorithm that requires the zero values of the tangential eigen values to
        be computed, caustics can only be calculated using the Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and tangential eigen values are computed
            on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            caustic to be computed more accurately using a higher resolution grid.
        """

        tangential_critical_curve_list = self.tangential_critical_curve_list_from(
            grid=grid, pixel_scale=pixel_scale
        )

        return self._caustic_list_from(
            critical_curve_list=tangential_critical_curve_list
        )

    @evaluation_grid
    def radial_caustic_list_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns all radial caustics of the lensing system, which are computed as follows:

        1) Compute the radial eigen values for every coordinate on the input grid via the Jacobian.
        2) Find contours of all values in the radial eigen values that are zero using a marching squares algorithm.
        3) Compute the lensing system's deflection angles at the (y,x) coordinates of the radial critical curve
           contours and ray-trace it to the source-plane, therefore forming the radial caustics.

        Due to the use of a marching squares algorithm that requires the zero values of the radial eigen values to
        be computed, this caustics can only be calculated using the Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles and radial eigen values are computed
            on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            caustic to be computed more accurately using a higher resolution grid.
        """

        radial_critical_curve_list = self.radial_critical_curve_list_from(
            grid=grid, pixel_scale=pixel_scale
        )

        return self._caustic_list_from(critical_curve_list=radial_critical_curve_list)

    def _caustic_list_from(
        self, critical_curve_list: List[aa.Grid2DIrregular]
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns the caustics of a list of critical curves, by ray-tracing each curve to the source plane.

        Each caustic is ``critical_curve - deflections(critical_curve)``. ``tangential_caustic_list_from`` and
        ``radial_caustic_list_from`` use it, and so does a plotter that already has the critical curves and
        should not find them again.

        Parameters
        ----------
        critical_curve_list
            The image-plane critical curves, as returned by ``tangential_critical_curve_list_from`` or
            ``radial_critical_curve_list_from``.
        """
        caustic_list = []

        for critical_curve in critical_curve_list:
            deflections_critical_curve = self.deflections_yx_2d_from(
                grid=critical_curve
            )

            caustic_list.append(critical_curve - deflections_critical_curve)

        return caustic_list

    @evaluation_grid
    def radial_critical_curve_area_list_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float]
    ) -> List[float]:
        """
        Returns the surface area within each radial critical curve as a list, the calculation of which is described in
        the function `radial_critical_curve_list_from()`.

        The area is computed via a line integral.

        Due to the use of a marching squares algorithm to estimate the critical curve, this function can only use the
        Jacobian and a uniform 2D grid.


        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles used to calculate the radial critical
            curve are computed on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            caustic to be computed more accurately using a higher resolution grid.
        """
        radial_critical_curve_list = self.radial_critical_curve_list_from(
            grid=grid, pixel_scale=pixel_scale
        )

        return self.area_within_curve_list_from(curve_list=radial_critical_curve_list)

    @evaluation_grid
    def tangential_critical_curve_area_list_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ) -> List[float]:
        """
        Returns the surface area within each tangential critical curve as a list, the calculation of which is
        described in the function `tangential_critical_curve_list_from()`.

        The area is computed via a line integral.

        Due to the use of a marching squares algorithm to estimate the critical curve, this function can only use the
        Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles used to calculate the tangential critical
            curve are computed on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            caustic to be computed more accurately using a higher resolution grid.
        """
        tangential_critical_curve_list = self.tangential_critical_curve_list_from(
            grid=grid, pixel_scale=pixel_scale
        )

        return self.area_within_curve_list_from(
            curve_list=tangential_critical_curve_list
        )

    def area_within_curve_list_from(
        self, curve_list: List[aa.Grid2DIrregular]
    ) -> List[float]:
        area_within_each_curve_list = []

        for curve in curve_list:
            x, y = curve[:, 0], curve[:, 1]
            area = np.abs(0.5 * np.sum(y[:-1] * np.diff(x) - x[:-1] * np.diff(y)))
            area_within_each_curve_list.append(area)

        return area_within_each_curve_list

    @evaluation_grid
    def einstein_radius_list_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ):
        """
        Returns a list of the Einstein radii corresponding to the area within each tangential critical curve.

        Each Einstein radius is defined as the radius of the circle which contains the same area as the area within
        each tangential critical curve.

        This definition is sometimes referred to as the "effective Einstein radius" in the literature and is commonly
        adopted in studies, for example the SLACS series of papers.

        The calculation of the tangential critical curves and their areas is described in the functions
         `tangential_critical_curve_list_from()` and `tangential_critical_curve_area_list_from()`.

        Due to the use of a marching squares algorithm to estimate the critical curve, this function can only use the
        Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles used to calculate the tangential critical
            curve are computed on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            caustic to be computed more accurately using a higher resolution grid.
        """
        try:
            area_list = self.tangential_critical_curve_area_list_from(
                grid=grid, pixel_scale=pixel_scale
            )
            return [np.sqrt(area / np.pi) for area in area_list]
        except TypeError:
            raise TypeError("The grid input was unable to estimate the Einstein Radius")

    @evaluation_grid
    def einstein_radius_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ):
        """
        Returns the Einstein radius corresponding to the area within the tangential critical curve.

        The Einstein radius is defined as the radius of the circle which contains the same area as the area within
        the tangential critical curve.

        This definition is sometimes referred to as the "effective Einstein radius" in the literature and is commonly
        adopted in studies, for example the SLACS series of papers.

        If there are multiple tangential critical curves (e.g. a group or merging cluster, or a satellite galaxy far
        from the main lens) this is the Einstein radius of the largest one. The function `einstein_radius_list_from()`
        returns the Einstein radius of every curve. If there is no tangential critical curve it is zero.

        Where two curves merge into one as the lens model changes, the largest area, and therefore this Einstein
        radius, jumps.

        A curve which is only partly inside the mask is completed, so it can be the largest one even if most of it is
        outside the mask. A warning is given if it is and there are other curves, because it may be that of a neighbour.

        The calculation of the tangential critical curves and their areas is described in the functions
         `tangential_critical_curve_list_from()` and `tangential_critical_curve_area_list_from()`.

        Due to the use of a marching squares algorithm to estimate the critical curve, this function can only use the
        Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles used to calculate the tangential
            critical curve are computed on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            caustic to be computed more accurately using a higher resolution grid.
        """

        einstein_radii_list = self.einstein_radius_list_from(grid=grid)

        if len(einstein_radii_list) > 1:
            curve_list = self.tangential_critical_curve_list_from(grid=grid)
            largest = np.array(curve_list[int(np.argmax(einstein_radii_list))])
            grid_values = np.array(grid.array)

            if np.any(largest.min(axis=0) < grid_values.min(axis=0) - 1.0e-6) or np.any(
                largest.max(axis=0) > grid_values.max(axis=0) + 1.0e-6
            ):
                warnings.warn(
                    "The Einstein radius is that of the largest tangential critical curve, which extends beyond the "
                    "grid or mask and may be that of a neighbouring galaxy. Use the `einstein_radius_list_from` "
                    "function for the Einstein radius of every curve."
                )

            logger.info(
                """
                There are multiple tangential critical curves, and the computed Einstein radius is that of the
                largest one. Use the `einstein_radius_list_from` function for the Einstein radius of every curve.
            """
            )

        return einstein_radius_of_curves_from(einstein_radii_list)

    @evaluation_grid
    def einstein_mass_angular_list_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ) -> List[float]:
        r"""
        Returns a list of the angular Einstein massses corresponding to the area within each tangential critical curve.

        The angular Einstein mass is defined as: `einstein_mass = pi * einstein_radius ** 2.0` where the Einstein
        radius is the radius of the circle which contains the same area as the area within the tangential critical
        curve.

        The Einstein mass is returned in units of arcsecond**2.0 and requires division by the lensing critical surface
        density \sigma_cr to be converted to physical units like solar masses (see `autogalaxy.util.cosmology_util`).

        This definition of Eisntein radius (and therefore mass) is sometimes referred to as the "effective Einstein
        radius" in the literature and is commonly adopted in studies, for example the SLACS series of papers.

        The calculation of the einstein radius is described in the function `einstein_radius_from()`.

        Due to the use of a marching squares algorithm to estimate the critical curve, this function can only use the
        Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles used to calculate the tangential critical
            curve are computed on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            caustic to be computed more accurately using a higher resolution grid.
        """
        einstein_radius_list = self.einstein_radius_list_from(
            grid=grid, pixel_scale=pixel_scale
        )
        return [np.pi * einstein_radius**2 for einstein_radius in einstein_radius_list]

    @evaluation_grid
    def einstein_mass_angular_from(
        self, grid, pixel_scale: Union[Tuple[float, float], float] = 0.05
    ) -> float:
        r"""
        Returns the angular Einstein mass corresponding to the area within the tangential critical curve.

        The angular Einstein mass is defined as: `einstein_mass = pi * einstein_radius ** 2.0` where the Einstein
        radius is the radius of the circle which contains the same area as the area within the tangential critical
        curve.

        The Einstein mass is returned in units of arcsecond**2.0 and requires division by the lensing critical surface
        density \sigma_cr to be converted to physical units like solar masses (see `autogalaxy.util.cosmology_util`).

        This definition of Eisntein radius (and therefore mass) is sometimes referred to as the "effective Einstein
        radius" in the literature and is commonly adopted in studies, for example the SLACS series of papers.

        The calculation of the einstein radius is described in the function `einstein_radius_from()`. As there, if there
        are multiple tangential critical curves this is the Einstein mass of the largest one, and it is zero if there
        are none.

        Due to the use of a marching squares algorithm to estimate the critical curve, this function can only use the
        Jacobian and a uniform 2D grid.

        Parameters
        ----------
        grid
            The 2D grid of (y,x) arc-second coordinates the deflection angles used to calculate the tangential critical
            curve are computed on.
        pixel_scale
            If input, the `evaluation_grid` decorator creates the 2D grid at this resolution, therefore enabling the
            caustic to be computed more accurately using a higher resolution grid.
        """
        einstein_radius = self.einstein_radius_from(grid=grid, pixel_scale=pixel_scale)

        return np.pi * einstein_radius**2

    # -------------------------------------------------------------------------
    # jax_zero_contour-based critical curves / caustics
    # -------------------------------------------------------------------------

    def _make_eigen_fn(self, kind: str, pixel_scales=(0.05, 0.05)):
        """Return a JAX scalar function ``f(pos) -> eigen_value``.

        ``pos`` has shape ``(2,)`` (y, x) — ``ZeroSolver.newton`` is vmapped
        over the init_guess rows, passing each row slice individually to
        ``jax.lax.custom_root(f, ...)``.

        The function is fully JAX-differentiable: ``ZeroSolver`` calls
        ``jacfwd``/``jacrev`` on it internally (Newton's method on the eigen
        value requires the second derivative of the deflections).

        Parameters
        ----------
        kind
            ``"tangential"`` or ``"radial"`` (see ``eigen_value_from``).
        pixel_scales
            Forwarded to ``deflections_yx_scalar`` for its internal
            single-pixel ``Mask2D``.
        """
        import jax
        import jax.numpy as jnp
        try:
            from jax.tree_util import Partial
        except ImportError:
            from functools import partial as Partial

        # Capture as local names so the closure holds no `self` reference.
        # ZeroSolver.zero_contour_finder is jit-compiled with `f` as a
        # non-static argument, so it must be a JAX pytree.  Wrapping in
        # Partial with no dynamic args gives a pytree whose treedef is the
        # closure itself and whose leaves list is empty.
        _deflections_yx_scalar = self.deflections_yx_scalar
        _pixel_scales = pixel_scales
        _sign = -1.0 if kind == "tangential" else 1.0

        def _f(pos):
            y, x = pos[0], pos[1]
            H = jnp.stack(
                jax.jacfwd(_deflections_yx_scalar, argnums=(0, 1))(
                    y, x, _pixel_scales
                )
            )
            return eigen_value_from(
                H[0, 0], H[0, 1], H[1, 0], H[1, 1], sign=_sign, xp=jnp
            )

        return Partial(_f)

    def _make_tangential_eigen_fn(self, pixel_scales=(0.05, 0.05)):
        """Return a JAX scalar function ``f(pos) -> tangential_eigen_value``."""
        return self._make_eigen_fn(kind="tangential", pixel_scales=pixel_scales)

    def _make_radial_eigen_fn(self, pixel_scales=(0.05, 0.05)):
        """Return a JAX scalar function ``f(pos) -> radial_eigen_value``."""
        return self._make_eigen_fn(kind="radial", pixel_scales=pixel_scales)

    def _init_guess_from_coarse_grid(
        self,
        kind: str = "tangential",
        grid_shape: Tuple[int, int] = (25, 25),
        grid_extent: float = 3.0,
    ):
        """Return a rough initial-guess array near the critical curve.

        Evaluates the eigen values on a very coarse uniform grid (default
        25 × 25 = 625 evaluations, versus ~250 000 for the production grid)
        and runs the existing marching-squares ``contour_list_from`` on it to
        find seed points — one per distinct curve segment.  The midpoint of
        each coarse segment is taken as the initial guess.

        Parameters
        ----------
        kind
            ``"tangential"`` or ``"radial"``.
        grid_shape
            Number of pixels along each axis of the coarse evaluation grid.
        grid_extent
            Half-width of the coarse grid in arc-seconds.

        Returns
        -------
        jax.numpy.ndarray of shape ``(n_curves, 2)``
        """
        import jax.numpy as jnp

        pixel_scale = 2.0 * grid_extent / grid_shape[0]
        grid = aa.Grid2D.uniform(
            shape_native=grid_shape,
            pixel_scales=(pixel_scale, pixel_scale),
        )

        if kind == "tangential":
            eigen_values = self.tangential_eigen_value_from(grid=grid)
        else:
            eigen_values = self.radial_eigen_value_from(grid=grid)

        coarse_curves = self.contour_list_from(
            grid=grid, contour_array=eigen_values
        )

        if not coarse_curves:
            raise ValueError(
                f"No {kind} critical curve found within the coarse grid "
                f"(extent ±{grid_extent} arcsec, shape {grid_shape}). "
                "Pass an explicit `init_guess` or increase `grid_extent`."
            )

        seeds = [curve[len(curve) // 2] for curve in coarse_curves]
        return jnp.array(seeds)

    def _seed_via_coarse_grid_argmin(
        self,
        kind="tangential",
        grid_shape=(25, 25),
        grid_extent=3.0,
        pixel_scales=(0.05, 0.05),
        xp=np,
    ):
        """
        Returns a single Newton seed position near the critical curve, found by
        an argmin over a coarse grid.

        This is the JIT-traceable replacement for ``_init_guess_from_coarse_grid``
        on the jit path. That method runs marching squares (``skimage``) over the
        coarse eigen-value map and returns one seed per distinct contour segment,
        which is strictly more informative -- but marching squares is Python
        control flow over concrete array values and cannot be traced, so it is
        unusable inside ``jax.jit``.

        Here the eigen value is evaluated on the same coarse uniform grid and the
        cell whose ``|eigen value|`` is smallest is returned as the seed. The grid
        itself is a static NumPy constant even under jit, because ``grid_shape``
        and ``grid_extent`` are Python values; only the eigen values evaluated on
        it are traced. ``xp.argmin`` and indexing a constant array with the
        resulting traced scalar are both jit-safe, so the whole body traces with
        no Python branch on a traced value.

        The eigen value is computed from the raw Hessian tuple returned by
        ``hessian_from`` rather than through ``tangential_eigen_value_from``,
        because the latter returns an ``aa.Array2D`` under NumPy and a raw array
        under ``jax.numpy``; the raw-Hessian route is ``xp``-generic in one body.

        Only cells next to the outer boundary of the largest region of negative
        eigen values are used, so that a lens with several critical curves is seeded
        on the largest one (to the resolution of the coarse grid), which is the curve
        ``einstein_radius_from`` uses. If no cell is negative every cell is used.

        Cells whose eigen value is not finite are masked out before the argmin.
        The default ``25 x 25`` grid has an odd shape, so one cell sits exactly on
        the origin, where an isothermal centre is singular; without the mask the
        argmin would follow that NaN instead of the critical curve.

        Limitations
        -----------
        Exactly **one** seed is returned. A model with several distinct tangential
        critical curves (a cluster-scale lens, a multi-component deflector) will
        therefore be seeded on only one of them, the largest inside the coarse grid.
        Curves of nearly equal area are not distinguished by the coarse grid, and a
        curve outside ``grid_extent`` is not seen.

        Cost is ``grid_shape[0] * grid_shape[1]`` Hessian evaluations (625 by
        default), which is negligible next to the contour trace that follows.

        Parameters
        ----------
        kind
            ``"tangential"`` or ``"radial"`` (see ``eigen_value_from``).
        grid_shape
            Number of pixels along each axis of the coarse evaluation grid.
        grid_extent
            Half-width of the coarse grid in arc-seconds. This is the knob for
            off-centre or cluster-scale lenses: the critical curve must fall
            inside the grid for the argmin to find it.
        pixel_scales
            Accepted for signature symmetry with ``einstein_radius_jit_from``,
            but **not used**: the JAX Hessian path differentiates the deflections
            at the coordinates of the coarse grid, and the NumPy path uses finite
            differences with its own adaptive step.
        xp
            The array module (``numpy`` or ``jax.numpy``), forwarded to
            ``hessian_from``.

        Returns
        -------
        Array of shape ``(1, 2)``
            The ``(y, x)`` arc-second coordinate of the coarse cell closest to
            the critical curve, ready to pass as ``init_guess``.
        """
        grid = aa.Grid2D.uniform(
            shape_native=grid_shape,
            pixel_scales=(
                2.0 * grid_extent / grid_shape[0],
                2.0 * grid_extent / grid_shape[1],
            ),
        )

        if xp is np:
            # The Richardson finite-difference path warns on the singular
            # centre cell, which is exactly the cell the finite mask below
            # discards. Expected, and not worth surfacing to the caller.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                hessian_yy, hessian_xy, hessian_yx, hessian_xx = self.hessian_from(
                    grid=grid, xp=xp
                )
        else:
            hessian_yy, hessian_xy, hessian_yx, hessian_xx = self.hessian_from(
                grid=grid, xp=xp
            )

        eigen = eigen_value_from(
            hessian_yy,
            hessian_xy,
            hessian_yx,
            hessian_xx,
            sign=-1.0 if kind == "tangential" else 1.0,
            xp=xp,
        )

        eigen = xp.asarray(eigen)
        is_finite = xp.isfinite(eigen)

        is_candidate = is_finite & largest_region_boundary_from(
            is_region=eigen.reshape(grid_shape) < 0.0, xp=xp
        ).ravel()
        is_candidate = xp.where(xp.any(is_candidate), is_candidate, is_finite)

        score = xp.where(is_candidate, xp.abs(eigen), xp.inf)
        idx = xp.argmin(score)

        grid_values = grid.array if hasattr(grid, "array") else grid
        seed = xp.asarray(grid_values)[idx]

        return xp.reshape(seed, (1, 2))

    def _critical_curve_list_via_zero_contour(
        self,
        kind: str,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
    ) -> List[aa.Grid2DIrregular]:
        """Shared implementation for tangential/radial critical curves.

        Contours along which the eigen values are complex are not critical curves
        and are not returned (see ``is_critical_curve_from``).

        Parameters
        ----------
        kind
            ``"tangential"`` or ``"radial"``.
        init_guess
            JAX or NumPy array of shape ``(n, 2)``.  ``None`` triggers an
            automatic coarse-grid seed search.
        delta
            Arc-second step size along the contour.
        N
            Maximum steps in each direction from each seed.
        pixel_scales
            Pixel scales passed to ``deflections_yx_scalar``.
        tol
            Newton's method convergence tolerance.
        max_newton
            Maximum Newton iterations per step.
        """
        if _maybe_optional_dep_warn(
            "jax_zero_contour", "critical_curve_list_via_zero_contour"
        ):
            return []
        from autogalaxy.operate._zero_contour import zero_solver_type
        import jax.numpy as jnp

        ZeroSolver = zero_solver_type()

        if init_guess is None:
            try:
                init_guess = self._init_guess_from_coarse_grid(kind=kind)
            except ValueError:
                return []

        init_guess = jnp.atleast_2d(jnp.asarray(init_guess))

        # Reuse the (f, solver) pair across calls so ZeroSolver hits its JAX
        # compile cache. A fresh f / solver per call costs ~10s every time
        # because the cache is keyed on callable identity.
        cache_key = (kind, pixel_scales, tol, max_newton)
        if cache_key not in self._zero_contour_cache:
            self._zero_contour_cache[cache_key] = (
                self._make_eigen_fn(kind=kind, pixel_scales=pixel_scales),
                ZeroSolver(tol=tol, max_newton=max_newton),
            )
        f, solver = self._zero_contour_cache[cache_key]

        paths, _ = solver.zero_contour_finder(f, init_guess, delta=delta, N=N)
        paths = ZeroSolver.path_reduce(paths)

        def discriminant_from(points):
            return eigen_value_discriminant_from(
                *self.hessian_from(grid=aa.Grid2DIrregular(values=points))
            )

        closed_paths = []
        for path in paths["path"]:
            if len(path) > 1:
                pts = np.array(path)
                pts = np.vstack([pts, pts[0]])  # close the curve
                if not is_critical_curve_from(pts, discriminant_from):
                    continue
                closed_paths.append(aa.Grid2DIrregular(values=pts))
        return closed_paths

    def tangential_critical_curve_list_via_zero_contour_from(
        self,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns tangential critical curves using the ``jax_zero_contour`` package.

        Unlike ``tangential_critical_curve_list_from``, this method does not
        evaluate lensing quantities on a dense uniform grid.  Instead it traces
        the zero contour of the tangential eigen value directly, evaluating the
        function only along the curve itself.

        The algorithm (from ``jax_zero_contour.ZeroSolver``):

        1. Newton's method projects each initial guess onto the exact zero
           contour of the tangential eigen value.
        2. Euler-Lagrange (gradient-perpendicular) stepping traces the contour
           in both directions from each projected seed point.
        3. Tracing stops when the path closes, hits an endpoint, or exhausts
           ``N`` steps.

        Parameters
        ----------
        init_guess
            JAX or NumPy array of shape ``(n, 2)`` with rough ``(y, x)``
            positions near the tangential critical curve — one seed per
            distinct curve.  If ``None`` a coarse 25 × 25 grid scan is used
            to find seed points automatically.
        delta
            Arc-second step size along the contour.  Smaller values give
            denser, more accurate curves but require a larger ``N`` to trace
            the same total length.
        N
            Maximum number of steps in each direction from each seed point.
            The traced path has at most ``2N + 1`` points per seed.
        pixel_scales
            Pixel scales passed to ``deflections_yx_scalar`` for its internal
            single-pixel mask.
        tol
            Newton's method convergence tolerance (forwarded to ``ZeroSolver``).
        max_newton
            Maximum Newton iterations per step (forwarded to ``ZeroSolver``).

        Returns
        -------
        List[aa.Grid2DIrregular]
            One ``Grid2DIrregular`` per traced critical curve, matching the
            return type of ``tangential_critical_curve_list_from``.
        """
        return self._critical_curve_list_via_zero_contour(
            kind="tangential",
            init_guess=init_guess,
            delta=delta,
            N=N,
            pixel_scales=pixel_scales,
            tol=tol,
            max_newton=max_newton,
        )

    def radial_critical_curve_list_via_zero_contour_from(
        self,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns radial critical curves using the ``jax_zero_contour`` package.

        Identical to ``tangential_critical_curve_list_via_zero_contour_from``
        except the zero contour of the *radial* eigen value is traced.

        Parameters
        ----------
        init_guess
            JAX or NumPy array of shape ``(n, 2)`` with rough ``(y, x)``
            positions near the radial critical curve.  If ``None`` a coarse
            grid scan finds seed points automatically.
        delta
            Arc-second step size along the contour.
        N
            Maximum number of steps in each direction from each seed.
        pixel_scales
            Pixel scales passed to ``deflections_yx_scalar``.
        tol
            Newton's method convergence tolerance.
        max_newton
            Maximum Newton iterations per step.

        Returns
        -------
        List[aa.Grid2DIrregular]
        """
        return self._critical_curve_list_via_zero_contour(
            kind="radial",
            init_guess=init_guess,
            delta=delta,
            N=N,
            pixel_scales=pixel_scales,
            tol=tol,
            max_newton=max_newton,
        )

    def _caustic_list_via_zero_contour(
        self,
        kind: str,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
    ) -> List[aa.Grid2DIrregular]:
        """Shared implementation for tangential/radial caustics."""
        cc_list = self._critical_curve_list_via_zero_contour(
            kind=kind,
            init_guess=init_guess,
            delta=delta,
            N=N,
            pixel_scales=pixel_scales,
            tol=tol,
            max_newton=max_newton,
        )
        return [
            cc - self.deflections_yx_2d_from(grid=cc) for cc in cc_list
        ]

    def tangential_caustic_list_via_zero_contour_from(
        self,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns tangential caustics by ray-tracing the tangential critical
        curves computed via ``tangential_critical_curve_list_via_zero_contour_from``.

        Parameters
        ----------
        init_guess
            Forwarded to ``tangential_critical_curve_list_via_zero_contour_from``.
        delta
            Arc-second step size along the contour.
        N
            Maximum steps per seed direction.
        pixel_scales
            Pixel scales passed to ``deflections_yx_scalar``.
        tol
            Newton's method convergence tolerance.
        max_newton
            Maximum Newton iterations per step.

        Returns
        -------
        List[aa.Grid2DIrregular]
        """
        return self._caustic_list_via_zero_contour(
            kind="tangential",
            init_guess=init_guess,
            delta=delta,
            N=N,
            pixel_scales=pixel_scales,
            tol=tol,
            max_newton=max_newton,
        )

    def radial_caustic_list_via_zero_contour_from(
        self,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
    ) -> List[aa.Grid2DIrregular]:
        """
        Returns radial caustics by ray-tracing the radial critical curves
        computed via ``radial_critical_curve_list_via_zero_contour_from``.

        Parameters
        ----------
        init_guess
            Forwarded to ``radial_critical_curve_list_via_zero_contour_from``.
        delta
            Arc-second step size along the contour.
        N
            Maximum steps per seed direction.
        pixel_scales
            Pixel scales passed to ``deflections_yx_scalar``.
        tol
            Newton's method convergence tolerance.
        max_newton
            Maximum Newton iterations per step.

        Returns
        -------
        List[aa.Grid2DIrregular]
        """
        return self._caustic_list_via_zero_contour(
            kind="radial",
            init_guess=init_guess,
            delta=delta,
            N=N,
            pixel_scales=pixel_scales,
            tol=tol,
            max_newton=max_newton,
        )

    def einstein_radius_list_via_zero_contour_from(
        self,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
    ) -> List[float]:
        """
        Returns a list of Einstein radii from the tangential critical curves
        traced via ``tangential_critical_curve_list_via_zero_contour_from``.

        Each Einstein radius is the radius of the circle with the same area
        as the corresponding tangential critical curve.

        Parameters
        ----------
        init_guess
            Forwarded to ``tangential_critical_curve_list_via_zero_contour_from``.
        delta
            Arc-second step size along the contour.
        N
            Maximum steps per seed direction.
        pixel_scales
            Pixel scales passed to ``deflections_yx_scalar``.
        tol
            Newton's method convergence tolerance.
        max_newton
            Maximum Newton iterations per step.

        Returns
        -------
        List[float]
        """
        tangential_critical_curve_list = (
            self.tangential_critical_curve_list_via_zero_contour_from(
                init_guess=init_guess,
                delta=delta,
                N=N,
                pixel_scales=pixel_scales,
                tol=tol,
                max_newton=max_newton,
            )
        )
        area_list = self.area_within_curve_list_from(
            curve_list=tangential_critical_curve_list
        )
        return [np.sqrt(area / np.pi) for area in area_list]

    def einstein_radius_via_zero_contour_from(
        self,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
    ) -> float:
        """
        Returns the Einstein radius from the tangential critical curve traced
        via ``jax_zero_contour``.

        If there are multiple tangential critical curves this is the Einstein
        radius of the largest one, consistent with ``einstein_radius_from``.

        Parameters
        ----------
        init_guess
            Forwarded to ``einstein_radius_list_via_zero_contour_from``.
        delta
            Arc-second step size along the contour.
        N
            Maximum steps per seed direction.
        pixel_scales
            Pixel scales passed to ``deflections_yx_scalar``.
        tol
            Newton's method convergence tolerance.
        max_newton
            Maximum Newton iterations per step.

        Returns
        -------
        float
        """
        return einstein_radius_of_curves_from(
            self.einstein_radius_list_via_zero_contour_from(
                init_guess=init_guess,
                delta=delta,
                N=N,
                pixel_scales=pixel_scales,
                tol=tol,
                max_newton=max_newton,
            )
        )

    def einstein_radius_jit_from(
        self,
        init_guess=None,
        delta: float = 0.05,
        N: int = 500,
        pixel_scales: Tuple[float, float] = (0.05, 0.05),
        tol: float = 1e-6,
        max_newton: int = 5,
        seed_grid_shape: Tuple[int, int] = (25, 25),
        seed_grid_extent: float = 3.0,
    ):
        """
        JIT-friendly Einstein radius from the tangential critical curve.

        Designed for use inside ``jax.jit(...)`` (e.g. the per-sample latent
        loop in ``autofit.Analysis.compute_latent_samples`` with
        ``LATENT_BATCH_MODE='jit'``). Unlike ``einstein_radius_via_zero_contour_from``,
        this method:

        - Finds its own Newton seed inside the trace when ``init_guess`` is not
          given: the eigen value is evaluated on a coarse
          ``seed_grid_shape`` grid of half-width ``seed_grid_extent`` arc-seconds
          and, of the cells next to the largest critical curve on that grid, the one
          with the smallest ``|tangential eigen value|`` is taken as the seed
          (``_seed_via_coarse_grid_argmin``). No ``skimage``, no
          marching squares, and no Python control flow on traced values — unlike
          ``_init_guess_from_coarse_grid``, which cannot be traced. The seed
          search returns a **single** seed, on the largest curve if a model has
          several distinct tangential critical curves, consistent with
          ``einstein_radius_from``. It costs
          ``seed_grid_shape[0] * seed_grid_shape[1]`` ``jacfwd`` Hessian
          evaluations (625 by default), negligible next to the contour trace.
        - Skips ``ZeroSolver.path_reduce`` (variable-length output, not jit-able).
        - Computes the enclosed area directly from the raw NaN-padded paths
          array via a JAX-vectorised shoelace formula
          (``area_within_padded_paths_from``).
        - Can be differentiated with ``jax.grad``, with or without ``init_guess``.
        - Returns a single scalar ``jax.Array`` (not a Python ``float``).

        Do NOT combine this with ``jax.vmap`` — the underlying
        ``jax_zero_contour.ZeroSolver.zero_contour_finder`` uses
        ``jax.lax.cond`` / ``jax.lax.while_loop`` for early termination, which
        upstream explicitly documents as incompatible with ``jax.vmap``. For
        batched evaluation, wrap the caller in ``jax.jit`` and loop over
        samples in Python (see ``Analysis.LATENT_BATCH_MODE='jit'``).

        Parameters
        ----------
        init_guess
            Optional JAX or NumPy array of shape ``(n_seeds, 2)`` — seed
            positions (y, x) near the expected critical curve. ``None`` (the
            default) runs the in-trace coarse-grid argmin seed search described
            above, which is correct for any model whose largest critical curve
            falls inside ``seed_grid_extent``. Pass seeds explicitly for a model
            with several curves of nearly equal area (e.g. one on each), which the
            coarse grid may not order correctly.
        delta
            Arc-second step size along the contour. Forwarded to ``ZeroSolver``.
        N
            Maximum steps per seed direction. Forwarded to ``ZeroSolver``.
        pixel_scales
            Pixel scales passed to ``deflections_yx_scalar`` (used internally
            by ``_make_eigen_fn``).
        tol
            Newton's method convergence tolerance.
        max_newton
            Maximum Newton iterations per step.
        seed_grid_shape
            Number of pixels along each axis of the coarse grid used by the
            in-trace seed search. Ignored when ``init_guess`` is given.
        seed_grid_extent
            Half-width in arc-seconds of that coarse grid. This is the knob for
            off-centre or cluster-scale lenses: the critical curve must fall
            inside the grid for the argmin to find it (the default ±3" covers a
            galaxy-scale lens centred near the origin). Ignored when
            ``init_guess`` is given.

        Returns
        -------
        jax.Array
            Scalar Einstein radius in arc-seconds (``sqrt(area / pi)`` where
            ``area`` is the largest enclosed area across all seeds, the rule of
            ``einstein_radius_from``, and robust to multiple seeds landing on the
            same critical curve).
        """
        if _maybe_optional_dep_warn(
            "jax_zero_contour", "einstein_radius_jit_from"
        ):
            return float("nan")
        from autogalaxy.operate._zero_contour import zero_solver_type
        import jax
        import jax.numpy as jnp

        ZeroSolver = zero_solver_type()

        if init_guess is None:
            init_guess = self._seed_via_coarse_grid_argmin(
                kind="tangential",
                grid_shape=seed_grid_shape,
                grid_extent=seed_grid_extent,
                pixel_scales=pixel_scales,
                xp=jnp,
            )

        # The curve does not depend on where its trace starts, and the coarse grid of the automatic seed has points
        # with no finite gradient (e.g. the centre of an isothermal profile).
        init_guess = jax.lax.stop_gradient(jnp.atleast_2d(jnp.asarray(init_guess)))

        # Reuse the (f, ZeroSolver) pair from PR #434's cache so the warm
        # call inside a jit-cached `compute_latent_variables` reuses JAX's
        # compile cache.
        cache_key = ("tangential", pixel_scales, tol, max_newton)
        if cache_key not in self._zero_contour_cache:
            self._zero_contour_cache[cache_key] = (
                self._make_eigen_fn(kind="tangential", pixel_scales=pixel_scales),
                ZeroSolver(tol=tol, max_newton=max_newton),
            )
        f, solver = self._zero_contour_cache[cache_key]

        # `paths["path"]` has shape (n_seeds, max_steps, 2) — NaN-padded for
        # invalid / post-termination steps.
        paths, _ = solver.zero_contour_finder(f, init_guess, delta=delta, N=N)
        area_per_seed = area_within_padded_paths_from(paths["path"], delta=delta)
        # If multiple seeds landed on the same curve, each computes the same
        # area; take the max so we don't double-count nor under-count when
        # some seeds diverged.
        area = jnp.max(area_per_seed)
        return jnp.sqrt(area / jnp.pi)


def mass_angular_within_circle_via_grid_from(
    mass_obj,
    radius: float,
    centre: Tuple[float, float],
    grid: aa.type.Grid2DLike,
    sub_size_interior: int = 8,
    sub_size_edge: int = 16,
    sub_size_centre: int = 64,
    centre_refine_pixels: float = 2.0,
) -> float:
    """
    Returns the projected mass inside a circle, in convergence (angular) units, by integrating the
    convergence of ``mass_obj`` over a uniform grid.

    The convention is: projected mass inside a circle of ``radius`` about ``centre``, in convergence
    (angular) units (i.e. the integral of the dimensionless convergence over the aperture area, in
    units of arc-seconds squared), grid-integrated so it is defined for any convergence object
    including a ``Basis``. Converting to a physical mass (multiplying by the critical surface
    density) is the caller's job.

    Unlike ``MassProfile.mass_angular_within_circle_from``, which integrates a radial
    ``convergence_func`` by quadrature about the profile's own centre, this function only requires
    ``mass_obj`` to expose ``convergence_2d_from(grid=...)``, so it works for a ``MassProfile``, a
    ``Basis``, a ``Galaxy`` or a ``Galaxies``, and the aperture centre is free.

    The scheme is a weighted sum of the convergence over the pixels of an unmasked uniform grid
    with the same shape, pixel scales and origin as ``grid``:

    - pixels lying entirely inside the circle are split into
      ``sub_size_interior x sub_size_interior`` sub-pixels, each contributing its convergence times
      the sub-pixel area (a modest sub-grid removes the midpoint-rule bias of a convex convergence
      such as 1/r away from the centre);
    - pixels crossing the circle edge are split into ``sub_size_edge x sub_size_edge`` sub-pixels,
      each weighted by the fraction of its area inside the circle (a linear ramp one sub-pixel
      wide across the edge, exactly 1 or 0 away from it) times the sub-pixel area;
    - pixels within ``centre_refine_pixels`` pixel scales of ``centre`` are split into
      ``sub_size_centre x sub_size_centre`` sub-pixels, so that a central cusp (e.g. the 1/r cusp
      of an isothermal profile) converges.

    All points are evaluated in a single ``convergence_2d_from`` call on a ``Grid2DIrregular``.
    The input grid's mask is ignored (only its geometry is used), but the circle must lie within
    the grid's extent.

    Parameters
    ----------
    mass_obj
        Any object with a ``convergence_2d_from(grid=...)`` method (e.g. a ``MassProfile``,
        ``Basis``, ``Galaxy`` or ``Galaxies``).
    radius
        The radius of the circular aperture, in arc-seconds.
    centre
        The (y,x) centre of the circular aperture, in arc-seconds.
    grid
        A uniform ``Grid2D`` whose shape, pixel scales and origin define the integration pixels.
    sub_size_interior
        The sub-grid size used for pixels entirely inside the circle (away from ``centre``).
    sub_size_edge
        The sub-grid size used to refine pixels crossing the circle edge.
    sub_size_centre
        The sub-grid size used to refine pixels near ``centre``.
    centre_refine_pixels
        Pixels whose nearest point lies within this many (largest) pixel scales of ``centre`` are
        refined with ``sub_size_centre``.

    Returns
    -------
    The projected mass inside the circle, in convergence (angular) units.
    """
    pixel_scales = grid.mask.pixel_scales
    shape_native = grid.mask.shape_native
    origin = grid.mask.origin

    full_grid = aa.Grid2D.uniform(
        shape_native=shape_native,
        pixel_scales=pixel_scales,
        origin=origin,
        over_sample_size=1,
    )

    pixel_y = full_grid.array[:, 0]
    pixel_x = full_grid.array[:, 1]

    half_y = pixel_scales[0] / 2.0
    half_x = pixel_scales[1] / 2.0

    centre_y, centre_x = float(centre[0]), float(centre[1])

    if (
        centre_y + radius > pixel_y.max() + half_y
        or centre_y - radius < pixel_y.min() - half_y
        or centre_x + radius > pixel_x.max() + half_x
        or centre_x - radius < pixel_x.min() - half_x
    ):
        raise ValueError(
            "mass_angular_within_circle_via_grid_from: the circle of radius "
            f"{radius} about centre {centre} extends beyond the extent of the input grid; "
            "use a larger grid."
        )

    offset_y = np.abs(pixel_y - centre_y)
    offset_x = np.abs(pixel_x - centre_x)

    distance_min = np.hypot(
        np.maximum(offset_y - half_y, 0.0), np.maximum(offset_x - half_x, 0.0)
    )
    distance_max = np.hypot(offset_y + half_y, offset_x + half_x)

    is_outside = distance_min >= radius
    is_inside = distance_max <= radius
    is_edge = ~is_outside & ~is_inside
    is_centre = ~is_outside & (distance_min <= centre_refine_pixels * max(pixel_scales))

    sub_size = np.full(pixel_y.shape[0], int(sub_size_interior), dtype=int)
    sub_size[is_edge] = np.maximum(sub_size[is_edge], sub_size_edge)
    sub_size[is_centre] = np.maximum(sub_size[is_centre], sub_size_centre)

    pixel_area = pixel_scales[0] * pixel_scales[1]

    points_list = []
    weights_list = []

    for size in np.unique(sub_size[~is_outside]):
        refine = ~is_outside & (sub_size == size)

        fractions = (np.arange(size) + 0.5) / size - 0.5
        sub_offset_y, sub_offset_x = np.meshgrid(
            fractions * pixel_scales[0], fractions * pixel_scales[1], indexing="ij"
        )

        sub_y = (pixel_y[refine][:, None] + sub_offset_y.ravel()[None, :]).ravel()
        sub_x = (pixel_x[refine][:, None] + sub_offset_x.ravel()[None, :]).ravel()

        sub_area = pixel_area / size**2

        # Fraction of each sub-pixel inside the circle, approximated by a linear ramp of width
        # one sub-pixel across the circle edge (exactly 1 or 0 away from the edge).
        fraction = np.clip(
            0.5
            + (radius - np.hypot(sub_y - centre_y, sub_x - centre_x))
            / np.sqrt(sub_area),
            0.0,
            1.0,
        )

        inside = fraction > 0.0

        points_list.append(np.stack([sub_y[inside], sub_x[inside]], axis=-1))
        weights_list.append(fraction[inside] * sub_area)

    if sum(points.shape[0] for points in points_list) == 0:
        return 0.0

    points = np.concatenate(points_list, axis=0)
    weights = np.concatenate(weights_list)

    convergence = mass_obj.convergence_2d_from(grid=aa.Grid2DIrregular(values=points))

    convergence = np.asarray(
        convergence.array if hasattr(convergence, "array") else convergence
    )

    return float(np.sum(convergence * weights))


def _mass_profile_list_from(mass_obj) -> List:
    """
    Returns the flat list of mass profiles of ``mass_obj`` that the quadrature route of
    ``einstein_radius_via_mean_convergence_from`` integrates.

    ``mass_obj`` may be a single ``MassProfile`` or any object with ``cls_list_from`` (a ``Galaxy``,
    ``Galaxies`` or ``Tracer``). A ``Basis`` is replaced by its mass members, recursively, because
    a ``Basis`` has no radial ``convergence_func`` of its own.

    An ``SMBHBinary`` is replaced by its two ``SMBH`` point masses. An ``ExternalShear`` is left
    out: it is a ``MassProfile`` with zero convergence and a nominal centre, so it adds no enclosed
    mass and must not set the default centre or fail the concentric check.
    """
    from autogalaxy.profiles.basis import Basis
    from autogalaxy.profiles.mass.abstract.abstract import MassProfile
    from autogalaxy.profiles.mass.point.smbh_binary import SMBHBinary
    from autogalaxy.profiles.mass.sheets.external_shear import ExternalShear

    if isinstance(mass_obj, MassProfile):
        profile_list = [mass_obj]
    else:
        profile_list = mass_obj.cls_list_from(cls=MassProfile)

    flat_list = []

    for profile in profile_list:
        if isinstance(profile, Basis):
            for member in profile.profile_list:
                if isinstance(member, MassProfile):
                    flat_list += _mass_profile_list_from(member)
        elif isinstance(profile, SMBHBinary):
            flat_list += [profile.smbh_0, profile.smbh_1]
        elif not isinstance(profile, ExternalShear):
            flat_list.append(profile)

    return flat_list


def einstein_radius_via_mean_convergence_from(
    mass_obj,
    centre: Optional[Tuple[float, float]] = None,
    grid: Optional[aa.type.Grid2DLike] = None,
    radius_min: float = 1.0e-4,
    radius_max: float = 1.0e4,
    **grid_kwargs,
) -> float:
    """
    Returns the effective Einstein radius of ``mass_obj``: the radius of the circle about
    ``centre`` inside which the mean convergence of all its mass components is one.

    The radius :math:`\\theta_{\\rm E}` solves

    .. math::

        M_{\\rm enc}(<\\theta_{\\rm E}) = \\pi \\theta_{\\rm E}^2,

    where :math:`M_{\\rm enc}` is the projected mass inside the circle in convergence (angular)
    units, summed over every mass profile (e.g. an NFW dark matter halo plus a Sersic or MGE
    stellar component). This is the definition used in papers that quote an "effective Einstein
    radius" for a stellar plus dark matter decomposition.

    It is not the same as ``LensCalc.einstein_radius_from``, which uses the area enclosed by the
    tangential critical curve. The two agree for a single circularly symmetric profile, but not in
    general (e.g. an elliptical lens, external shear, or a mass sheet).

    The enclosed mass is computed in one of two ways:

    - **Quadrature** (``grid=None``, the default): the sum of each mass profile's
      ``mass_angular_within_circle_from``, the radial integral of its ``convergence_func``.
      A ``Basis`` is expanded into its members. This is accurate to quadrature precision, and for
      a single spherical profile it gives the same radius as
      ``MassProfile.average_convergence_of_1_radius``. It requires every mass profile to be
      circularly symmetric (``ell_comps`` of (0.0, 0.0)) and centred on ``centre``, and does not
      support a ``MassSheet``: a ``ValueError`` is raised otherwise.
    - **Grid** (``grid`` passed): the summed 2D convergence is integrated inside the circle with
      ``mass_angular_within_circle_via_grid_from`` (``grid_kwargs`` are passed to it). This works
      for elliptical profiles, a ``Basis``, a ``MassSheet`` and components with different centres.
      Its accuracy is set by the grid's pixel scale and the sub-grid sizes, and it cannot resolve an
      Einstein radius smaller than one pixel.

    On both routes a ``PointMass`` (whose convergence is a delta function), including each black
    hole of an ``SMBHBinary``, adds its exact enclosed mass, ``pi * einstein_radius**2``, when it
    lies inside the circle. An ``ExternalShear`` has zero convergence and is ignored. An
    ``ExternalPotential`` has the linear convergence ``tau_1 x + tau_2 y`` about its own centre, so
    on the quadrature route it adds its exact enclosed mass ``pi r^2 (tau_1 dx + tau_2 dy)``, where
    ``(dy, dx)`` is the circle centre relative to its centre (zero when they coincide). Neither an
    ``ExternalShear`` nor an ``ExternalPotential`` sets the default centre.

    Ellipticity convention: the result is always the radius of a *circle* whose mean enclosed
    convergence is one. Unlike ``MassProfile.average_convergence_of_1_radius``, no per-profile
    ``ellipticity_rescale`` is applied, because a sum of profiles with different ellipticities has
    no single rescaling. For an elliptical profile, use the grid route.

    The root is bracketed by scanning outwards on log-spaced radii for the first radius where the
    mean enclosed convergence drops below one, then refined with ``scipy.optimize.brentq``.

    Parameters
    ----------
    mass_obj
        A ``MassProfile``, or an object holding mass profiles with ``cls_list_from`` and
        ``convergence_2d_from`` (a ``Galaxy``, ``Galaxies`` or a **PyAutoLens** ``Tracer``).
    centre
        The (y,x) centre of the circle, in arc-seconds. Defaults to the centre of the first mass
        profile, skipping an ``ExternalShear`` or ``ExternalPotential``.
    grid
        If passed, a uniform ``Grid2D`` on which the convergence is integrated (the grid route);
        the circle must fit inside its extent. If ``None``, the quadrature route is used.
    radius_min
        The smallest radius of the quadrature scan, in arc-seconds. On the grid route the scan
        starts at one pixel scale.
    radius_max
        The largest radius of the quadrature scan, in arc-seconds. On the grid route the scan
        ends at the largest circle about ``centre`` that fits in the grid.
    grid_kwargs
        Passed to ``mass_angular_within_circle_via_grid_from`` on the grid route (e.g.
        ``sub_size_centre``).

    Returns
    -------
    The effective Einstein radius, in arc-seconds.

    Raises
    ------
    ValueError
        If ``mass_obj`` has no mass profiles, the quadrature route is used with an elliptical,
        off-centre or ``MassSheet`` profile, or the mean enclosed convergence is not above one at
        the smallest radius (on the grid route, one pixel scale) or not below one at the largest.
    """
    from scipy.optimize import brentq

    from autogalaxy.profiles.mass.point.point import PointMass
    from autogalaxy.profiles.mass.sheets.external_potential import ExternalPotential
    from autogalaxy.profiles.mass.sheets.mass_sheet import MassSheet

    profile_list = _mass_profile_list_from(mass_obj)

    if len(profile_list) == 0:
        raise ValueError(
            "einstein_radius_via_mean_convergence_from: the input has no mass profiles."
        )

    if centre is None:
        centre_profile_list = [
            profile
            for profile in profile_list
            if not isinstance(profile, ExternalPotential)
        ] or profile_list
        centre = tuple(float(value) for value in centre_profile_list[0].centre)

    centre = (float(centre[0]), float(centre[1]))

    point_mass_list = [
        profile for profile in profile_list if isinstance(profile, PointMass)
    ]

    def point_mass_within(radius):
        # A point mass's convergence is a delta function, which neither radial quadrature nor a
        # grid can integrate, so its exact enclosed mass pi * einstein_radius^2 is added directly.
        return sum(
            np.pi * float(profile.einstein_radius) ** 2
            for profile in point_mass_list
            if np.hypot(profile.centre[0] - centre[0], profile.centre[1] - centre[1])
            < radius
        )

    if grid is None:
        potential_list = [
            profile for profile in profile_list if isinstance(profile, ExternalPotential)
        ]

        # Mean of the linear convergence tau_1 x + tau_2 y over a circle about `centre`, where
        # (x, y) are relative to the potential's own centre: the value at the circle's centre.
        potential_mean_convergence = sum(
            float(profile.tau_1) * (centre[1] - profile.centre[1])
            + float(profile.tau_2) * (centre[0] - profile.centre[0])
            for profile in potential_list
        )

        profile_list = [
            profile
            for profile in profile_list
            if not isinstance(profile, ExternalPotential)
        ]

        for profile in profile_list:
            if isinstance(profile, MassSheet):
                raise ValueError(
                    "einstein_radius_via_mean_convergence_from: the quadrature route does not "
                    "support a MassSheet (it has no radial convergence profile); pass a grid "
                    "to use the grid route."
                )

            ell_comps = getattr(profile, "ell_comps", (0.0, 0.0))
            profile_centre = getattr(profile, "centre", centre)

            if (
                max(abs(ell_comps[0]), abs(ell_comps[1])) > 1.0e-12
                or max(
                    abs(profile_centre[0] - centre[0]),
                    abs(profile_centre[1] - centre[1]),
                )
                > 1.0e-8
            ):
                raise ValueError(
                    "einstein_radius_via_mean_convergence_from: the quadrature route needs "
                    "every mass profile to be circularly symmetric and centred on "
                    f"{centre}, but {type(profile).__name__} has centre {profile_centre} and "
                    f"ell_comps {ell_comps}; pass a grid to use the grid route."
                )

        def mass_within(radius):
            return (
                point_mass_within(radius)
                + potential_mean_convergence * np.pi * radius**2
                + sum(
                    profile.mass_angular_within_circle_from(radius=radius)
                    for profile in profile_list
                    if not isinstance(profile, PointMass)
                )
            )

        radii = np.geomspace(radius_min, radius_max, 64)

    else:
        pixel_scales = grid.mask.pixel_scales
        shape_native = grid.mask.shape_native
        origin = grid.mask.origin

        extent_y = shape_native[0] * pixel_scales[0] / 2.0
        extent_x = shape_native[1] * pixel_scales[1] / 2.0

        radius_fit = min(
            origin[0] + extent_y - centre[0],
            centre[0] - (origin[0] - extent_y),
            origin[1] + extent_x - centre[1],
            centre[1] - (origin[1] - extent_x),
        )

        # Stay just inside the grid so the outermost circle passes the integrator's extent check.
        radius_fit *= 1.0 - 1.0e-9

        if radius_fit <= max(pixel_scales):
            raise ValueError(
                "einstein_radius_via_mean_convergence_from: the centre "
                f"{centre} is within one pixel of the edge of the grid (or outside it)."
            )

        def mass_within(radius):
            return point_mass_within(radius) + mass_angular_within_circle_via_grid_from(
                mass_obj=mass_obj,
                radius=radius,
                centre=centre,
                grid=grid,
                **grid_kwargs,
            )

        radii = np.geomspace(max(pixel_scales), radius_fit, 32)

    def func(radius):
        return mass_within(radius) - np.pi * radius**2

    value_min = func(radii[0])

    if not value_min > 0.0:
        if grid is None:
            raise ValueError(
                "einstein_radius_via_mean_convergence_from: the mean enclosed convergence is not "
                f"above one at the smallest radius ({radii[0]}), so there is no Einstein radius "
                "(the mass is sub-critical)."
            )
        raise ValueError(
            "einstein_radius_via_mean_convergence_from: the mean enclosed convergence is not "
            f"above one at one pixel scale ({radii[0]}): either the mass is sub-critical or its "
            "Einstein radius is smaller than one pixel; use a finer grid or the quadrature route."
        )

    for radius_lower, radius_upper in zip(radii[:-1], radii[1:]):
        value = func(radius_upper)

        if value <= 0.0:
            return float(
                brentq(func, radius_lower, radius_upper, xtol=1.0e-12, rtol=1.0e-12)
            )

    raise ValueError(
        "einstein_radius_via_mean_convergence_from: the mean enclosed convergence is still above "
        f"one at the largest radius ({radii[-1]}); increase radius_max (quadrature) or use a "
        "larger grid."
    )
