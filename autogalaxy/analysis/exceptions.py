import os
from typing import NoReturn

import numpy as np

import autofit as af
import autoarray as aa

#: The errors of a fit whose linear algebra fails for the parameters of one model, for example because a matrix
#: is not positive-definite. The `log_likelihood_function` of a PyAutoGalaxy analysis passes these, and no other
#: error, to `raise_fit_exception`, so any other error stops the search at once.
#:
#: Some mistakes in the inputs raise these too (e.g. a setting which an inversion does not support), for every model.
#: PyAutoFit's `Fitness` therefore logs the first one, and raises it if no fit of the search has succeeded after
#: `FAILED_FITS_BEFORE_RAISE` of them.
FAILED_FIT_EXCEPTIONS = (np.linalg.LinAlgError, aa.exc.InversionException)


def raise_fit_exception(exception: Exception) -> NoReturn:
    """
    Re-raise a numpy-path fit failure as an ``af.exc.FitException`` so the
    non-linear search discards and resamples the model.

    This is path-parity with the JAX branch: there, a pathological model (e.g. a
    non-positive-definite inversion) yields ``NaN`` which ``autofit`` maps to a
    resample, whereas the numpy branch raises (e.g. ``numpy.linalg.LinAlgError``).
    Wrapping the raise in ``FitException`` — which ``autofit`` catches and
    resamples — makes both branches behave identically for real fits.

    The original exception is preserved as the ``__cause__`` (via ``raise ...
    from``), so the true failure remains visible in the traceback rather than
    being masked behind a bare ``FitException``. ``autofit`` logs the first one in
    a process, and raises it if no fit of the search ever succeeds.

    Set the environment variable ``PYAUTO_RAISE_ANALYSIS_EXCEPTIONS=1`` to
    re-raise the original exception unchanged instead of wrapping it. This is a
    debugging aid for surfacing the real cause of a masked failure — for example
    under ``PYAUTO_TEST_MODE``, where a single likelihood evaluation is not
    absorbed by a sampler and the wrapped ``FitException`` would otherwise hide
    the underlying error. Off by default so production searches keep resampling.

    Parameters
    ----------
    exception
        The original exception raised while evaluating the numpy-path fit.
    """
    if os.environ.get("PYAUTO_RAISE_ANALYSIS_EXCEPTIONS", "0") == "1":
        raise exception
    raise af.exc.FitException from exception
