
import os
from pathlib import Path
import pytest
from matplotlib import pyplot
from unittest.mock import MagicMock

from autonerves import conf
from autogalaxy import fixtures

import logging

logger = logging.getLogger(__name__)

logger.setLevel(level="INFO")


class PlotPatch:
    def __init__(self):
        self.paths = []

    def __call__(self, path, *args, **kwargs):
        self.paths.append(str(path))


@pytest.fixture(name="plot_patch")
def make_plot_patch(monkeypatch):
    import matplotlib.figure

    plot_patch = PlotPatch()
    monkeypatch.setattr(pyplot, "savefig", plot_patch)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", plot_patch)
    monkeypatch.setattr(pyplot, "tight_layout", lambda *a, **kw: None)
    monkeypatch.setattr(pyplot, "colorbar", lambda *a, **kw: MagicMock())
    return plot_patch


directory = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def clear_hessian_cache():
    """Each test starts with an empty content-keyed `LensCalc.hessian_from` cache."""
    from autogalaxy.operate.lens_calc import hessian_cache_clear

    hessian_cache_clear()
    yield
    hessian_cache_clear()


@pytest.fixture(autouse=True)
def set_config_path(request):
    conf.instance.push(
        new_path=directory / "config",
        # Tests in different files write the same paths (an unnamed `DirectoryPaths()`), so each pytest-xdist
        # worker has its own folder. The variable is unset in a serial run, which uses `output` itself.
        output_path=directory / "output" / os.environ.get("PYTEST_XDIST_WORKER", ""),
    )


@pytest.fixture(name="one_draw_per_figure")
def make_one_draw_per_figure(monkeypatch):
    """
    Figures are written at a low resolution and without fitting their layout, which draws every figure three times.

    For tests which need the files of the figures, but not the places of their labels.
    """
    from matplotlib import pyplot
    from matplotlib.figure import Figure

    savefig = Figure.savefig

    monkeypatch.setattr(pyplot, "tight_layout", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        Figure, "savefig", lambda fig, path, **kwargs: savefig(fig, path, dpi=50)
    )


@pytest.fixture(name="catch_log_warnings")
def make_catch_log_warnings(monkeypatch):
    """
    A function which takes a module's logger and returns the list its warnings are added to, instead of being logged.

    For tests which trigger a warning on purpose and check it: unlike `caplog`, it is not output to the test log too.
    """

    def catch(logger):
        messages = []
        monkeypatch.setattr(
            logger,
            "warning",
            lambda message, *args: messages.append(message % args if args else message),
        )
        return messages

    return catch


@pytest.fixture(name="fast_jax_compiles")
def make_fast_jax_compiles():
    """
    XLA skips most of its optimization passes during the test, which about halves its compile times.

    For tests of the values and gradients of a program that runs only once or twice, where nearly all of the time is
    the compile. Only how XLA lowers the program changes, not the program JAX traces.

    JAX keeps the programs compiled here, so a later test in the same process which calls the same compiled function
    uses them too, although the option is restored.
    """
    jax = pytest.importorskip("jax")

    name = "jax_disable_most_optimizations"
    before = jax.config.read(name)
    jax.config.update(name, True)
    yield
    jax.config.update(name, before)


@pytest.fixture(autouse=True, scope="session")
def remove_logs():
    yield
    for d, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".log"):
                # another pytest-xdist worker may have removed it first
                (Path(d) / file).unlink(missing_ok=True)


### Datasets ###


@pytest.fixture(name="psf_3x3")
def make_psf_3x3():
    return fixtures.make_psf_3x3()


@pytest.fixture(name="psf_3x3_no_blur")
def make_psf_3x3_no_blur():
    return fixtures.make_psf_3x3_no_blur()


@pytest.fixture(name="rectangular_inversion_7x7_3x3")
def make_rectangular_inversion_7x7_3x3():
    return fixtures.make_rectangular_inversion_7x7_3x3()


@pytest.fixture(name="delaunay_inversion_9_3x3")
def make_delaunay_inversion_9_3x3():
    return fixtures.make_delaunay_inversion_9_3x3()


@pytest.fixture(name="voronoi_inversion_9_3x3")
def make_voronoi_inversion_9_3x3():
    return fixtures.make_voronoi_inversion_9_3x3()


@pytest.fixture(name="rectangular_mapper_7x7_3x3")
def make_rectangular_mapper_7x7_3x3():
    return fixtures.make_rectangular_mapper_7x7_3x3()


@pytest.fixture(name="interferometer_7_lop")
def make_interferometer_7_lop():
    return fixtures.make_interferometer_7_lop()


@pytest.fixture(name="fit_interferometer_7")
def make_fit_interferometer_7(interferometer_7):
    return fixtures.make_fit_interferometer_7()


@pytest.fixture(name="noise_map_7x7")
def make_noise_map_7x7():
    return fixtures.make_noise_map_7x7()


@pytest.fixture(name="imaging_7x7")
def make_imaging_7x7():
    return fixtures.make_imaging_7x7()


@pytest.fixture(name="image_7x7")
def make_image_7x7():
    return fixtures.make_image_7x7()


@pytest.fixture(name="masked_imaging_7x7")
def make_masked_imaging_7x7():
    return fixtures.make_masked_imaging_7x7()


@pytest.fixture(name="masked_imaging_7x7_sub_2")
def make_masked_imaging_7x7_sub_2():
    return fixtures.make_masked_imaging_7x7_sub_2()


@pytest.fixture(name="masked_imaging_covariance_7x7")
def make_masked_imaging_covariance_7x7():
    return fixtures.make_masked_imaging_covariance_7x7()


@pytest.fixture(name="masked_imaging_7x7_no_blur")
def make_masked_imaging_7x7_no_blur():
    return fixtures.make_masked_imaging_7x7_no_blur()


@pytest.fixture(name="interferometer_7")
def make_interferometer_7():
    return fixtures.make_interferometer_7()


@pytest.fixture(name="mask_2d_7x7")
def make_mask_2d_7x7():
    return fixtures.make_mask_2d_7x7()


@pytest.fixture(name="mask_2d_7x7_1_pix")
def make_mask_2d_7x7_1_pix():
    return fixtures.make_mask_2d_7x7_1_pix()


@pytest.fixture(name="grid_1d_7")
def make_grid_1d_7():
    return fixtures.make_grid_1d_7()


@pytest.fixture(name="grid_2d_iterate_7x7")
def make_grid_2d_iterate_7x7():
    return fixtures.make_grid_2d_iterate_7x7()


@pytest.fixture(name="grid_2d_irregular_7x7")
def make_grid_2d_irregular_7x7():
    return fixtures.make_grid_2d_irregular_7x7()


@pytest.fixture(name="grid_2d_irregular_7x7_list")
def make_grid_2d_irregular_7x7_list():
    return fixtures.make_grid_2d_irregular_7x7_list()


@pytest.fixture(name="transformer_7x7_7")
def make_transformer_7x7_7():
    return fixtures.make_transformer_7x7_7()


@pytest.fixture(name="blurring_grid_2d_7x7")
def make_blurring_grid_2d_7x7():
    return fixtures.make_blurring_grid_2d_7x7()


@pytest.fixture(name="visibilities_7")
def make_visibilities_7():
    return fixtures.make_visibilities_7()


@pytest.fixture(name="visibilities_noise_map_7")
def make_noise_map_7():
    return fixtures.make_visibilities_noise_map_7()


@pytest.fixture(name="uv_wavelengths_7x2")
def make_uv_wavelengths_7x2():
    return fixtures.make_uv_wavelengths_7x2()


@pytest.fixture(name="grid_2d_7x7")
def make_grid_2d_7x7():
    return fixtures.make_grid_2d_7x7()


@pytest.fixture(name="grid_2d_7x7_simple")
def make_grid_2d_7x7_simple():
    return fixtures.make_grid_2d_7x7_simple()


@pytest.fixture(name="ps_0")
def make_ps_0():
    return fixtures.make_ps_0()


@pytest.fixture(name="ps_1")
def make_ps_1():
    return fixtures.make_ps_1()


@pytest.fixture(name="lp_0")
def make_lp_0():
    return fixtures.make_lp_0()


@pytest.fixture(name="lp_1")
def make_lp_1():
    return fixtures.make_lp_1()


@pytest.fixture(name="lp_linear_0")
def make_lp_linear_0():
    return fixtures.make_lp_linear_0()


@pytest.fixture(name="lp_operated_0")
def make_lp_operated_0():
    return fixtures.make_lp_operated_0()


@pytest.fixture(name="mp_0")
def make_mp_0():
    return fixtures.make_mp_0()


@pytest.fixture(name="mp_1")
def make_mp_1():
    return fixtures.make_mp_1()


@pytest.fixture(name="lmp_0")
def make_lmp_0():
    return fixtures.make_lmp_0()


@pytest.fixture(name="dmp_0")
def make_dmp_0():
    return fixtures.make_dmp_0()


@pytest.fixture(name="dmp_1")
def make_dmp_1():
    return fixtures.make_dmp_1()


@pytest.fixture(name="smp_0")
def make_smp_0():
    return fixtures.make_smp_0()


@pytest.fixture(name="smp_1")
def make_smp_1():
    return fixtures.make_smp_1()


@pytest.fixture(name="gal_x1_lp")
def make_gal_x1_lp():
    return fixtures.make_gal_x1_lp()


@pytest.fixture(name="gal_x2_lp")
def make_gal_x2_lp():
    return fixtures.make_gal_x2_lp()


@pytest.fixture(name="gal_x1_mp")
def make_gal_x1_mp():
    return fixtures.make_gal_x1_mp()


@pytest.fixture(name="gal_x2_mp")
def make_gal_x2_mp():
    return fixtures.make_gal_x2_mp()


@pytest.fixture(name="gal_x1_lp_x1_mp")
def make_gal_x1_lp_x1_mp():
    return fixtures.make_gal_x1_lp_x1_mp()


@pytest.fixture(name="galaxies_7x7")
def make_galaxies_7x7():
    return fixtures.make_galaxies_7x7()


@pytest.fixture(name="galaxies_x2_7x7")
def make_galaxies_x2_7x7():
    return fixtures.make_galaxies_x2_7x7()


@pytest.fixture(name="adapt_galaxy_name_image_dict_7x7")
def make_adapt_galaxy_name_image_dict_7x7():
    return fixtures.make_adapt_galaxy_name_image_dict_7x7()


@pytest.fixture(name="adapt_images_7x7")
def make_adapt_images_7x7():
    return fixtures.make_adapt_images_7x7()


### ELLIPSE ###


@pytest.fixture(name="dataset_interp_7x7")
def make_dataset_interp_7x7():
    return fixtures.make_dataset_interp_7x7()


### FITS ###


@pytest.fixture(name="fit_imaging_7x7")
def make_fit_imaging_7x7():
    return fixtures.make_fit_imaging_7x7()


@pytest.fixture(name="fit_imaging_x2_galaxy_7x7")
def make_fit_imaging_x2_galaxy_7x7():
    return fixtures.make_fit_imaging_x2_galaxy_7x7()


@pytest.fixture(name="fit_imaging_x2_galaxy_inversion_7x7")
def make_fit_imaging_x2_galaxy_inversion_7x7():
    return fixtures.make_fit_imaging_x2_galaxy_inversion_7x7()


@pytest.fixture(name="fit_interferometer_7x7")
def make_fit_interferometer_7x7():
    return fixtures.make_fit_interferometer_7x7()


@pytest.fixture(name="fit_interferometer_x2_galaxy_inversion_7x7")
def make_fit_interferometer_x2_galaxy_inversion_7x7():
    return fixtures.make_fit_interferometer_x2_galaxy_inversion_7x7()


@pytest.fixture(name="voronoi_mapper_9_3x3")
def make_voronoi_mapper_9_3x3():
    return fixtures.make_voronoi_mapper_9_3x3()


@pytest.fixture(name="samples_summary_with_result")
def make_samples_summary_with_result():
    return fixtures.make_samples_summary_with_result()


@pytest.fixture(name="analysis_imaging_7x7")
def make_analysis_imaging_7x7():
    return fixtures.make_analysis_imaging_7x7()


@pytest.fixture(name="analysis_interferometer_7")
def make_analysis_interferometer_7():
    return fixtures.make_analysis_interferometer_7()


@pytest.fixture(name="analysis_ellipse_7x7")
def make_analysis_ellipse_7x7():
    return fixtures.make_analysis_ellipse_7x7()
