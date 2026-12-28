import pytest
import numpy as np

import autofit as af
import autogalaxy as ag
from pathlib import Path

directory = Path(__file__).resolve().parent


def test__instance_with_associated_adapt_images_from__galaxy_name_image_dict(
    masked_imaging_7x7,
):
    galaxies = af.ModelInstance()
    galaxies.galaxy = ag.Galaxy(redshift=0.5)
    galaxies.source = ag.Galaxy(redshift=1.0)

    instance = af.ModelInstance()
    instance.galaxies = galaxies

    galaxy_name_image_dict = {
        str(("galaxies", "galaxy")): ag.Array2D.ones(
            shape_native=(3, 3), pixel_scales=1.0
        ),
        str(("galaxies", "source")): ag.Array2D.full(
            fill_value=2.0, shape_native=(3, 3), pixel_scales=1.0
        ),
    }

    adapt_images = ag.AdaptImages(
        galaxy_name_image_dict=galaxy_name_image_dict,
    )

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, adapt_images=adapt_images, use_jax=False
    )

    adapt_images = analysis.adapt_images_via_instance_from(instance=instance)

    assert adapt_images.galaxy_image_dict[galaxies.galaxy].native == pytest.approx(
        np.ones((3, 3)), 1.0e-4
    )
    assert adapt_images.galaxy_image_dict[galaxies.source].native == pytest.approx(
        2.0 * np.ones((3, 3)), 1.0e-4
    )


def test__instance_with_associated_adapt_images_from__galaxy_name_image_plane_mesh_grid_dict(
    masked_imaging_7x7,
):
    galaxies = af.ModelInstance()
    galaxies.galaxy = ag.Galaxy(redshift=0.5)
    galaxies.source = ag.Galaxy(redshift=1.0)

    instance = af.ModelInstance()
    instance.galaxies = galaxies

    galaxy_name_image_plane_mesh_grid_dict = {
        str(("galaxies", "galaxy")): ag.Grid2DIrregular(
            values=[(3.0, 3.0), (3.0, 3.0)]
        ),
        str(("galaxies", "source")): ag.Grid2DIrregular(
            values=[(4.0, 4.0), (4.0, 4.0)]
        ),
    }

    adapt_images = ag.AdaptImages(
        galaxy_name_image_plane_mesh_grid_dict=galaxy_name_image_plane_mesh_grid_dict,
    )

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, adapt_images=adapt_images, use_jax=False
    )

    adapt_images = analysis.adapt_images_via_instance_from(instance=instance)

    assert adapt_images.galaxy_image_plane_mesh_grid_dict[
        galaxies.galaxy
    ].native == pytest.approx(3.0 * np.ones((2, 2)), 1.0e-4)
    assert adapt_images.galaxy_image_plane_mesh_grid_dict[
        galaxies.source
    ].native == pytest.approx(4.0 * np.ones((2, 2)), 1.0e-4)


class _RaisingGalaxiesResult:
    """
    Result double whose galaxies cannot be built, because materializing the maximum log
    likelihood sample as a model instance fails.
    """

    def __init__(self, error):
        self._error = error

    @property
    def max_log_likelihood_galaxies(self):
        raise self._error


@pytest.mark.parametrize(
    "error",
    [
        AttributeError("no galaxies on this result"),
        af.exc.SamplesException("stored parameters cannot be reconstructed"),
        af.exc.FitException("ell_comps must satisfy e0**2+e1**2 < 1"),
    ],
)
def test__save_results__galaxies_failure_never_kills_the_fit(
    analysis_imaging_7x7, error, catch_log_warnings
):
    """
    `save_results` runs after the search has finished but before `paths.completed()`, so a
    failure writing the (optional) `galaxies.json` must be logged and swallowed rather than
    losing the run its `.completed` marker (PyAutoFit #1535).
    """
    from autogalaxy.analysis.analysis import dataset as dataset_module

    messages = catch_log_warnings(dataset_module.logger)

    paths = af.DirectoryPaths()

    analysis_imaging_7x7.save_results(
        paths=paths,
        result=_RaisingGalaxiesResult(error),
    )

    assert not (paths._files_path / "galaxies.json").exists()

    assert len(messages) == 1
    assert "could not be written to galaxies.json" in messages[0]
    assert str(error) in messages[0]


# --- setup="auto" (likelihood lifecycle 5C) ---------------------------------------------

import json
import logging

import autoarray as aa

from autonerves.environment import Environment

from autogalaxy.analysis import setup_util


def _environment(gpu=False, gpu_name=None, cores=64):
    return Environment(
        gpu=gpu,
        gpu_name=gpu_name,
        gpu_memory_gb=None,
        cores=cores,
        ram_gb=None,
        numba=True,
        nufftax=True,
        site="local",
    )


MANY_CORE = _environment(cores=64)


@pytest.fixture(name="many_core")
def make_many_core(monkeypatch):
    monkeypatch.delenv("PYAUTO_SETUP", raising=False)
    monkeypatch.setattr(Environment, "detect", classmethod(lambda cls: MANY_CORE))


def _model_with_mesh(mesh):
    pixelization = af.Model(ag.Pixelization, mesh=mesh, regularization=ag.reg.Constant)
    return af.Collection(
        galaxies=af.Collection(
            source=af.Model(ag.Galaxy, redshift=1.0, pixelization=pixelization)
        )
    )


def _parametric_model():
    return af.Collection(
        galaxies=af.Collection(
            galaxy=af.Model(ag.Galaxy, redshift=0.5, light=ag.lp.Sersic)
        )
    )


@pytest.mark.parametrize(
    "mesh, variant",
    [
        (af.Model(ag.mesh.RectangularUniform, shape=(3, 3)), "rectangular"),
        (ag.mesh.RectangularUniform(shape=(3, 3)), "rectangular"),
        (af.Model(ag.mesh.RectangularRTUAdaptImage), "rectangular"),
        (af.Model(ag.mesh.RectangularBilinearAdaptDensity), "rectangular"),
        (af.Model(ag.mesh.Delaunay, pixels=20), "delaunay"),
        (ag.mesh.Delaunay(pixels=20), "delaunay"),
        (af.Model(ag.mesh.KNearestNeighbor, pixels=20), "delaunay"),
        (af.Model(ag.mesh.DelaunayNN, pixels=20), "delaunay_nn"),
        (ag.mesh.DelaunayNN(pixels=20), "delaunay_nn"),
    ],
)
def test__setup_key_from__imaging_mesh_variants(masked_imaging_7x7, mesh, variant):
    model = _model_with_mesh(mesh)

    assert setup_util.setup_key_from(masked_imaging_7x7, model) == ("imaging", variant)


def test__setup_key_from__pixelization_instance_in_galaxy_instance(masked_imaging_7x7):
    pixelization = ag.Pixelization(
        mesh=ag.mesh.DelaunayNN(pixels=20), regularization=ag.reg.Constant()
    )
    model = af.Collection(
        galaxies=af.Collection(
            source=ag.Galaxy(redshift=1.0, pixelization=pixelization)
        )
    )

    assert setup_util.setup_key_from(masked_imaging_7x7, model) == (
        "imaging",
        "delaunay_nn",
    )


def test__setup_key_from__no_pixelization_is_mge(masked_imaging_7x7):
    assert setup_util.setup_key_from(masked_imaging_7x7, _parametric_model()) == (
        "imaging",
        "mge",
    )

    basis = af.Model(
        ag.lp_basis.Basis,
        profile_list=[af.Model(ag.lp_linear.Gaussian) for _ in range(3)],
    )
    model = af.Collection(
        galaxies=af.Collection(galaxy=af.Model(ag.Galaxy, redshift=0.5, bulge=basis))
    )

    assert setup_util.setup_key_from(masked_imaging_7x7, model) == ("imaging", "mge")


def test__setup_key_from__several_meshes__most_expensive_wins(masked_imaging_7x7):
    model = af.Collection(
        galaxies=af.Collection(
            source_0=af.Model(
                ag.Galaxy,
                redshift=1.0,
                pixelization=af.Model(
                    ag.Pixelization,
                    mesh=ag.mesh.RectangularUniform(shape=(3, 3)),
                    regularization=ag.reg.Constant,
                ),
            ),
            source_1=af.Model(
                ag.Galaxy,
                redshift=1.0,
                pixelization=af.Model(
                    ag.Pixelization,
                    mesh=ag.mesh.Delaunay(pixels=20),
                    regularization=ag.reg.Constant,
                ),
            ),
        )
    )

    assert setup_util.setup_key_from(masked_imaging_7x7, model) == (
        "imaging",
        "delaunay",
    )


def test__setup_key_from__interferometer__missing_variant_falls_back(interferometer_7):
    model = _model_with_mesh(af.Model(ag.mesh.DelaunayNN, pixels=20))

    key, note = setup_util.setup_key_and_note_from(interferometer_7, model)

    assert key == ("interferometer", "delaunay")
    assert "interferometer/delaunay_nn" in note

    assert setup_util.setup_key_from(interferometer_7, _parametric_model()) == (
        "interferometer",
        "mge",
    )


def test__setup_key_from__unsupported_dataset_raises():
    with pytest.raises(ValueError, match="Imaging or aa.Interferometer"):
        setup_util.setup_key_from(object(), _parametric_model())


def test__setup_input_from():
    assert setup_util.setup_input_from(None) is None
    assert setup_util.setup_input_from("auto") == "auto"
    assert setup_util.setup_input_from(" AUTO ") == "auto"

    setup = setup_util.setup_input_from("numba_cpu_sparse_fp64")

    assert isinstance(setup, aa.Setup)
    assert setup.setup_id == "numba_cpu_sparse_fp64"

    explicit = aa.Setup.from_setup_id("jax_gpu_dense_fp64")

    assert setup_util.setup_input_from(explicit) is explicit

    with pytest.raises(ValueError):
        setup_util.setup_input_from("not_a_setup")


def test__analysis__stores_setup_input(masked_imaging_7x7):
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    assert analysis.setup_input is None
    assert analysis.setup is None

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="auto", use_jax=False
    )

    assert analysis.setup_input == "auto"

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="numba_cpu_dense_fp64", use_jax=False
    )

    assert analysis.setup_input == aa.Setup.from_setup_id("numba_cpu_dense_fp64")


def test__use_jax_from__disable_jax_env(monkeypatch):
    monkeypatch.setenv("PYAUTO_DISABLE_JAX", "1")

    assert setup_util.use_jax_from(True) is False

    monkeypatch.delenv("PYAUTO_DISABLE_JAX")

    assert setup_util.use_jax_from(False) is False


def test__no_setup__dataset_and_backend_unchanged__would_choose_logged(
    masked_imaging_7x7, many_core, caplog
):
    model = _model_with_mesh(ag.mesh.RectangularUniform(shape=(3, 3)))

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)

    assert analysis.dataset is masked_imaging_7x7
    assert analysis.dataset.setup is None
    assert analysis._use_jax is False
    assert analysis.setup is None

    would_choose = [r.message for r in caplog.records if "auto would choose" in r.message]

    assert would_choose == [
        "Compute setup: not set (auto would choose numba · CPU · sparse operator · fp64; "
        'pass setup="auto")'
    ]
    # Nothing else of the setup block is logged when no setup was given.
    assert not [r for r in caplog.records if r.message.startswith(("Setup:", "Automatic"))]


def test__no_setup__save_attributes_writes_no_setup_json(
    masked_imaging_7x7, tmp_path
):
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    paths = af.DirectoryPaths(name="no_setup", path_prefix=str(tmp_path))
    analysis.save_attributes(paths=paths)

    assert (paths._files_path / "settings.json").exists()
    assert not (paths._files_path / "setup.json").exists()


def test__explicit_setup__save_attributes_writes_setup_json(
    masked_imaging_7x7, many_core, tmp_path
):
    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="numba_cpu_dense_fp64", use_jax=True
    )
    analysis.modify_before_fit(
        paths=af.DirectoryPaths(), model=_parametric_model()
    )

    paths = af.DirectoryPaths(name="explicit_setup", path_prefix=str(tmp_path))
    analysis.save_attributes(paths=paths)

    with open(paths._files_path / "setup.json") as f:
        setup_dict = json.load(f)

    assert setup_dict == {
        "setup_id": "numba_cpu_dense_fp64",
        "backend": "numba",
        "device": "cpu",
        "operator": "dense",
        "precision": "fp64",
        "transformer": None,
        "rule_id": None,
        "regime": "standard",
        "hardware_class": None,
        "decision_id": None,
        "extrapolated": False,
        "chosen_by": "explicit",
    }


def test__setup_banner_from():
    setup = aa.Setup.from_setup_id(
        "jax_gpu_dense_fp64",
        rule_id="imaging-rectangular-standard-gpu-a100",
        hardware_class="gpu_a100",
        decision_id="imaging-rectangular-standard-gpu-a100",
        extrapolated=False,
    )

    banner = setup_util.setup_banner_from(
        setup=setup,
        chosen_by="auto",
        environment=_environment(gpu=True, gpu_name="NVIDIA A100-SXM4-80GB"),
    )

    assert banner == "Setup:    JAX · GPU · dense · fp64   (rule imaging/rectangular)"

    extrapolated = aa.Setup.from_setup_id(
        "numba_cpu_sparse_fp64_wtilde",
        rule_id="interferometer-rectangular-standard-cpu-many-core",
        hardware_class="cpu_many_core",
        decision_id="interferometer-rectangular-standard-cpu-many-core",
        extrapolated=True,
    )

    banner = setup_util.setup_banner_from(
        setup=extrapolated, chosen_by="auto", environment=_environment(cores=8)
    )

    assert banner == (
        "Setup:    numba · CPU · sparse operator · fp64 · w-tilde   "
        "(rule interferometer/rectangular · extrapolated: 8 cores, rules measured on "
        "≥16-core nodes)"
    )


def test__setup_banner_from__extrapolated_reasons(monkeypatch):
    monkeypatch.delenv("PYAUTO_SETUP", raising=False)

    gpu_setup = aa.Setup.from_setup_id(
        "jax_gpu_dense_fp64",
        rule_id="imaging-rectangular-standard-gpu-a100",
        hardware_class="gpu_a100",
        decision_id="imaging-rectangular-standard-gpu-a100",
        extrapolated=True,
    )

    banner = setup_util.setup_banner_from(
        setup=gpu_setup,
        chosen_by="auto",
        environment=_environment(gpu=True, gpu_name="NVIDIA RTX 2060"),
    )

    assert banner == (
        "Setup:    JAX · GPU · dense · fp64   (rule imaging/rectangular · "
        "extrapolated: NVIDIA RTX 2060, rules measured on A100)"
    )

    # PYAUTO_SETUP=gpu on a machine with no GPU.
    monkeypatch.setenv("PYAUTO_SETUP", "gpu")
    banner = setup_util.setup_banner_from(
        setup=gpu_setup, chosen_by="auto", environment=_environment(cores=8)
    )
    assert banner.endswith("(rule imaging/rectangular · extrapolated: no GPU detected, "
                           "rules measured on A100)")
    monkeypatch.delenv("PYAUTO_SETUP")

    # A GPU machine whose likelihood has only a CPU rule.
    cpu_only = aa.Setup.from_setup_id(
        "numba_cpu_sparse_fp64",
        rule_id="datacube-delaunay-standard-cpu-many-core",
        hardware_class="cpu_many_core",
        decision_id="datacube-delaunay-standard-cpu-many-core",
        extrapolated=True,
    )
    banner = setup_util.setup_banner_from(
        setup=cpu_only,
        chosen_by="auto",
        environment=_environment(gpu=True, gpu_name="NVIDIA A100-SXM4-80GB"),
    )
    assert banner.endswith(
        "(rule datacube/delaunay · extrapolated: no GPU rule for this likelihood, "
        "the CPU rule is used)"
    )

    # Not extrapolated: no clause; a note is appended inside the parentheses.
    optimal = aa.Setup.from_setup_id(
        "numba_cpu_sparse_fp64",
        rule_id="imaging-rectangular-standard-cpu-many-core",
        hardware_class="cpu_many_core",
        decision_id="imaging-rectangular-standard-cpu-many-core",
        extrapolated=False,
    )
    banner = setup_util.setup_banner_from(
        setup=optimal,
        chosen_by="auto",
        environment=_environment(cores=64),
        note="no rule for imaging/delaunay_nn, using the nearest rule imaging/rectangular",
    )
    assert banner == (
        "Setup:    numba · CPU · sparse operator · fp64   (rule imaging/rectangular · "
        "no rule for imaging/delaunay_nn, using the nearest rule imaging/rectangular)"
    )


def test__setup_header_from__auto_explicit_and_env():
    setup = aa.Setup.from_setup_id("numba_cpu_sparse_fp64")

    assert setup_util.setup_header_from(setup=setup, chosen_by="auto") == (
        'Automatic compute setup (CPU/GPU choice from setup="auto"; override with '
        "PYAUTO_SETUP or setup=...):"
    )
    assert setup_util.setup_header_from(setup=setup, chosen_by="explicit") == (
        "Compute setup (set explicitly by setup=...):"
    )
    assert setup_util.setup_header_from(setup=setup, chosen_by="PYAUTO_SETUP") == (
        "Compute setup (set by PYAUTO_SETUP=numba_cpu_sparse_fp64):"
    )

    # Explicit and PYAUTO_SETUP setups name no rule.
    assert setup_util.setup_banner_from(setup=setup, chosen_by="explicit") == (
        "Setup:    numba · CPU · sparse operator · fp64"
    )


def test__setup_text_from__readable_tokens():
    text = setup_util.setup_text_from

    assert text(aa.Setup.from_setup_id("jax_cpu_na_fp64")) == "JAX · CPU · no operator · fp64"
    assert text(aa.Setup.from_setup_id("numpy_cpu_dense_mp")) == (
        "numpy · CPU · dense · mixed precision"
    )
    assert text(aa.Setup.from_setup_id("jax_gpu_sparse_fp32_nufft")) == (
        "JAX · GPU · sparse operator · fp32 · NUFFT"
    )


def _setup_block(caplog):
    messages = [r.message for r in caplog.records]
    start = next(
        i for i, m in enumerate(messages) if "ompute setup (" in m
    )
    return messages[start : start + 2]


def test__setup_header_and_line__logged_consecutively__auto_explicit_env(
    masked_imaging_7x7, many_core, caplog, monkeypatch
):
    model = _model_with_mesh(ag.mesh.RectangularUniform(shape=(3, 3)))

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto", use_jax=False)
    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)
    assert _setup_block(caplog) == [
        'Automatic compute setup (CPU/GPU choice from setup="auto"; override with '
        "PYAUTO_SETUP or setup=...):",
        "Setup:    numba · CPU · sparse operator · fp64   (rule imaging/rectangular)",
    ]
    caplog.clear()

    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="numba_cpu_dense_fp64", use_jax=False
    )
    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)
    assert _setup_block(caplog) == [
        "Compute setup (set explicitly by setup=...):",
        "Setup:    numba · CPU · dense · fp64",
    ]
    caplog.clear()

    monkeypatch.setenv("PYAUTO_SETUP", "numba_cpu_dense_fp64")
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto", use_jax=False)
    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)
    assert _setup_block(caplog) == [
        "Compute setup (set by PYAUTO_SETUP=numba_cpu_dense_fp64):",
        "Setup:    numba · CPU · dense · fp64",
    ]


def test__resolve_setup__log_banner_false__lines_kept_for_log_setup_banner(
    masked_imaging_7x7, many_core, caplog
):
    model = _model_with_mesh(ag.mesh.RectangularUniform(shape=(3, 3)))

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto", use_jax=False)

    with caplog.at_level(logging.INFO):
        analysis.resolve_setup(model=model, log_banner=False)

    assert not [r for r in caplog.records if "ompute setup" in r.message]

    with caplog.at_level(logging.INFO):
        analysis.log_setup_banner()
        analysis.log_setup_banner()  # logged once only

    messages = [r.message for r in caplog.records]
    assert len([m for m in messages if m.startswith("Automatic compute setup (")]) == 1
    assert len([m for m in messages if m.startswith("Setup:")]) == 1


def _setup_lines(caplog):
    return [
        r.message
        for r in caplog.records
        if r.message.startswith(("Automatic compute setup (", "Setup:"))
    ]


def test__print_vram_use__resolves_auto_setup_and_logs_banner_once(
    masked_imaging_7x7, many_core, caplog, monkeypatch, capsys
):
    monkeypatch.delenv("PYAUTO_SKIP_FIT_OUTPUT", raising=False)

    model = _model_with_mesh(ag.mesh.RectangularUniform(shape=(3, 3)))

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto", use_jax=True)

    assert analysis.setup is None

    with caplog.at_level(logging.INFO):
        analysis.print_vram_use(model=model, batch_size=2)

    # Resolved from the model before `is_jax` was read: a numba CPU setup, so no VRAM.
    assert analysis.setup.setup_id == "numba_cpu_sparse_fp64"
    assert analysis.is_jax is False
    assert "use_jax=False" in capsys.readouterr().out
    assert _setup_lines(caplog) == [
        'Automatic compute setup (CPU/GPU choice from setup="auto"; override with '
        "PYAUTO_SETUP or setup=...):",
        "Setup:    numba · CPU · sparse operator · fp64   (rule imaging/rectangular)",
    ]
    caplog.clear()

    # The fit then re-applies the same setup without logging it again.
    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=model)

    assert analysis.setup.setup_id == "numba_cpu_sparse_fp64"
    assert analysis.dataset.setup.setup_id == "numba_cpu_sparse_fp64"
    assert _setup_lines(caplog) == []


def test__prepare_for_model__no_setup_input_is_a_no_op(masked_imaging_7x7, many_core):
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    analysis.prepare_for_model(_parametric_model())

    assert analysis.setup is None
    assert analysis.dataset is masked_imaging_7x7


def test__resolve_setup__different_setup_is_logged_again(
    masked_imaging_7x7, many_core, caplog
):
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto", use_jax=False)

    analysis.prepare_for_model(_model_with_mesh(ag.mesh.RectangularUniform(shape=(3, 3))))
    assert analysis.setup.setup_id == "numba_cpu_sparse_fp64"
    caplog.clear()

    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_parametric_model())

    assert analysis.setup.setup_id == "jax_cpu_dense_fp64"
    assert len([m for m in _setup_lines(caplog) if m.startswith("Setup:")]) == 1


def test__model_analysis__modify_before_fit_resolves_inner_setup(
    masked_imaging_7x7, many_core
):
    model = _model_with_mesh(ag.mesh.RectangularUniform(shape=(3, 3)))

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto", use_jax=True)
    wrapper = analysis.with_model(model)

    returned = wrapper.modify_before_fit(paths=af.DirectoryPaths(), model=model)

    assert returned is wrapper
    assert wrapper.analysis.setup.setup_id == "numba_cpu_sparse_fp64"
    assert wrapper.is_jax is False


@pytest.mark.parametrize(
    "disable, reason", [(True, "JAX disabled"), (False, "JAX not installed")]
)
def test__setup_banner_from__jax_fallback_reports_numpy(monkeypatch, disable, reason):
    if disable:
        monkeypatch.setenv("PYAUTO_DISABLE_JAX", "1")
    else:
        monkeypatch.delenv("PYAUTO_DISABLE_JAX", raising=False)

    setup = aa.Setup.from_setup_id(
        "jax_gpu_dense_fp64",
        rule_id="imaging-mge-standard-gpu-a100",
        hardware_class="gpu_a100",
        decision_id="imaging-mge-standard-gpu-a100",
        extrapolated=False,
    )

    banner = setup_util.setup_banner_from(
        setup=setup,
        chosen_by="auto",
        environment=_environment(gpu=True, gpu_name="NVIDIA A100-SXM4-80GB"),
        use_jax=False,
    )

    assert banner == (
        "Setup:    numpy · CPU · dense · fp64   "
        f"(rule imaging/mge · designated JAX on GPU; {reason})"
    )

    # As designated when the backend resolved to JAX, or is not given.
    assert setup_util.setup_banner_from(
        setup=setup, chosen_by="explicit", use_jax=True
    ) == "Setup:    JAX · GPU · dense · fp64"
    assert setup_util.setup_text_from(setup) == "JAX · GPU · dense · fp64"


def test__disable_jax__setup_and_parallel_lines_report_numpy(
    masked_imaging_7x7, many_core, caplog, monkeypatch
):
    from autofit.non_linear.parallel.pool import resolve_number_of_cores

    monkeypatch.setenv("PYAUTO_DISABLE_JAX", "1")

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto", use_jax=False)

    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(paths=af.DirectoryPaths(), model=_parametric_model())

    assert analysis.setup.setup_id == "jax_cpu_dense_fp64"
    assert analysis.is_jax is False
    assert _setup_lines(caplog)[-1] == (
        "Setup:    numpy · CPU · dense · fp64   "
        "(rule imaging/mge · designated JAX; JAX disabled)"
    )

    resolution = resolve_number_of_cores(requested="auto", analysis=analysis)

    assert resolution.is_jax is False
    assert resolution.reason != "jax"
    assert "JAX" not in resolution.banner


# The default `setup="auto"` and its opt-outs (likelihood-lifecycle R6).


def test__default__neither_setup_nor_use_jax__auto_resolved_at_fit_start(
    masked_imaging_7x7, many_core, caplog
):
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7)

    assert analysis.setup_input == "auto"
    assert analysis.setup_defaulted is True
    assert analysis.setup is None

    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(
            paths=af.DirectoryPaths(),
            model=_model_with_mesh(ag.mesh.RectangularUniform(shape=(3, 3))),
        )

    assert analysis.setup.setup_id == "numba_cpu_sparse_fp64"
    assert analysis.setup_chosen_by == "auto"
    assert analysis._use_jax is False
    assert analysis.dataset.sparse_operator is not None
    assert _setup_block(caplog)[0].startswith("Automatic compute setup (")


def test__default__explicit_use_jax_false_opts_out(
    masked_imaging_7x7, many_core, caplog
):
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, use_jax=False)

    assert analysis.setup_input is None
    assert analysis.setup_defaulted is False

    with caplog.at_level(logging.INFO):
        analysis.modify_before_fit(
            paths=af.DirectoryPaths(),
            model=_model_with_mesh(ag.mesh.RectangularUniform(shape=(3, 3))),
        )

    assert analysis.setup is None
    assert analysis._use_jax is False
    assert analysis.dataset is masked_imaging_7x7
    assert [r.message for r in caplog.records if "auto would choose" in r.message]
    assert not [r for r in caplog.records if r.message.startswith("Automatic")]


def test__default__explicit_setup_none_opts_out_with_old_default_backend(
    masked_imaging_7x7,
):
    import importlib.util

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup=None)

    assert analysis.setup_input is None
    assert analysis.setup_defaulted is False
    assert analysis._use_jax is (importlib.util.find_spec("jax") is not None)


def test__default__explicit_setup_wins_over_use_jax(masked_imaging_7x7):
    analysis = ag.AnalysisImaging(
        dataset=masked_imaging_7x7, setup="auto", use_jax=False
    )

    assert analysis.setup_input == "auto"
    assert analysis.setup_defaulted is False


def test__default__no_rule__falls_back_to_constructor_backend(
    masked_imaging_7x7, many_core, monkeypatch, caplog
):
    def raise_key(self, model):
        raise ValueError("no rule")

    monkeypatch.setattr(ag.AnalysisImaging, "setup_key_and_note_from", raise_key)

    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7)

    with caplog.at_level(logging.WARNING):
        analysis.resolve_setup(model=_parametric_model())

    assert analysis.setup is None
    assert any("could not choose a setup" in r.message for r in caplog.records)

    # An explicit `setup="auto"` still raises.
    analysis = ag.AnalysisImaging(dataset=masked_imaging_7x7, setup="auto")

    with pytest.raises(ValueError, match="no rule"):
        analysis.resolve_setup(model=_parametric_model())


def test__default__sentinel_reads_as_auto_and_pickles():
    import inspect
    import pickle

    default = inspect.signature(ag.AnalysisImaging.__init__).parameters["setup"].default

    assert default == "auto"
    assert default is setup_util.SETUP_DEFAULT
    assert pickle.loads(pickle.dumps(default)) is setup_util.SETUP_DEFAULT


def test__default__analysis_pickles(masked_imaging_7x7):
    import pickle

    analysis = pickle.loads(pickle.dumps(ag.AnalysisImaging(dataset=masked_imaging_7x7)))

    assert analysis.setup_input == "auto"
    assert analysis.setup_defaulted is True
