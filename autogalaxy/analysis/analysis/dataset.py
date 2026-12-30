import logging
import numpy as np
from typing import TYPE_CHECKING, Optional, Union

from autonerves.dictable import to_dict, output_to_json

import autofit as af
import autoarray as aa

from autogalaxy.analysis.adapt_images.adapt_images import AdaptImages
from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.analysis.analysis.analysis import Analysis
from autogalaxy.analysis.analysis.setup import AnalysisSetupMixin
from autogalaxy.analysis.result import ResultDataset
from autogalaxy.analysis import setup_util

if TYPE_CHECKING:
    from astropy.io.fits import HDUList

logger = logging.getLogger(__name__)

logger.setLevel(level="INFO")


# Whether a known sky frame changes a fit's identifier (``sky_frame_identifier_tag_from``). Off: the identifier of
# every fit is the one it had before sky frames existed, whatever frame its data loaded in, and a resume of output
# fitted in another frame is caught by PyAutoFit's resume likelihood check instead (human ruling 2026-12-14). The
# tagging code is kept, so switching this on restores per-frame identifiers, ``files/analysis_tag.json`` and the
# ``AnalysisTagMismatch`` refusal. A fit that already recorded a tag is still checked on rebuild
# (``agg_util.check_sky_frames_of_fit``).
SKY_FRAME_IN_IDENTIFIER = False


def sky_frame_tag_from(dataset) -> Optional[str]:
    """
    ``"sky_frame=<frame>"`` when ``dataset``'s sky frame is known, otherwise ``None``, whether or not the tag enters
    the fit identifier (``SKY_FRAME_IN_IDENTIFIER``). Used to check a fit that recorded a tag.
    """
    from autoarray.structures.arrays.orientation import SKY_FRAME_UNKNOWN

    sky_frame = getattr(dataset, "sky_frame", SKY_FRAME_UNKNOWN)

    if sky_frame == SKY_FRAME_UNKNOWN:
        return None

    return f"sky_frame={sky_frame}"


def sky_frame_identifier_tag_from(dataset) -> Optional[str]:
    """
    ``None`` while ``SKY_FRAME_IN_IDENTIFIER`` is off (the default): no fit identifier depends on the data's sky
    frame.

    When it is on, the fit identifier tag (``Analysis.identifier_tag``) of a fit to ``dataset``: ``"sky_frame=<frame>"`` when the
    dataset's sky frame is known (imaging resolved from its WCS by the default ``"wcs"`` load, or loaded with
    ``orientation="north_up"``), otherwise ``None``.

    ``None`` adds nothing to the identifier, so a fit to data of frame ``"unknown"`` (a file the library wrote, such
    as a simulated dataset, which loads as stored, or a ``"native"`` load) keeps exactly the identifier and output it
    had before frames existed. A known frame gives the fit its own identifier, records
    the tag in ``files/analysis_tag.json`` and refuses a resume of the same output with data in another frame
    (PyAutoFit ``AnalysisTagMismatch``). A dataset without a frame (point, weak, interferometer until north-up
    phase 2c) is untagged.
    """
    if not SKY_FRAME_IN_IDENTIFIER:
        return None

    return sky_frame_tag_from(dataset)


def dataset_sky_frame_list_from(dataset) -> list:
    """
    The sky frame (``PYFRAME``, see ``orientation.stamp_sky_frames``) of each HDU of an imaging ``dataset.fits``:
    mask, data, noise-map and PSF from their own provenance, and the over-sampling arrays (built on the data's grid)
    following the data. Unknown frames, and a dataset without a PSF, write no card, so a default-loaded dataset's file
    is unchanged.
    """
    from autoarray.structures.arrays.orientation import sky_frame_from

    data_sky_frame = sky_frame_from(dataset.data)

    return [
        sky_frame_from(dataset.mask),
        data_sky_frame,
        sky_frame_from(dataset.noise_map),
        sky_frame_from(None if dataset.psf is None else dataset.psf.kernel),
        data_sky_frame,
        data_sky_frame,
    ]


def _sky_frame_cards_from(hdu_list) -> list:
    """
    The ``PYFRAME`` card of each HDU of ``hdu_list`` (``None`` where there is none).
    """
    from autoarray.structures.arrays.orientation import SKY_FRAME_HEADER_KEY

    return [hdu.header.get(SKY_FRAME_HEADER_KEY) for hdu in hdu_list]


def _dataset_sky_frame_card_from(hdu_list) -> Optional[str]:
    """
    The ``PYFRAME`` card of the data HDU (the second, after the mask) of a ``dataset.fits`` ``hdu_list``: the sky
    frame of the dataset itself, ``None`` when it is unknown (every default load). The cards of other HDUs (e.g. a
    north-up PSF beside data of unknown frame) do not make the dataset's frame known.
    """
    from autoarray.structures.arrays.orientation import SKY_FRAME_HEADER_KEY

    if len(hdu_list) < 2:
        return None

    return hdu_list[1].header.get(SKY_FRAME_HEADER_KEY)


def _stale_dataset_fits(stored, hdu_list) -> bool:
    """
    Whether a stored ``dataset.fits`` (a path, or a database HDU list) records other sky frames than the dataset
    ``hdu_list`` about to be written: it was written by a fit to the data in another frame. A stored file that
    cannot be read is stale.

    Only called for a dataset in a known frame (``_dataset_sky_frame_card_from``), after the output was found to
    hold no fit, so a default-loaded resume never reads the stored dataset.
    """
    from astropy.io import fits

    cards = _sky_frame_cards_from(hdu_list)

    if isinstance(stored, fits.HDUList):
        return _sky_frame_cards_from(stored) != cards

    try:
        with fits.open(stored) as stored_list:
            return _sky_frame_cards_from(stored_list) != cards
    except OSError:
        return True


def _output_holds_fit(paths) -> bool:
    """
    Whether the output ``paths`` writes to, or the output of a search it is a sub-directory of (the analyses of a
    combined fit keep their datasets under the search's ``analyses/analysis_<i>``), holds a fit: samples, a
    search's internal state, a completed marker or a zip (PyAutoFit ``holds_prior_fit``), or for database paths a
    row that is complete or has samples. Only an output holding none of these is metadata-only.
    """
    for _ in range(16):
        if paths is None:
            return False
        if paths.holds_prior_fit() or paths.holds_prior_fit_in_archive():
            return True
        paths = getattr(paths, "parent", None)
    return True


def check_adapt_images_sky_frame_for(dataset, adapt_images):
    """
    Raise an ``AnalysisException`` when ``adapt_images`` are in another sky frame than ``dataset``.

    Adapt images are on a previous fit's data grid. If that fit's data was loaded in another frame (e.g.
    ``orientation="native"`` against north-up data now) their pixels run the other way, so the adaptive
    mesh and regularization would follow a mirrored image. Strict both ways: every adapt image
    (``orientation.sky_frame_from``) must be in the dataset's frame and every adapt image's mask (not only
    ``AdaptImages.mask``, the first, which the writers record for all of them) in the frame of the dataset's
    mask. Default-loaded data and adapt images (both ``"unknown"``) always pass.

    Used before a fit (``AnalysisDataset.check_adapt_images_sky_frame``) and by the aggregator before it rebuilds
    a fit from stored adapt images (``agg_util.check_sky_frames_of_fit``). Not checked for an interferometer
    dataset, whose frame is always ``"unknown"`` until a north-up import of its real-space mask exists (north-up
    phase 2c).
    """
    from autoarray.structures.arrays.orientation import sky_frame_from
    from autogalaxy import exc

    if adapt_images is None or isinstance(dataset, aa.Interferometer):
        return

    images = list((adapt_images.galaxy_image_dict or {}).values()) + list(
        (adapt_images.galaxy_name_image_dict or {}).values()
    )

    if not images:
        return

    pairs = [
        (
            "adapt images",
            {sky_frame_from(image) for image in images},
            dataset.sky_frame,
            "dataset",
        ),
        (
            "adapt masks",
            {sky_frame_from(getattr(image, "mask", None)) for image in images},
            sky_frame_from(dataset.mask),
            "dataset mask",
        ),
    ]

    for name, frames, expected, against in pairs:
        if frames != {expected}:
            raise exc.AnalysisException(
                f"The {name} are in sky frame {sorted(frames)} but the {against} is in sky frame "
                f"{expected!r}. Adapt images must come from a fit to the data loaded with the same "
                f"orientation (e.g. orientation='north_up' for both), or their pixels would run the other "
                f"way. Recompute them from a fit in this frame."
            )


def inversion_class_names_from(model) -> set:
    """
    The names of the classes in ``model`` which are fitted by an inversion: linear light profiles (also inside a
    ``Basis``) and pixelizations. They are found whether they are free, fixed or instances.
    """
    from autogalaxy.profiles.light.linear import LightProfileLinear

    classes = (LightProfileLinear, aa.Pixelization)

    return {
        component.cls.__name__
        for component in model.models_with_type(classes, include_zero_dimension=True)
    } | {
        type(component).__name__
        for _, component in model.attribute_tuples_with_type(
            classes, ignore_children=False
        )
    }


REGULARIZED_LIGHT_TAG = "evidence=regularized_light"


def regularized_light_tag_from(*models) -> Optional[str]:
    """
    The identifier tag (``Analysis.identifier_tag_for_model``) of ``models`` which are fitted with one inversion, if its
    log evidence was wrong up to December 2026, otherwise ``None``.

    The evidence left out the regularization of a ``Basis`` of linear light profiles (e.g. an MGE) if the model also had
    a pixelization and linear light without a regularization. With the tag, a finished fit of such a model has another
    identifier and runs again, instead of being loaded with the wrong evidence. No other identifier changes.

    Parameters
    ----------
    models
        The models whose linear objects are in the inversion: that of the fitted dataset, or those of all datasets which
        are solved together. They may be instances, and their components are found whether they are free, fixed or
        instances.
    """
    from autofit.mapper.model import path_instances_of_class
    from autogalaxy.galaxy.galaxy import Galaxy
    from autogalaxy.profiles.basis import Basis
    from autogalaxy.profiles.light.linear import LightProfileLinear

    basis_list = [
        basis
        for model in models
        for _, basis in path_instances_of_class(model, cls=Basis)
    ] + [
        basis
        for model in models
        if isinstance(model, af.AbstractPriorModel)
        for basis in model.models_with_type(Basis, include_zero_dimension=True)
    ]

    # Few models have one, and only for these is an instance made.
    if all(getattr(basis, "regularization", None) is None for basis in basis_list):
        return None

    instances = [
        (
            model.instance_from_prior_medians(ignore_assertions=True)
            if isinstance(model, af.AbstractPriorModel)
            else model
        )
        for model in models
    ]

    regularizations = []
    has_pixelization = False

    for _, galaxy in path_instances_of_class(
        instances, cls=Galaxy, ignore_children=True
    ):
        has_pixelization |= galaxy.has(cls=aa.Pixelization)

        regularizations += [
            light_profile.regularization
            for light_profile in galaxy.cls_list_from(cls=LightProfileLinear)
        ]
        regularizations += [
            basis.regularization
            for basis in galaxy.cls_list_from(cls=Basis)
            if any(
                isinstance(light_profile, LightProfileLinear)
                for light_profile in basis.light_profile_list
            )
        ]

    is_regularized = [regularization is not None for regularization in regularizations]

    if has_pixelization and any(is_regularized) and not all(is_regularized):
        return REGULARIZED_LIGHT_TAG

    return None


def check_noise_covariance_matrix_for(dataset, model, name: str = "dataset"):
    """
    Raise an ``AnalysisException`` if ``dataset`` has a noise covariance matrix and ``model`` has a linear light
    profile or a pixelization, whose inversion assumes that the noise of every datum is independent.

    It is called before the fit starts, for the reason given in ``check_psf_for``.
    """
    from autogalaxy import exc

    if getattr(dataset, "noise_covariance_matrix", None) is None:
        return

    names = inversion_class_names_from(model=model)

    if names:
        raise exc.AnalysisException(
            f"The model of the {name} has linear light profiles or a pixelization ({', '.join(sorted(names))}), "
            f"which cannot be fitted to a dataset with a `noise_covariance_matrix`. Use standard light profiles, "
            f"whose intensity is a free parameter (e.g. `lp.Sersic` instead of `lp_linear.Sersic`), or a dataset "
            f"with only a noise-map."
        )


def check_psf_for(dataset, model, name: str = "dataset"):
    """
    Raise an ``AnalysisException`` if ``dataset`` is imaging without a PSF and ``model`` has a linear light profile
    (also inside a ``Basis``) or a pixelization, whose inversion needs a PSF. For any other model of such a dataset,
    log that its images are not convolved.

    It is called before the fit starts, because without JAX an error of the likelihood only makes the search draw
    another sample, so the search would never end.

    Parameters
    ----------
    dataset
        The dataset that is fitted. One which has a PSF, or is not imaging, always passes.
    model
        The model fitted to the dataset. Its components are found whether they are free, fixed or instances.
    name
        How the messages refer to the dataset, e.g. its index in a joint fit.
    """
    from autogalaxy import exc

    if not isinstance(dataset, aa.Imaging) or dataset.psf is not None:
        return

    names = inversion_class_names_from(model=model)

    if names:
        pixel_scales = dataset.pixel_scales
        if len(set(pixel_scales)) == 1:
            pixel_scales = pixel_scales[0]

        raise exc.AnalysisException(
            f"The model of the imaging {name} has linear light profiles or a pixelization "
            f"({', '.join(sorted(names))}), which cannot be fitted to imaging without a PSF. Give the dataset a PSF "
            f"(the `psf` input of `Imaging`, or `psf_path` of `Imaging.from_fits`), or use standard light profiles, "
            f"whose intensity is a free parameter (e.g. `lp.Sersic` instead of `lp_linear.Sersic`). To fit without "
            f"blurring, use `Convolver.no_blur(pixel_scales={pixel_scales})` as the PSF."
        )

    logger.info(
        f"The imaging {name} has no PSF, so the images of the model are not convolved."
    )


class AnalysisDataset(AnalysisSetupMixin, Analysis):
    # Lensing latents (e.g. effective Einstein radius via
    # `LensCalc.einstein_radius_jit_from`) call into `jax_zero_contour.ZeroSolver`,
    # which upstream documents as incompatible with `jax.vmap` (uses
    # `jax.lax.cond` / `jax.lax.while_loop` for early termination). Override
    # the PyAutoFit default from "vmap" to per-sample "jit" so the JIT cache
    # is reused across samples without invoking vmap on the inner zero-contour
    # primitives.
    LATENT_BATCH_MODE = "jit"

    def __init__(
        self,
        dataset: Union[aa.Imaging, aa.Interferometer],
        adapt_images: Optional[AdaptImages] = None,
        cosmology: LensingCosmology = None,
        settings: aa.Settings = None,
        title_prefix: str = None,
        use_jax: Optional[bool] = None,
        setup=setup_util.SETUP_DEFAULT,
        **kwargs,
    ):
        """
        Fits a galaxy model to a dataset via a non-linear search. This is the constructor of every such analysis, e.g.
        `AnalysisImaging` for imaging data and `AnalysisInterferometer` for interferometer data.

        This class stores the settings used to perform the model-fit for certain components of the model (e.g. a
        pixelization or inversion), the Cosmology used for the analysis and adapt images used for certain model
        classes.

        If you write a subclass whose own arguments change the likelihood or the model images, override
        `identifier_tag` to name their values. Otherwise the same model fitted with another value has the same output
        folder, where the finished fit, and the adapt images and positions cached from it, are those of the old value:

            class AnalysisScaled(ag.AnalysisImaging):
                def __init__(self, noise_factor, **kwargs):
                    super().__init__(**kwargs)
                    self.noise_factor = noise_factor

                def identifier_tag(self):
                    tags = [super().identifier_tag(), f"noise_factor={self.noise_factor}"]
                    return ",".join(tag for tag in tags if tag is not None)

        The datasets of a `FactorGraphModel` must all have the same tag.

        Parameters
        ----------
        dataset
            The dataset that the model is fitted to: an `Imaging` or `Interferometer` dataset, matching the analysis.
        adapt_images
            The adapt-model image and galaxies images of a previous result in a model-fitting pipeline, which are
            used by certain classes for adapting the analysis to the properties of the dataset.
        cosmology
            The Cosmology assumed for this analysis.
        settings
            Settings controlling how an inversion is fitted during the model-fit, for example which linear algebra
            formalism is used.
        title_prefix
            A string that is added before the title of all figures output by visualization, for example to
            put the name of the dataset and galaxy in the title.
        use_jax
            Whether the likelihood is evaluated with JAX. Passing it with no `setup` opts out of `setup="auto"`:
            the backend is `use_jax`, as with `setup=None`. With a `setup` it is only the backend before the
            setup is resolved, which then sets the backend.
        setup
            The compute setup of the likelihood (backend, device, operator, precision, transformer): `"auto"`,
            `None`, an `aa.Setup` or a setup_id string such as `"numba_cpu_sparse_fp64"`. It is resolved in
            `modify_before_fit`, because the rule key needs the model (pixelization mesh or MGE):

            - `"auto"` (the default when neither `setup` nor `use_jax` is passed): `aa.Setup.auto` chooses the
              designated setup for the likelihood and hardware (`PYAUTO_SETUP=<setup_id>` overrides it).
            - `None`, or an explicit `use_jax` with no `setup`: the manual opt-out; nothing changes and one log
              line reports what `"auto"` would choose.
            - An `aa.Setup` or setup_id string: that setup is used as given.

            A resolved setup sets the analysis backend, is applied to the dataset (`dataset.apply_setup`),
            checked for an operator / backend mismatch, pins the thread pools, is logged as a banner line and
            is written to `files/setup.json`.
        """
        setup, use_jax, setup_defaulted = setup_util.setup_and_use_jax_from(
            setup=setup, use_jax=use_jax
        )

        super().__init__(
            cosmology=cosmology,
            use_jax=use_jax,
            **kwargs,
        )

        self._init_setup(setup, setup_defaulted=setup_defaulted)

        self.dataset = dataset
        self.adapt_images = adapt_images

        self.settings = settings or aa.Settings()

        self.title_prefix = title_prefix

    def identifier_tag(self) -> Optional[str]:
        """
        ``None`` by default, so the identifier does not depend on the data's sky frame; ``"sky_frame=<frame>"`` for
        a known frame when ``SKY_FRAME_IN_IDENTIFIER`` is on (see ``sky_frame_identifier_tag_from``).
        """
        return sky_frame_identifier_tag_from(self.dataset)

    def identifier_tag_for_model(self, model: af.Collection) -> Optional[str]:
        """
        A tag for the models whose log evidence was corrected (see ``regularized_light_tag_from``), otherwise ``None``.
        """
        return regularized_light_tag_from(model)

    def check_adapt_images_sky_frame(self):
        """
        Raise an ``AnalysisException`` when the adapt images are in another sky frame than the dataset
        (``check_adapt_images_sky_frame_for``).
        """
        check_adapt_images_sky_frame_for(dataset=self.dataset, adapt_images=self.adapt_images)

    def check_psf(self, model: af.Collection):
        """
        Raise an ``AnalysisException`` when the model needs a PSF but the dataset has none (``check_psf_for``).
        """
        check_psf_for(dataset=self.dataset, model=model)

    def check_noise_covariance_matrix(self, model: af.Collection):
        """
        Raise an ``AnalysisException`` when the model has an inversion but the dataset has a noise covariance matrix
        (``check_noise_covariance_matrix_for``).
        """
        check_noise_covariance_matrix_for(dataset=self.dataset, model=model)

    def modify_before_fit(self, paths: af.DirectoryPaths, model: af.Collection):
        """
        This function is called immediately before the non-linear search begins and performs final tasks and checks
        before it begins.

        This function checks that the adapt-dataset is consistent with previous adapt-datasets if the model-fit is
        being resumed from a previous run, and it visualizes objects which do not change throughout the model fit
        like the dataset.

        Parameters
        ----------
        paths
            The paths object which manages all paths, e.g. where the non-linear search outputs are stored,
            visualization and the pickled objects used by the aggregator output by this function.
        model
            The model object, which includes model components representing the galaxies that are fitted to
            the imaging data.
        """

        # The setup is resolved first: applying it may rebuild the dataset, so the grids below are
        # preloaded on the dataset the likelihood will use. Its log lines are kept until the end, so
        # anything the preloading warns comes before them and they sit with the fit's `Parallel:` /
        # `Estimate:` lines.

        self.check_psf(model=model)
        self.check_noise_covariance_matrix(model=model)
        self.check_adapt_images_sky_frame()

        self.resolve_setup(model=model, log_banner=False)

        self._preload_grids()

        super().modify_before_fit(paths=paths, model=model)

        self.log_setup_banner()

        return self

    def _preload_grids(self):
        """
        Compute the dataset's grids once, before the fit, so repeated likelihood calls are fast.
        """
        self.dataset.grids.lp
        self.dataset.grids.lp.over_sampled
        self.dataset.grids.lp.over_sampler

        self.dataset.grids.pixelization
        self.dataset.grids.pixelization.over_sampled
        self.dataset.grids.pixelization.over_sampler

        self.dataset.grids.blurring

        if self.dataset.grids.blurring is not None:

            self.dataset.grids.blurring.over_sampled
            self.dataset.grids.blurring.over_sampler

        self.dataset.grids.border_relocator

    @staticmethod
    def _setup_environment():
        """
        The detected hardware (`autonerves.environment.Environment`), or `None` if detection fails
        (kept for backwards compatibility; see `setup_util.setup_environment`).
        """
        return setup_util.setup_environment()

    def setup_key_and_note_from(self, model: af.Collection):
        """
        The `(dataset_type, variant)` rule key of `aa.Setup.auto` for this analysis's dataset and the
        model (see `setup_util.setup_key_and_note_from`), plus a note when the nearest rule was used.
        """
        return setup_util.setup_key_and_note_from(dataset=self.dataset, model=model)

    def _apply_resolved_setup(self, setup: aa.Setup):
        """
        Apply the resolved setup to the dataset (`dataset.apply_setup`), which attaches the operator it
        names, then check the operator against the setup and the resolved backend with the inversion
        factory's check, so a mismatch raises an `InversionException` here rather than rejecting every
        sample. Called by `resolve_setup` (`AnalysisSetupMixin`) after `_use_jax` is set.
        """
        # The dataset as given, before any setup is applied, so `_undo_resolved_setup` can restore it.
        if "_dataset_before_setup" not in self.__dict__:
            self._dataset_before_setup = self.dataset

        self.dataset = self.dataset.apply_setup(setup)

        setup_util.check_setup_consistency(dataset=self.dataset, use_jax=self._use_jax)

    def _undo_resolved_setup(self):
        """
        Restore the dataset as it was given, before `_apply_resolved_setup` attached the operator the
        resolved setup named (`adopt_backend`, when a `FactorGraphModel` moves this analysis onto its shared
        backend), check it against the new backend and preload its grids.
        """
        original = self.__dict__.pop("_dataset_before_setup", None)
        if original is None:
            return

        self.dataset = original

        setup_util.check_setup_consistency(dataset=self.dataset, use_jax=self._use_jax)

        self._preload_grids()

    @staticmethod
    def _save_dataset_fits(paths: af.AbstractPaths, hdu_list: "HDUList") -> None:
        """
        Save the dataset for directory and database aggregators.

        An existing dataset (a resume) is kept, as before. The one exception is a stale dataset in a metadata-only
        output: an untagged fit interrupted after writing it, before its search held any fit, then started again in
        the same identifier-free output by an analysis whose dataset is in a known frame (an allowed
        untagged-to-tagged start, see PyAutoFit ``AbstractPaths.check_analysis_tag``). Its dataset records other
        sky frames (``PYFRAME``) and is replaced, or the aggregator would rebuild the old pixels. It is replaced
        only when:

        - the incoming dataset's own frame (its data HDU) is known: a dataset of unknown frame (every default load)
          never reads or rewrites what is stored, whatever the cards of its other HDUs;
        - the store holding it holds no fit (``_output_holds_fit``), so a dataset beside samples is never
          rewritten;
        - and its cards differ from the incoming ones.

        Each store decides for itself: directory paths replace the ``image/dataset.fits`` file; database paths
        replace the row's ``dataset`` HDU list and never rewrite an existing file in the directory, which may
        belong to a directory fit sharing the output.
        """
        is_database = isinstance(paths, af.DatabasePaths)
        frame_known = _dataset_sky_frame_card_from(hdu_list) is not None

        dataset_path = paths.image_path / "dataset.fits"
        if not dataset_path.exists() or (
            frame_known
            and not is_database
            and not _output_holds_fit(paths)
            and _stale_dataset_fits(dataset_path, hdu_list)
        ):
            hdu_list.writeto(dataset_path, overwrite=True)

        if is_database:
            # Only the names are inspected unless the incoming frame is known, as before frames existed: a default
            # resume never loads the stored HDU data.
            stored = [fits for fits in paths.fit.fits if fits.name == "dataset"]
            if stored and (
                not frame_known
                or _output_holds_fit(paths)
                or not _stale_dataset_fits(stored[0].value, hdu_list)
            ):
                return
            # PyAutoFit reloads database HDU data as big-endian float64.
            for hdu in hdu_list:
                if hdu.data is not None:
                    hdu.data = hdu.data.astype(">f8", copy=False)
            paths.save_fits(name="dataset", fits=hdu_list)

    def _adapt_images_by_prefix(self) -> dict:
        """
        The adapt images that ``_save_adapt_images_to_database`` stores, by the prefix of the names they get.
        """
        return {"": self.adapt_images}

    def _save_adapt_images_to_database(self, paths: af.AbstractPaths):
        """
        Store the adapt images in the row of a fit which is written to a database, or an aggregator could not rebuild
        a fit whose mesh or regularization uses them.

        Directory paths need nothing here: the aggregator, and the scraper of a database, read the FITS files which
        the visualizer writes to the ``image`` folder.

        As for the dataset, those beside a fit (e.g. of a resumed search) are kept.
        """
        if not isinstance(paths, af.DatabasePaths):
            return

        from autogalaxy.galaxy.plot.adapt_plots import adapt_images_hdu_list_dict_from

        for prefix, adapt_images in self._adapt_images_by_prefix().items():
            if adapt_images is None:
                continue

            for name, hdu_list in adapt_images_hdu_list_dict_from(adapt_images).items():
                name = f"{prefix}{name}"

                if any(fits.name == name for fits in paths.fit.fits) and (
                    _output_holds_fit(paths)
                ):
                    continue

                # PyAutoFit reloads database HDU data as big-endian float64.
                for hdu in hdu_list:
                    if hdu.data is not None:
                        hdu.data = hdu.data.astype(">f8", copy=False)

                paths.save_fits(name=name, fits=hdu_list)

    def save_attributes(self, paths: af.DirectoryPaths):
        """
        Before the model-fit via the non-linear search begins, this routine saves attributes of the `Analysis` object
        to the `files` folder such that they can be loaded after the analysis using PyAutoFit's database and aggregator
        tools.

        For this analysis the following are output:

        - The settings associated with the inversion.
        - The settings associated with the pixelization.
        - The Cosmology.
        - The resolved compute setup (`setup.json`), when a `setup` was given.

        The dataset itself is output as `dataset.fits` to the `image` folder by the `save_attributes` method of
        each dataset-specific subclass (e.g. `AnalysisImaging`), with the mask in its `PrimaryHDU`.
        Database paths also register the dataset FITS with the search's database fit.

        The following .fits files are also output via the plotter interface:

        - The adapt image's model image and galaxy images, if used. Database paths register them with the
          search's database fit here.

        It is common for these attributes to be loaded by many of the template aggregator functions given in the
        `aggregator` modules. For example, when using the database tools to reperform a fit, this will by default
        load the dataset, settings and other attributes necessary to perform a fit using the attributes output by
        this function.

        Parameters
        ----------
        paths
            The paths object which manages all paths, e.g. where the non-linear search outputs are stored,
            visualization, and the pickled objects used by the aggregator output by this function.
        """
        paths.save_json(
            name="settings",
            object_dict=to_dict(self.settings),
        )
        paths.save_json(
            name="cosmology",
            object_dict=to_dict(self.cosmology),
        )

        self.save_setup(paths=paths)

        self._save_adapt_images_to_database(paths=paths)

    def save_results(self, paths: af.DirectoryPaths, result: ResultDataset):
        """
        At the end of a model-fit, this routine saves attributes of the `Analysis` object to the `files`
        folder such that they can be loaded after the analysis using PyAutoFit's database and aggregator tools.

        For this analysis it outputs the following:

        - The maximum log likelihood galaxies of the fit.

        Parameters
        ----------
        paths
            The paths object which manages all paths, e.g. where the non-linear search outputs are stored,
            visualization and the pickled objects used by the aggregator output by this function.
        result
            The result of a model fit, including the non-linear search, samples and maximum likelihood tracer.
        """
        try:
            output_to_json(
                obj=result.max_log_likelihood_galaxies,
                file_path=paths._files_path / "galaxies.json",
            )
        except (AttributeError, af.exc.SamplesException, af.exc.FitException) as e:
            # Building the galaxies requires materializing the maximum log likelihood
            # sample as a model instance, which the model may reject (e.g. `ell_comps`
            # outside the unit disk). Writing an extra output file must never kill a
            # completed fit before `paths.completed()` is called (PyAutoFit #1535), so
            # the failure is logged and the fit finishes without `galaxies.json`.
            logger.warning(
                f"The maximum log likelihood galaxies could not be written to "
                f"galaxies.json, the model-fit is otherwise unaffected:\n{e}"
            )

    def adapt_images_via_instance_from(
        self,
        instance: af.ModelInstance,
        dataset_model: Optional[aa.DatasetModel] = None,
        galaxies=None,
        xp=np,
    ) -> AdaptImages:
        try:
            return self.adapt_images.updated_via_instance_from(
                instance=instance,
                dataset_model=dataset_model,
                galaxies=galaxies,
                xp=xp,
            )
        except AttributeError:
            pass
