"""
`AnalysisImagingJoint` — the **PyAutoFit** `Analysis` of one joint fit to several imaging datasets.

Exposures of one galaxy (and, with a `band_list`, several wavebands) are fitted by one likelihood, whose linear
parameters (linear light profile intensities, the pixelized reconstruction) are solved once for all datasets of a
band (`FitImagingJoint`). The model is one model per dataset, collected as:

    model = af.Collection(datasets=af.Collection(*[base.copy() for dataset in dataset_list]))

so priors are shared by identity, and dataset `i`'s instance is `instance.datasets[i]`.
"""

import logging
from typing import Hashable, List, Optional

import autofit as af
import autoarray as aa

from autogalaxy.analysis import setup_util
from autogalaxy.analysis.adapt_images.adapt_images import AdaptImages
from autogalaxy.analysis.analysis.analysis import Analysis
from autogalaxy.analysis.analysis.dataset import (
    AnalysisDataset,
    check_adapt_images_sky_frame_for,
    check_noise_covariance_matrix_for,
    check_psf_for,
    regularized_light_tag_from,
)
from autogalaxy.analysis.exceptions import FAILED_FIT_EXCEPTIONS, raise_fit_exception
from autogalaxy.cosmology.model import LensingCosmology
from autogalaxy.imaging.model.analysis import AnalysisImaging
from autogalaxy.imaging.model.analysis import dataset_hdu_list_from
from autogalaxy.imaging.model.joint.fit import FitImagingJoint
from autogalaxy.imaging.model.joint.model_check import band_list_from
from autogalaxy.imaging.model.joint.model_check import (
    band_reference_index_dict_from,
)
from autogalaxy.imaging.model.joint.model_check import cross_regularization_dict_from
from autogalaxy.imaging.model.joint.model_check import joint_model_check
from autogalaxy.imaging.model.joint.model_check import joint_solve_plan_from
from autogalaxy.imaging.model.joint.model_check import (
    joint_solve_plan_via_instance_from,
)
from autogalaxy.imaging.model.joint.result import ResultImagingJoint
from autogalaxy.imaging.model.joint.visualizer import VisualizerImagingJoint

logger = logging.getLogger(__name__)

logger.setLevel(level="INFO")

_FIT_IMAGING_JOINT_PYTREES_REGISTERED = False


class AnalysisImagingJoint(AnalysisDataset):
    Result = ResultImagingJoint
    Visualizer = VisualizerImagingJoint

    def __init__(
        self,
        dataset_list: List[aa.Imaging],
        band_list: Optional[List[Hashable]] = None,
        reference_index: int = 0,
        adapt_images_list: Optional[List[Optional[AdaptImages]]] = None,
        cosmology: LensingCosmology = None,
        settings: aa.Settings = None,
        setup=setup_util.SETUP_DEFAULT,
        use_jax: Optional[bool] = None,
        title_prefix: str = None,
        **kwargs,
    ):
        """
        Fits a galaxy model to several imaging datasets with one likelihood, solving the linear parameters of every
        dataset of a band together (`FitImagingJoint`).

        Use it for several exposures of one galaxy, each with its own PSF, noise map, mask and pixel offset
        (`dataset_model`), whose source is one reconstruction; and, with a `band_list`, for several wavebands whose
        reconstructions share one mesh but are solved independently. Compared with a `FactorGraphModel` of
        `AnalysisImaging` objects, the evidence counts the regularization and log determinant terms once, and every
        dataset maps onto one mesh, built and relocated once from the reference dataset.

        The model is one model per dataset with shared priors:

            per_dataset = [base.copy() for _ in dataset_list]
            per_dataset[1].dataset_model.grid_offset = ...  # per-dataset freedom
            model = af.Collection(datasets=af.Collection(*per_dataset))

        Before the fit (`modify_before_fit`) the setup is resolved once for every dataset, the model is checked
        (`joint_model_check`: R5.1 the reference dataset's grid transform is fixed, R5.2 the galaxy priors of a band
        are shared) and the static solve plan is built (`joint_solve_plan_from`).

        Parameters
        ----------
        dataset_list
            The imaging datasets fitted together.
        band_list
            The band (e.g. waveband name) of every dataset. Datasets of one band share their linear parameters;
            different bands are solved independently on the shared mesh. `None` puts every dataset in one band.
        reference_index
            The index of the reference dataset, which defines the frame every other dataset is registered to and
            supplies the mesh (from its mask and adapt images).
        adapt_images_list
            The adapt images of every dataset (`None` for a dataset without). The reference dataset's give the
            image-plane mesh grid; each band's reference dataset's give its adaptive regularization.
        cosmology
            The Cosmology assumed for this analysis.
        settings
            Settings controlling how the inversions are fitted, for example which linear algebra formalism is used.
        setup
            The compute setup (see `AnalysisImaging`), resolved once and applied to every dataset.
        use_jax
            Whether the likelihood is evaluated with JAX (see `AnalysisImaging`). Datasets are a Python loop inside
            the jitted likelihood.
        title_prefix
            A string added before the title of all figures output by visualization.
        """
        dataset_list = list(dataset_list)

        if len(dataset_list) == 0:
            raise aa.exc.DatasetException(
                "An AnalysisImagingJoint needs at least one dataset."
            )

        self.band_list = band_list_from(band_list, len(dataset_list))
        band_reference_index_dict_from(self.band_list, reference_index)

        adapt_images_list = (
            list(adapt_images_list)
            if adapt_images_list is not None
            else [None] * len(dataset_list)
        )

        if len(adapt_images_list) != len(dataset_list):
            raise aa.exc.DatasetException(
                f"An AnalysisImagingJoint of {len(dataset_list)} datasets was given an adapt_images_list of "
                f"{len(adapt_images_list)} entries."
            )

        super().__init__(
            dataset=dataset_list[reference_index],
            adapt_images=adapt_images_list[reference_index],
            cosmology=cosmology,
            settings=settings,
            title_prefix=title_prefix,
            use_jax=use_jax,
            setup=setup,
            **kwargs,
        )

        self.dataset_list = dataset_list
        self.adapt_images_list = adapt_images_list
        self.reference_index = reference_index
        self._mask_footprint_checked = False
        self.solve_plan = None

    @property
    def total_datasets(self) -> int:
        return len(self.dataset_list)

    def check_adapt_images_sky_frame(self):
        """
        Raise if any dataset's adapt images are in another sky frame than the dataset.
        """
        for dataset, adapt_images in zip(self.dataset_list, self.adapt_images_list):
            check_adapt_images_sky_frame_for(dataset=dataset, adapt_images=adapt_images)

    def check_psf(self, model: af.Collection):
        """
        Raise if the model of any dataset needs a PSF which that dataset does not have.
        """
        for index, (dataset, dataset_model) in enumerate(
            zip(self.dataset_list, getattr(model, "datasets", []))
        ):
            check_psf_for(
                dataset=dataset, model=dataset_model, name=f"dataset {index}"
            )

    def check_noise_covariance_matrix(self, model: af.Collection):
        """
        Raise if the model of any dataset has an inversion and that dataset has a noise covariance matrix.
        """
        for index, (dataset, dataset_model) in enumerate(
            zip(self.dataset_list, getattr(model, "datasets", []))
        ):
            check_noise_covariance_matrix_for(
                dataset=dataset, model=dataset_model, name=f"dataset {index}"
            )

    def identifier_tag_for_model(self, model: af.Collection) -> Optional[str]:
        """
        The tag of `regularized_light_tag_from` if any inversion of the fit has it, otherwise `None`.

        The datasets of a band have one inversion, and so have those of all bands if a cross regularization couples them.
        """
        is_coupled = getattr(model, "cross_regularization", None) is not None

        models_of_inversion = {}
        for band, dataset_model in zip(self.band_list, getattr(model, "datasets", [])):
            models_of_inversion.setdefault(None if is_coupled else band, []).append(
                dataset_model
            )

        for models in models_of_inversion.values():
            tag = regularized_light_tag_from(*models)
            if tag is not None:
                return tag

        return None

    def setup_key_and_note_from(self, model: af.Collection):
        """
        The rule key of `aa.Setup.auto`: `("multi_dataset", <mesh variant>)` when a rule exists for it, otherwise
        the key of the reference imaging dataset and the model, as for `AnalysisImaging`.
        """
        variant = setup_util.variant_from_model(model)

        if f"multi_dataset/{variant}" in setup_util._known_likelihoods():
            return ("multi_dataset", variant), None

        return setup_util.setup_key_and_note_from(dataset=self.dataset, model=model)

    def _apply_resolved_setup(self, setup: aa.Setup):
        """
        Apply the one resolved setup to every dataset (one backend for the whole likelihood) and check each.
        """
        if "_dataset_list_before_setup" not in self.__dict__:
            self._dataset_list_before_setup = list(self.dataset_list)

        self.dataset_list = [
            dataset.apply_setup(setup) for dataset in self.dataset_list
        ]

        for dataset in self.dataset_list:
            setup_util.check_setup_consistency(dataset=dataset, use_jax=self._use_jax)

        self.dataset = self.dataset_list[self.reference_index]

    def _undo_resolved_setup(self):
        original = self.__dict__.pop("_dataset_list_before_setup", None)
        if original is None:
            return

        self.dataset_list = original
        self.dataset = self.dataset_list[self.reference_index]

        for dataset in self.dataset_list:
            setup_util.check_setup_consistency(dataset=dataset, use_jax=self._use_jax)

        self._preload_grids()

    def _preload_grids(self):
        """
        Compute every dataset's grids once, before the fit.
        """
        for dataset in self.dataset_list:
            dataset.grids.lp
            dataset.grids.lp.over_sampled
            dataset.grids.lp.over_sampler
            dataset.grids.pixelization
            dataset.grids.pixelization.over_sampled
            dataset.grids.pixelization.over_sampler
            dataset.grids.blurring
            if dataset.grids.blurring is not None:
                dataset.grids.blurring.over_sampled
                dataset.grids.blurring.over_sampler
            dataset.grids.border_relocator

    def modify_before_fit(self, paths: af.DirectoryPaths, model: af.Collection):
        """
        Before the fit: resolve the setup once for every dataset, check the joint model (`joint_model_check`, R5.1
        and R5.2, and the mesh family) and build the static solve plan (`joint_solve_plan_from`), which fixes the
        route of the solve before any likelihood is evaluated.

        Parameters
        ----------
        paths
            The paths of the non-linear search's output.
        model
            The joint model, `af.Collection(datasets=af.Collection(*per_dataset_models))`.
        """
        self.check_psf(model=model)
        self.check_noise_covariance_matrix(model=model)
        self.check_adapt_images_sky_frame()

        self.resolve_setup(model=model, log_banner=False)

        joint_model_check(
            model=model, band_list=self.band_list, reference_index=self.reference_index
        )

        self.solve_plan = joint_solve_plan_from(
            model=model, band_list=self.band_list, reference_index=self.reference_index
        )

        self._preload_grids()

        Analysis.modify_before_fit(self, paths=paths, model=model)

        self.log_setup_banner()

        return self

    def log_likelihood_function(
        self, instance: af.ModelInstance, shared: Optional[aa.PreloadsImaging] = None
    ) -> float:
        """
        The figure of merit of the joint fit of `instance` to every dataset: its log evidence when the model has
        linear objects, otherwise its log likelihood.

        Parameters
        ----------
        instance
            The joint instance; `instance.datasets[i]` is dataset `i`'s.
        shared
            A mesh shared by another factor of a `FactorGraphModel` which leads it (`shared_state_from`), used in
            place of the reference dataset's.
        """
        if self._use_jax:
            return self.fit_from(instance=instance, preloads=shared).figure_of_merit

        try:
            return self.fit_from(instance=instance, preloads=shared).figure_of_merit
        except FAILED_FIT_EXCEPTIONS as e:
            raise_fit_exception(e)

    def shared_state_from(
        self, instance: af.ModelInstance
    ) -> Optional[aa.PreloadsImaging]:
        """
        The reference mesh of the joint fit as `aa.PreloadsImaging` (relocated once), so a `FactorGraphModel` in
        which this analysis leads shares it with its other factors. `None` if the model has no pixelization.
        """
        return self.fit_from(instance=instance).reference_preloads

    def galaxies_list_via_instance_from(self, instance: af.ModelInstance) -> List:
        """
        The galaxies of every dataset, from `instance.datasets[i]`.
        """
        return [
            self.galaxies_via_instance_from(instance=dataset_instance)
            for dataset_instance in instance.datasets
        ]

    def fit_from(
        self,
        instance: af.ModelInstance,
        preloads: Optional[aa.PreloadsImaging] = None,
    ) -> FitImagingJoint:
        """
        The joint fit of a model instance to every dataset.

        Parameters
        ----------
        instance
            The joint instance; `instance.datasets[i]` is dataset `i`'s.
        preloads
            A mesh to use in place of the reference dataset's (see `log_likelihood_function`).
        """
        if self._use_jax:
            self._register_fit_imaging_joint_pytrees()

        dataset_instance_list = list(instance.datasets)

        if len(dataset_instance_list) != self.total_datasets:
            raise aa.exc.DatasetException(
                f"The instance of an AnalysisImagingJoint has {len(dataset_instance_list)} datasets, but the "
                f"analysis has {self.total_datasets}."
            )

        solve_plan = self.solve_plan

        if solve_plan is None:
            solve_plan = joint_solve_plan_via_instance_from(
                instance=instance,
                band_list=self.band_list,
                reference_index=self.reference_index,
            )

        galaxies_list = []
        dataset_model_list = []
        adapt_images_list = []

        for dataset_instance, adapt_images in zip(
            dataset_instance_list, self.adapt_images_list
        ):
            galaxies = self.galaxies_via_instance_from(instance=dataset_instance)
            dataset_model = self.dataset_model_via_instance_from(
                instance=dataset_instance
            )

            if adapt_images is not None:
                adapt_images = adapt_images.updated_via_instance_from(
                    instance=dataset_instance,
                    dataset_model=dataset_model,
                    galaxies=galaxies,
                    xp=self._xp,
                )

            galaxies_list.append(galaxies)
            dataset_model_list.append(dataset_model)
            adapt_images_list.append(adapt_images)

        fit = FitImagingJoint(
            dataset_list=self.dataset_list,
            galaxies_list=galaxies_list,
            dataset_model_list=dataset_model_list,
            adapt_images_list=adapt_images_list,
            solve_plan=solve_plan,
            reference_index=self.reference_index,
            settings=self.settings,
            xp=self._xp,
            preloads=preloads,
            check_mask_footprint=not self._mask_footprint_checked,
            cross_regularization_list=list(
                cross_regularization_dict_from(instance).values()
            ),
        )

        self._mask_footprint_checked = True

        return fit

    @staticmethod
    def _register_fit_imaging_joint_pytrees() -> None:
        """
        Register `FitImagingJoint` (and everything `AnalysisImaging` registers for `FitImaging`) with JAX, so
        `jax.jit(fit_from)` can return it. The datasets, adapt images, settings, solve plan and preloads are
        constants of the analysis and ride as static data; the galaxies and dataset models are dynamic.
        """
        global _FIT_IMAGING_JOINT_PYTREES_REGISTERED
        if _FIT_IMAGING_JOINT_PYTREES_REGISTERED:
            return

        from autoarray.abstract_ndarray import register_instance_pytree

        AnalysisImaging._register_fit_imaging_pytrees()
        register_instance_pytree(aa.reg.ColourDifference)

        register_instance_pytree(
            FitImagingJoint,
            no_flatten=(
                "dataset_list",
                "adapt_images_list",
                "settings",
                "solve_plan",
                "reference_index",
                "use_jax",
                "_preloads",
            ),
        )

        _FIT_IMAGING_JOINT_PYTREES_REGISTERED = True

    def _adapt_images_by_prefix(self) -> dict:
        """
        The adapt images of every dataset, with the names that the aggregator loads those of a joint fit by.
        """
        return {
            f"dataset_{index}.": adapt_images
            for index, adapt_images in enumerate(self.adapt_images_list)
        }

    def save_attributes(self, paths: af.AbstractPaths):
        """
        Before the fit, save the settings, cosmology and setup (`AnalysisDataset.save_attributes`), every dataset
        as `dataset_<i>.fits` in the `image` folder (the layout `AnalysisImaging` uses for `dataset.fits`) and the
        band of every dataset as `band_list.json`, with the reference index, in the `files` folder.
        """
        super().save_attributes(paths=paths)

        for index, dataset in enumerate(self.dataset_list):
            hdu_list = dataset_hdu_list_from(dataset)

            dataset_path = paths.image_path / f"dataset_{index}.fits"

            if not dataset_path.exists():
                dataset_path.parent.mkdir(parents=True, exist_ok=True)
                hdu_list.writeto(dataset_path, overwrite=True)

            if isinstance(paths, af.DatabasePaths):
                for hdu in hdu_list:
                    if hdu.data is not None:
                        hdu.data = hdu.data.astype(">f8", copy=False)
                paths.save_fits(name=f"dataset_{index}", fits=hdu_list)

        paths.save_json(
            name="band_list",
            object_dict={
                "band_list": [
                    band if isinstance(band, (int, float, str)) else str(band)
                    for band in self.band_list
                ],
                "reference_index": self.reference_index,
            },
        )
