"""
`FitImagingJoint`: one fit of galaxies to several imaging datasets whose linear parameters are solved together.

Several exposures of one galaxy (at one wavelength) share one source reconstruction: rather than fitting each with
its own inversion and adding the evidences (which counts the regularization and log determinant terms once per
dataset and lets every dataset build its own, slightly different, mesh), every dataset's inversion is combined into
one `aa.JointInversion` and solved once. Each dataset keeps its own PSF, noise map, over sampling, mask, pixel offset
(`dataset_model`) and linear algebra formalism.

The pixelization mesh is built once, from the reference dataset's image-plane mesh grid, relocated once against the
reference dataset's border, and given to every dataset through `aa.PreloadsImaging`, so all datasets map onto
identical vertices.
"""

import functools
import warnings
from typing import Dict, Hashable, List, Optional

import numpy as np

import autoarray as aa

from autoarray.fit import fit_util
from autoarray.inversion.inversion.joint.view import InversionJointView

from autogalaxy.analysis.adapt_images.adapt_images import AdaptImages
from autogalaxy.galaxy.galaxies import Galaxies
from autogalaxy.galaxy.galaxy import Galaxy
from autogalaxy.galaxy.to_inversion import GalaxiesToInversion
from autogalaxy.imaging.fit_imaging import FitImaging
from autogalaxy.imaging.model.joint.model_check import (
    joint_solve_plan_via_key_list_list_from,
)
from autogalaxy.imaging.model.joint.model_check import linear_obj_key_list_from


class FitImagingJoint:
    def __init__(
        self,
        dataset_list: List[aa.Imaging],
        galaxies_list: List[List[Galaxy]],
        dataset_model_list: Optional[List[Optional[aa.DatasetModel]]] = None,
        adapt_images_list: Optional[List[Optional[AdaptImages]]] = None,
        solve_plan: Optional[aa.JointSolvePlan] = None,
        reference_index: int = 0,
        settings: aa.Settings = None,
        xp=np,
        preloads: Optional[aa.PreloadsImaging] = None,
        check_mask_footprint: bool = True,
        cross_regularization_list: Optional[List] = None,
    ):
        """
        Fits several imaging datasets with galaxies, solving the linear parameters (linear light profile intensities,
        pixelization fluxes) of all datasets together.

        The fit performs the following steps:

        1) Build the mesh of every pixelization once, from the reference dataset: its image-plane mesh grid (from
           its `adapt_images`), relocated against the border of its grid. This is held as an `aa.PreloadsImaging`
           (`reference_preloads`). If `preloads` with a mesh are passed (e.g. from another analysis leading a
           factor graph), that mesh is used instead.

        2) Fit every dataset with a `FitImaging` which maps its own grid onto that mesh: each dataset keeps its own
           PSF, noise map, mask and `dataset_model` (e.g. pixel offset to the reference frame).

        3) Combine every dataset's inversion into one `aa.JointInversion`, following `solve_plan`: datasets of one
           band share their linear parameters and are solved as one system; different bands are solved
           independently, or together if a cross regularization couples their sources.

        4) Give each dataset's `FitImaging` the view of the joint solution for it (`aa.InversionJointView`), so its
           model image, residuals and chi-squared use the joint solution (`fit_list`).

        5) Compute the joint figure of merit: the chi-squared and noise normalization summed over datasets, and the
           regularization and log determinant terms of the joint inversion, once:

           ln(evidence) = -0.5 * [sum_i chi_i^2 + s^T H s + ln(det(F + H)) - ln(det(H)) + sum_i noise_normalization_i]

        The `log_evidence` of a single dataset's fit in `fit_list` raises, because its regularization and log
        determinant terms belong to the joint fit.

        A rectangular mesh is built from the reference dataset's grid (and its adapt image, if it adapts to one). The
        coordinates of other datasets outside this mesh are moved to its edge.

        Parameters
        ----------
        dataset_list
            The imaging datasets which are fitted.
        galaxies_list
            The galaxies of every dataset. In a joint model these are instances of copies of one model, so the
            galaxies of one band have the same parameters.
        dataset_model_list
            The `aa.DatasetModel` of every dataset (e.g. its grid offset to the reference frame, its background sky).
            A fixed `flux_scale` other than one is passed to the joint inversion as that dataset's flux scale (it
            scales the linear model only, not ordinary light profiles).
        adapt_images_list
            The adapt images of every dataset. The reference dataset's give the image-plane mesh grid; each band's
            reference dataset's give its adaptive regularization.
        solve_plan
            Which linear objects of different datasets are the same, built from the model by
            `joint_solve_plan_from`. `None` puts every dataset in one band, keying linear objects by the index of
            their galaxy.
        reference_index
            The index of the reference dataset, whose frame and mesh every dataset uses.
        settings
            Settings controlling how the inversions are fitted, for example which linear algebra formalism is used.
        xp
            The array module (`numpy`, or `jax.numpy` for JAX).
        preloads
            A mesh computed elsewhere (`source_plane_mesh_grid` and `image_plane_mesh_grid`, lists with one grid per
            pixelization, relocated), used in place of the reference dataset's.
        check_mask_footprint
            Whether to warn when a dataset's mask extends beyond the reference dataset's. It is a dense distance
            computation, so `AnalysisImagingJoint` runs it on its first fit only, not on every likelihood call.
        cross_regularization_list
            The cross regularization (e.g. `aa.reg.ColourDifference`) of every coupling of the `solve_plan`, which
            draws the sources of different bands towards the same colour.
        """
        total_datasets = len(dataset_list)

        self.dataset_list = list(dataset_list)
        self.galaxies_list = [Galaxies(galaxies=galaxies) for galaxies in galaxies_list]
        self.dataset_model_list = (
            list(dataset_model_list)
            if dataset_model_list is not None
            else [None] * total_datasets
        )
        self.adapt_images_list = (
            list(adapt_images_list)
            if adapt_images_list is not None
            else [None] * total_datasets
        )
        self.reference_index = reference_index
        self.settings = settings or aa.Settings()
        self.use_jax = xp is not np
        self._preloads = preloads
        self.cross_regularization_list = list(cross_regularization_list or [])

        for name, values in (
            ("galaxies_list", self.galaxies_list),
            ("dataset_model_list", self.dataset_model_list),
            ("adapt_images_list", self.adapt_images_list),
        ):
            if len(values) != total_datasets:
                raise aa.exc.InversionException(
                    f"A FitImagingJoint of {total_datasets} datasets was given a {name} of {len(values)} entries."
                )

        if not 0 <= reference_index < total_datasets:
            raise aa.exc.InversionException(
                f"The reference_index {reference_index} of a FitImagingJoint is not the index of one of its "
                f"{total_datasets} datasets."
            )

        if solve_plan is None:
            solve_plan = joint_solve_plan_via_key_list_list_from(
                key_list_list=[
                    linear_obj_key_list_from(
                        galaxies=galaxies,
                        galaxy_path_list=list(range(len(galaxies))),
                        band=0,
                    )
                    for galaxies in self.galaxies_list
                ],
                band_list=[0] * total_datasets,
                reference_index=reference_index,
            )

        self.solve_plan = solve_plan

        if check_mask_footprint and not self.use_jax and total_datasets > 1:
            self._warn_if_mask_extends_beyond_reference()

    @property
    def _xp(self):
        if self.use_jax:
            import jax.numpy as jnp

            return jnp
        return np

    @property
    def total_datasets(self) -> int:
        return len(self.dataset_list)

    def _dataset_model_from(self, index: int) -> aa.DatasetModel:
        return self.dataset_model_list[index] or aa.DatasetModel()

    def _warn_if_mask_extends_beyond_reference(self):
        """
        Warn when a dataset's mask border, mapped into the reference frame by its `dataset_model`, lies more than one
        of its native pixels outside the reference dataset's mask.

        Points outside the reference footprint are still fitted (they map to the nearest mesh vertices), but the
        mesh is built from the reference mask, so the edge of the reconstruction is poorly constrained there. Masks
        should cover the same sky in the reference frame.
        """
        reference_dataset = self.dataset_list[self.reference_index]

        reference_grid = np.asarray(
            self._dataset_model_from(self.reference_index)
            .transformed_grid_from(
                grid=aa.Grid2D.from_mask(mask=reference_dataset.mask), xp=np
            )
            .array
        )

        for index, dataset in enumerate(self.dataset_list):
            if index == self.reference_index:
                continue

            border = np.asarray(
                self._dataset_model_from(index)
                .transformed_grid_from(grid=dataset.mask.derive_grid.border, xp=np)
                .array
            )

            if len(border) == 0:
                continue

            distance = np.sqrt(
                np.min(
                    np.sum(
                        (border[:, None, :] - reference_grid[None, :, :]) ** 2, axis=2
                    ),
                    axis=1,
                )
            )

            pixel_scale = float(np.max(dataset.mask.pixel_scales))

            if np.max(distance) > pixel_scale:
                warnings.warn(
                    f"The mask of dataset {index} of a FitImagingJoint extends {np.max(distance):.3f} arc-seconds "
                    f"beyond the mask of the reference dataset {self.reference_index} in the reference frame, more "
                    f"than one of its pixels ({pixel_scale}). The shared mesh is built from the reference mask, so "
                    f"the reconstruction is poorly constrained there. Use masks which cover the same sky."
                )

    def _fit_imaging_from(
        self,
        index: int,
        preloads: Optional[aa.PreloadsImaging] = None,
        dataset_index: Optional[int] = None,
    ) -> FitImaging:
        """
        The fit of the galaxies of dataset `index` to that dataset, or to dataset `dataset_index` if it is given.
        """
        if dataset_index is None:
            dataset_index = index

        return FitImaging(
            dataset=self.dataset_list[dataset_index],
            galaxies=self.galaxies_list[index],
            dataset_model=self.dataset_model_list[dataset_index],
            adapt_images=self.adapt_images_list[index],
            settings=self.settings,
            xp=self._xp,
            preloads=preloads,
        )

    @functools.cached_property
    def reference_preloads(self) -> Optional[aa.PreloadsImaging]:
        """
        The mesh every dataset maps onto, as `aa.PreloadsImaging`, or `None` if the galaxies have no pixelization.

        For every pixelization of the reference dataset's galaxies (in galaxy order), its image-plane mesh grid (from
        the reference `adapt_images`) is relocated once against the border of the reference dataset's grid, exactly
        as a single fit to that dataset relocates it, and marked as relocated
        (`source_plane_mesh_grid_relocated=True`) so no dataset relocates it again. In PyAutoGalaxy the source plane
        is the image plane, so the relocated grid is the source-plane mesh grid.

        A rectangular mesh has no image-plane mesh grid. It is overlaid once on the reference dataset's relocated grid
        and held as an `aa.RectangularSharedMesh`.

        If `preloads` with a `source_plane_mesh_grid` were passed to the fit, they are returned instead.
        """
        if (
            self._preloads is not None
            and self._preloads.source_plane_mesh_grid is not None
        ):
            return self._preloads

        reference_fit = self._fit_imaging_from(index=self.reference_index)

        galaxies = reference_fit.galaxies

        if not galaxies.galaxy_has_cls(cls=aa.Pixelization):
            return None

        to_inversion = GalaxiesToInversion(
            dataset=None,
            galaxies=galaxies,
            adapt_images=reference_fit.adapt_images,
            settings=self.settings,
            xp=self._xp,
        )

        border_relocator = (
            reference_fit.grids.border_relocator
            if self.settings.use_border_relocator
            else None
        )

        image_plane_mesh_grid_list = to_inversion.image_plane_mesh_grid_list

        source_plane_mesh_grid_list = []

        for pixelization, image_plane_mesh_grid, adapt_galaxy_image in zip(
            galaxies.cls_list_from(cls=aa.Pixelization),
            image_plane_mesh_grid_list,
            to_inversion.adapt_galaxy_image_list,
        ):
            source_plane_mesh_grid_list.append(
                pixelization.mesh.shared_mesh_grid_from(
                    border_relocator=border_relocator,
                    source_plane_data_grid=reference_fit.grids.pixelization,
                    source_plane_mesh_grid=image_plane_mesh_grid,
                    adapt_data=adapt_galaxy_image,
                    xp=self._xp,
                )
            )

        return aa.PreloadsImaging(
            image_plane_mesh_grid=image_plane_mesh_grid_list,
            source_plane_mesh_grid=source_plane_mesh_grid_list,
            source_plane_mesh_grid_relocated=True,
        )

    @property
    def flux_scale_list(self) -> Optional[List[float]]:
        """
        The fixed `flux_scale` of every dataset's `dataset_model`, or `None` when every one is one (which leaves
        the joint inversion exactly as without flux scales).
        """
        flux_scale_list = [
            getattr(self._dataset_model_from(index), "flux_scale", 1.0)
            for index in range(self.total_datasets)
        ]

        if all(
            isinstance(flux_scale, (int, float)) and flux_scale == 1.0
            for flux_scale in flux_scale_list
        ):
            return None

        return flux_scale_list

    @staticmethod
    def _dataset_inversion_from(fit: FitImaging) -> aa.AbstractInversion:
        """
        The dataset's own inversion of a fit.

        It is built through `galaxies_to_inversion`, not `fit.inversion`, so the fit's cached `inversion` is the joint
        view it is given afterwards, never the dataset's own solution.
        """
        return fit.galaxies_to_inversion.inversion

    @functools.cached_property
    def _fit_list_and_inversion(self):
        """
        Every dataset's `FitImaging`, on the shared mesh, and the joint inversion of their inversions, whose view
        for each dataset is then given to its fit.
        """
        preloads = self.reference_preloads

        fit_list = [
            self._fit_imaging_from(index=index, preloads=preloads)
            for index in range(self.total_datasets)
        ]

        if self.solve_plan is None:
            return fit_list, None

        inversion_list = [self._dataset_inversion_from(fit=fit) for fit in fit_list]

        inversion = aa.JointInversion(
            inversion_list=inversion_list,
            plan=self.solve_plan,
            flux_scale_list=self.flux_scale_list,
            cross_regularization_list=self.cross_regularization_list,
            xp=self._xp,
        )

        for fit, view in zip(fit_list, inversion.inversion_view_list):
            fit._inversion = view

        return fit_list, inversion

    @property
    def fit_list(self) -> List[FitImaging]:
        """
        The fit of every dataset, whose inversion is its view of the joint solution (`aa.InversionJointView`).

        Their model images, residuals and chi-squared are those of the joint solution. Their `log_evidence` raises:
        use the `log_evidence` of this joint fit.
        """
        return self._fit_list_and_inversion[0]

    def fit_on_dataset_from(self, index: int, dataset_index: int) -> FitImaging:
        """
        The galaxies of dataset `index`, with their joint solution, seen by dataset `dataset_index`.

        The images of this fit (e.g. its `galaxy_model_image_dict`) are on the grid of dataset `dataset_index`, in its
        frame and convolved with its PSF. They are evaluated from the model: light profiles on the grid, and a
        reconstruction through the mapper of the grid onto the shared mesh. Nothing is interpolated between images.

        It compares or combines the galaxies of different bands on one grid. A band has its own flux units, so this is
        not a fit to the data of dataset `dataset_index`: its residuals and chi-squared have no meaning. The units are
        those of the band's reconstruction, without the `flux_scale` of either dataset.

        Parameters
        ----------
        index
            The index of the dataset whose galaxies are evaluated.
        dataset_index
            The index of the dataset whose grid and PSF they are evaluated with.
        """
        fit = self._fit_imaging_from(
            index=index,
            preloads=self.reference_preloads,
            dataset_index=dataset_index,
        )

        if self.inversion is not None:
            fit._inversion = InversionJointView(
                inversion=self._dataset_inversion_from(fit=fit),
                reconstruction=self.fit_list[index].inversion.reconstruction,
            )

        return fit

    @property
    def model_data(self) -> List[aa.Array2D]:
        """
        The model image of every dataset, with the joint solution.
        """
        return [fit.model_data for fit in self.fit_list]

    @property
    def inversion(self) -> Optional[aa.JointInversion]:
        """
        The joint inversion of every dataset, or `None` if the galaxies have no linear objects.
        """
        return self._fit_list_and_inversion[1]

    @property
    def reference_fit(self) -> FitImaging:
        """
        The fit of the reference dataset.
        """
        return self.fit_list[self.reference_index]

    @property
    def preloads(self) -> Optional[aa.PreloadsImaging]:
        return self.reference_preloads

    @functools.cached_property
    def chi_squared(self) -> float:
        """
        The chi-squared of the joint solution, summed over datasets.
        """
        return sum(fit.chi_squared for fit in self.fit_list)

    @functools.cached_property
    def noise_normalization(self) -> float:
        """
        The noise normalization, summed over datasets.
        """
        return sum(fit.noise_normalization for fit in self.fit_list)

    @functools.cached_property
    def log_likelihood(self) -> float:
        """
        The log likelihood of the joint solution, -0.5 * (chi-squared + noise normalization), summed over datasets.
        """
        return fit_util.log_likelihood_from(
            chi_squared=self.chi_squared,
            noise_normalization=self.noise_normalization,
        )

    @functools.cached_property
    def log_evidence(self) -> Optional[float]:
        """
        The log Bayesian evidence of the joint fit, or `None` without an inversion:

        ln(evidence) = -0.5 * [sum_i chi_i^2 + s^T H s + ln(det(F + H)) - ln(det(H)) + sum_i noise_normalization_i]

        The regularization and log determinant terms are those of the joint inversion, counted once.
        """
        if self.inversion is None:
            return None

        return fit_util.log_evidence_from(
            chi_squared=self.chi_squared,
            regularization_term=self.inversion.regularization_term,
            log_curvature_regularization_term=self.inversion.log_det_curvature_reg_matrix_term,
            log_regularization_term=self.inversion.log_det_regularization_matrix_term,
            noise_normalization=self.noise_normalization,
        )

    @functools.cached_property
    def figure_of_merit(self) -> float:
        """
        The `log_evidence` if the fit has an inversion, otherwise the `log_likelihood`.
        """
        if self.inversion is not None:
            return self.log_evidence

        return self.log_likelihood

    @property
    def band_reconstruction_index_dict(self) -> Dict[Hashable, int]:
        """
        For every band of the solve plan, the index of the dataset representing it (its band reference).
        """
        if self.solve_plan is None:
            return {}

        band_index_dict = {}

        for key, index in self.solve_plan.representative_index_dict.items():
            band = key[0] if isinstance(key, tuple) else 0
            band_index_dict.setdefault(band, index)

        return band_index_dict

    @property
    def source_reconstruction_dict(self) -> Dict[Hashable, np.ndarray]:
        """
        The joint reconstruction of every band's pixelization(s) on the shared mesh, by band.

        A band with several pixelizations has their reconstructions concatenated, in galaxy order.
        """
        reconstruction_dict = {}

        for band, index in self.band_reconstruction_index_dict.items():
            view = self.fit_list[index].inversion
            mapper_list = view.cls_list_from(cls=aa.Mapper)

            if not mapper_list:
                continue

            reconstruction_dict[band] = self._xp.concatenate(
                [view.reconstruction_dict[mapper] for mapper in mapper_list]
            )

        return reconstruction_dict

    @property
    def model_obj_linear_light_profiles_to_light_profiles_list(self) -> List:
        """
        The galaxies of every dataset with their linear light profiles converted to ordinary light profiles whose
        `intensity` is the joint solution.
        """
        return [
            fit.model_obj_linear_light_profiles_to_light_profiles
            for fit in self.fit_list
        ]
