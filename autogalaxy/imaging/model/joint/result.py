from typing import Dict, Hashable, List, Optional

import numpy as np

import autoarray as aa

from autoarray.structures.arrays.orientation import rows_native_from

from autogalaxy import exc
from autogalaxy.analysis.adapt_images.adapt_images import AdaptImages
from autogalaxy.analysis.adapt_images.adapt_images import _with_rows_native
from autogalaxy.analysis.adapt_images.adapt_images import galaxy_name_key_from
from autogalaxy.analysis.adapt_images.adapt_images import soft_snr_maps_from
from autogalaxy.analysis.result import Result
from autogalaxy.galaxy.galaxy import Galaxy
from autogalaxy.imaging.fit_imaging import FitImaging
from autogalaxy.imaging.model.joint.fit import FitImagingJoint
from autogalaxy.imaging.model.joint.model_check import band_reference_index_dict_from


class ResultImagingJoint(Result):
    """
    The result of a joint fit to several imaging datasets (`AnalysisImagingJoint`).
    """

    @property
    def max_log_likelihood_fit(self) -> FitImagingJoint:
        """
        The `FitImagingJoint` of the maximum log likelihood model to every dataset.
        """
        return self.analysis.fit_from(instance=self.instance)

    @property
    def fit_list(self) -> List[FitImaging]:
        """
        The fit of the maximum log likelihood model to every dataset, each with the joint solution.
        """
        return self.max_log_likelihood_fit.fit_list

    @property
    def max_log_likelihood_galaxies_list(self) -> List[List[Galaxy]]:
        """
        The maximum log likelihood galaxies of every dataset, with linear light profiles converted to ordinary light
        profiles whose `intensity` is the joint solution.
        """
        return (
            self.max_log_likelihood_fit.model_obj_linear_light_profiles_to_light_profiles_list
        )

    @property
    def max_log_likelihood_galaxies(self) -> List[Galaxy]:
        """
        The maximum log likelihood galaxies of the reference dataset.
        """
        return self.max_log_likelihood_galaxies_list[self.analysis.reference_index]

    @property
    def source_reconstruction_dict(self) -> Dict[Hashable, np.ndarray]:
        """
        The joint reconstruction of every band on the shared mesh, by band.
        """
        return self.max_log_likelihood_fit.source_reconstruction_dict

    @property
    def adapt_images_list(self) -> List[AdaptImages]:
        """
        Adapt images for every dataset, from its fit with the joint solution: the model image of every galaxy, by
        the galaxy's path in the model (e.g. `"('galaxies', 'source')"`).
        """
        adapt_images_list = []

        for dataset_instance, fit in zip(self.instance.datasets, self.fit_list):
            galaxy_model_image_dict = fit.galaxy_model_image_dict

            adapt_images_list.append(
                AdaptImages(
                    galaxy_name_image_dict={
                        str(path): galaxy_model_image_dict[galaxy]
                        for path, galaxy in dataset_instance.path_instance_tuples_for_class(
                            Galaxy
                        )
                        if galaxy in galaxy_model_image_dict
                    }
                )
            )

        return adapt_images_list

    def adapt_images_list_from(
        self,
        image_mesh: Optional[Dict[str, "aa.AbstractImageMesh"]] = None,
        combine_bands: bool = False,
    ) -> List[AdaptImages]:
        """
        The adapt images of every dataset for the next joint fit of a pipeline (`adapt_images_list` of
        `AnalysisImagingJoint`), as `AdaptImages.from_result` makes them for a fit to one dataset.

        Every dataset is given the soft signal-to-noise (S/N) maps of its own galaxies, which its regularization adapts
        to. The reference dataset is also given the image-plane mesh grid of every galaxy in `image_mesh`, from which
        the mesh of every dataset is made:

            image_mesh = ag.image_mesh.HilbertSNR(pixels=1000, edge_pixels=30)
            adapt_images_list = result.adapt_images_list_from(image_mesh={"source": image_mesh})

        By default the mesh adapts to the S/N map of the reference dataset. In a fit of several bands the source may
        have light which the reference band barely sees (e.g. a red clump), where there are then few source pixels. With
        `combine_bands=True` the mesh adapts to the maximum over bands: the S/N map of the reference dataset, and the
        model image of the galaxy in every other band, evaluated on the reference dataset's grid
        (`FitImagingJoint.fit_on_dataset_from`) and scaled to the peak S/N it has in its own band. With one band
        nothing changes.

        The S/N is that of the pixels of each band, so a band with larger pixels has a higher S/N for the same light.

        Parameters
        ----------
        image_mesh
            Galaxy name -> the image mesh to draw that galaxy's mesh grid with, e.g. `HilbertSNR` (see
            `AdaptImages.from_result`). `None` draws no mesh grids.
        combine_bands
            Whether the mesh adapts to the galaxy in every band, instead of the reference band only.
        """
        if combine_bands and image_mesh is None:
            raise exc.AnalysisException(
                "`combine_bands=True` changes the mesh grids only, so it needs an `image_mesh`."
            )

        fit = self.max_log_likelihood_fit

        galaxy_dict_list = [
            {
                str(path): galaxy
                for path, galaxy in dataset_instance.path_instance_tuples_for_class(
                    Galaxy
                )
            }
            for dataset_instance in self.instance.datasets
        ]

        snr_maps_list = [
            self._snr_maps_from(fit=dataset_fit, galaxy_dict=galaxy_dict)
            for dataset_fit, galaxy_dict in zip(fit.fit_list, galaxy_dict_list)
        ]

        mesh_grid_dict = None

        if image_mesh is not None:
            reference_index = self.analysis.reference_index

            mesh_snr_maps = snr_maps_list[reference_index]

            if combine_bands:
                mesh_snr_maps = self._combined_snr_maps_from(
                    fit=fit, snr_maps=mesh_snr_maps, galaxy_dict_list=galaxy_dict_list
                )

            mesh_grid_dict = {}

            for name, mesh in image_mesh.items():
                key = galaxy_name_key_from(name, list(mesh_snr_maps))

                mesh_grid_dict[key] = mesh.image_plane_mesh_grid_from(
                    mask=fit.dataset_list[reference_index].mask,
                    adapt_data=mesh_snr_maps[key],
                )

        return [
            AdaptImages(
                galaxy_name_image_dict=soft_snr_maps_from(snr_maps),
                galaxy_name_image_plane_mesh_grid_dict=(
                    mesh_grid_dict if index == self.analysis.reference_index else None
                ),
            )
            for index, snr_maps in enumerate(snr_maps_list)
        ]

    @staticmethod
    def _snr_maps_from(
        fit: FitImaging, galaxy_dict: Dict[str, Galaxy]
    ) -> Dict[str, aa.Array2D]:
        """
        The S/N map of every galaxy of one dataset, as `galaxy_snr_maps_from` gives them for a fit to one dataset: the
        data minus the model images of the other galaxies, divided by the noise map, with negative values set to 0.
        """
        noise_map = np.asarray(fit.noise_map.array)

        return {
            path: _with_rows_native(
                image=aa.Array2D(
                    values=np.clip(
                        np.asarray(fit.subtracted_images_of_galaxies_dict[galaxy].array)
                        / noise_map,
                        0.0,
                        None,
                    ),
                    mask=fit.dataset.mask,
                ),
                rows_native=rows_native_from(fit.dataset.data),
                sky_frame=fit.dataset.sky_frame,
            )
            for path, galaxy in galaxy_dict.items()
            if galaxy in fit.subtracted_images_of_galaxies_dict
        }

    def _combined_snr_maps_from(
        self,
        fit: FitImagingJoint,
        snr_maps: Dict[str, aa.Array2D],
        galaxy_dict_list: List[Dict[str, Galaxy]],
    ) -> Dict[str, aa.Array2D]:
        """
        The maximum over bands of the S/N of every galaxy, on the grid of the reference dataset (see
        `adapt_images_list_from`). `snr_maps` are those of the reference dataset, which are not changed.
        """
        reference_index = self.analysis.reference_index

        combined = {path: np.asarray(image.array) for path, image in snr_maps.items()}

        for index in band_reference_index_dict_from(
            self.analysis.band_list, reference_index
        ).values():
            if index == reference_index:
                continue

            image_dict = fit.fit_on_dataset_from(
                index=index, dataset_index=reference_index
            ).galaxy_model_image_dict

            own_image_dict = fit.fit_list[index].galaxy_model_image_dict
            own_noise_map = np.asarray(fit.fit_list[index].noise_map.array)

            for path, galaxy in galaxy_dict_list[index].items():
                if path not in combined or galaxy not in image_dict:
                    continue

                image = np.asarray(image_dict[galaxy].array)
                peak = np.max(image)
                peak_snr = np.max(
                    np.asarray(own_image_dict[galaxy].array) / own_noise_map
                )

                if peak <= 0.0 or peak_snr <= 0.0:
                    continue

                combined[path] = np.maximum(combined[path], image * (peak_snr / peak))

        dataset = fit.dataset_list[reference_index]

        return {
            path: _with_rows_native(
                image=aa.Array2D(values=values, mask=dataset.mask),
                rows_native=rows_native_from(dataset.data),
                sky_frame=dataset.sky_frame,
            )
            for path, values in combined.items()
        }
