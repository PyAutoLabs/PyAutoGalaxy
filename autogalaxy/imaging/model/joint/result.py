from typing import Dict, Hashable, List

import numpy as np

from autogalaxy.analysis.adapt_images.adapt_images import AdaptImages
from autogalaxy.analysis.result import Result
from autogalaxy.galaxy.galaxy import Galaxy
from autogalaxy.imaging.fit_imaging import FitImaging
from autogalaxy.imaging.model.joint.fit import FitImagingJoint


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
