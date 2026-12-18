"""
Checks of a joint model and the static solve plan of a joint inversion, both built from the model's structure alone.

A joint model fits several imaging datasets at once. It is written as one model per dataset, collected as:

    model = af.Collection(datasets=af.Collection(*per_dataset_models))

where the per-dataset models are copies of one model (`base.copy()`), so their priors are the same objects and
their parameters are shared. A dataset is given its own freedom (e.g. a pixel offset of its `dataset_model`) by
replacing a prior of its copy.

The rules which make such a model a valid joint model are checked here, before the fit starts (`joint_model_check`):

- R5.1: the reference dataset defines the frame every other dataset is registered to, so its `dataset_model` grid
  transform (offset, rotation, linear map) must be fixed, not free.
- R5.2: datasets of one band (e.g. exposures at one wavelength) share one set of linear parameters (e.g. one
  source reconstruction), whose regularization and mesh come from the band's reference dataset. Every light,
  pixelization (mesh, image-mesh, regularization) and other galaxy prior must therefore be the same prior object in
  every dataset of a band. The pixelization mesh is built once, from the reference dataset, so mesh priors must also
  be the same object across bands.

`joint_solve_plan_from` builds the `aa.JointSolvePlan` of the joint inversion from the model: one key per linear
object of every dataset, `(band, galaxy_path, local_index)`, in the order of each dataset's inversion. Keys of one
band coincide, so those datasets are solved as one system; different bands are solved independently. The plan holds
keys and integers only, so the route of the solve is fixed before any likelihood is evaluated (and does not
depend on the value of any parameter under `jax.jit`).
"""

from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

import autofit as af
import autoarray as aa

from autogalaxy import exc
from autogalaxy.galaxy.galaxies import Galaxies
from autogalaxy.galaxy.galaxy import Galaxy
from autogalaxy.profiles.basis import Basis
from autogalaxy.profiles.light.linear import LightProfileLinear

# The attributes of a `DatasetModel` which map a dataset's grid into the reference frame.
DATASET_MODEL_TRANSFORM_NAMES = (
    "grid_offset",
    "grid_rotation_angle",
    "grid_linear_map",
)

# The attributes of a dataset's model holding galaxies (see `Analysis.galaxies_via_instance_from`).
GALAXY_COLLECTION_NAMES = ("galaxies", "extra_galaxies", "scaling_galaxies")


def band_list_from(
    band_list: Optional[Sequence[Hashable]], total_datasets: int
) -> List:
    """
    The band of every dataset: `band_list` if given, otherwise one band (named `0`) for all datasets.
    """
    if band_list is None:
        return [0] * total_datasets

    band_list = list(band_list)

    if len(band_list) != total_datasets:
        raise exc.AnalysisException(
            f"A joint analysis of {total_datasets} datasets was given a band_list of {len(band_list)} entries "
            f"({band_list}). Give one band per dataset."
        )

    return band_list


def band_reference_index_dict_from(
    band_list: Sequence[Hashable], reference_index: int = 0
) -> Dict[Hashable, int]:
    """
    The reference dataset of every band: the global `reference_index` for its own band, otherwise the band's first
    dataset. It supplies the band's regularization (and adaptive regularization image).
    """
    if not 0 <= reference_index < len(band_list):
        raise exc.AnalysisException(
            f"The reference_index {reference_index} of a joint analysis is not the index of one of its "
            f"{len(band_list)} datasets."
        )

    band_reference_index_dict = {band_list[reference_index]: reference_index}

    for index, band in enumerate(band_list):
        band_reference_index_dict.setdefault(band, index)

    return band_reference_index_dict


def _dataset_model_list_from(model) -> list:
    """
    The per-dataset models of a joint model, `model.datasets`.
    """
    datasets = getattr(model, "datasets", None)

    if datasets is None:
        raise exc.AnalysisException(
            "A joint analysis fits a model of the form af.Collection(datasets=af.Collection(*per_dataset_models)), "
            "but the model has no `datasets` attribute."
        )

    return list(datasets)


def _path_text_from(path: Tuple) -> str:
    return ".".join(str(entry) for entry in path)


def _path_prior_dict_from(model) -> Dict[Tuple, af.Prior]:
    """
    Every prior of a model by its path, or an empty dict for a fixed (non-model) value.
    """
    if not isinstance(model, af.AbstractPriorModel):
        return {}

    return {tuple(path): prior for path, prior in model.path_priors_tuples}


def _galaxy_path_prior_dict_from(dataset_model) -> Dict[Tuple, af.Prior]:
    """
    The priors under the galaxy collections of one dataset's model (light, mass, pixelization, ...), by path.
    """
    path_prior_dict = {}

    for name in GALAXY_COLLECTION_NAMES:
        for path, prior in _path_prior_dict_from(
            getattr(dataset_model, name, None)
        ).items():
            path_prior_dict[(name, *path)] = prior

    return path_prior_dict


def _check_reference_transform_is_identity(
    reference_dataset_model, reference_index: int
):
    """
    Raise an `AnalysisException` if the reference dataset's fixed `dataset_model` grid transform is not the identity
    (rule R5.1).

    The reference dataset defines the frame every other dataset is registered to, so its grid is used as it is: a
    zero offset, a zero rotation and no linear map. Its free transform priors are rejected before this is called, so
    the values read here are the fixed ones.
    """
    if reference_dataset_model is None:
        return

    grid_offset = getattr(reference_dataset_model, "grid_offset", (0.0, 0.0))
    grid_rotation_angle = getattr(reference_dataset_model, "grid_rotation_angle", 0.0)
    grid_linear_map = getattr(reference_dataset_model, "grid_linear_map", None)

    try:
        offset = np.asarray(tuple(grid_offset), dtype=float)
        angle = float(grid_rotation_angle)
    except (TypeError, ValueError):
        return

    linear_map_is_identity = grid_linear_map is None or np.allclose(
        np.asarray(grid_linear_map, dtype=float), np.eye(2)
    )

    if not np.allclose(offset, 0.0) or angle != 0.0 or not linear_map_is_identity:
        raise exc.AnalysisException(
            f"The reference dataset (reference_index={reference_index}) has a fixed dataset_model grid transform "
            f"which is not the identity (grid_offset={tuple(offset)}, grid_rotation_angle={angle}, "
            f"grid_linear_map={grid_linear_map}). The reference dataset defines the frame every other dataset is "
            f"registered to, so its transform must be fixed at the identity: zero offset, zero rotation and no "
            f"linear map (rule R5.1)."
        )


def joint_model_check(
    model, band_list: Optional[Sequence[Hashable]] = None, reference_index: int = 0
):
    """
    Raise an `AnalysisException` if a joint model breaks the rules of a joint fit (see the module docstring).

    - R5.1: the reference dataset's `dataset_model` grid transform (offset, rotation, linear map) is fixed.
    - R5.2: within a band, every galaxy prior (light, mesh, image-mesh, regularization, ...) is the same prior
      in every dataset, compared by prior identity (the prior `id`, which `base.copy()` keeps); mesh and image-mesh
      priors are the same prior in every dataset of every band.

    Each error names the prior's path and the datasets which differ.

    Parameters
    ----------
    model
        The joint model, `af.Collection(datasets=af.Collection(*per_dataset_models))`.
    band_list
        The band of every dataset (e.g. its waveband). `None` puts every dataset in one band.
    reference_index
        The index of the reference dataset, whose frame the others are registered to.
    """
    dataset_model_list = _dataset_model_list_from(model)
    band_list = band_list_from(band_list, len(dataset_model_list))
    band_reference_index_dict = band_reference_index_dict_from(
        band_list, reference_index
    )

    reference_dataset_model = getattr(
        dataset_model_list[reference_index], "dataset_model", None
    )

    for path in _path_prior_dict_from(reference_dataset_model):
        if path[0] in DATASET_MODEL_TRANSFORM_NAMES:
            raise exc.AnalysisException(
                f"The prior datasets.{reference_index}.dataset_model.{_path_text_from(path)} is free, but the "
                f"reference dataset (reference_index={reference_index}) defines the frame every other dataset is "
                f"registered to, so its dataset_model grid transform (grid_offset, grid_rotation_angle, "
                f"grid_linear_map) must be fixed. Fix it (e.g. at its default) and give the other datasets free "
                f"offsets instead (rule R5.1)."
            )

    _check_reference_transform_is_identity(
        reference_dataset_model=reference_dataset_model,
        reference_index=reference_index,
    )

    path_prior_dict_list = [
        _galaxy_path_prior_dict_from(dataset_model)
        for dataset_model in dataset_model_list
    ]

    for index, band in enumerate(band_list):
        band_reference_index = band_reference_index_dict[band]

        comparisons = [(band_reference_index, None)]

        if band_reference_index != reference_index:
            comparisons.append((reference_index, "mesh"))

        for other_index, only in comparisons:
            if other_index == index:
                continue

            _check_priors_shared(
                path_prior_dict_0=path_prior_dict_list[other_index],
                path_prior_dict_1=path_prior_dict_list[index],
                index_0=other_index,
                index_1=index,
                band_0=band_list[other_index],
                band_1=band,
                only=only,
            )


def _check_priors_shared(
    path_prior_dict_0, path_prior_dict_1, index_0, index_1, band_0, band_1, only=None
):
    """
    Raise if a prior at one path is not the same prior object in two datasets. With `only="mesh"`, only paths
    through a mesh or image-mesh are compared.
    """
    for path in dict.fromkeys([*path_prior_dict_0, *path_prior_dict_1]):
        if only == "mesh" and not any("mesh" in str(entry) for entry in path):
            continue

        prior_0 = path_prior_dict_0.get(path)
        prior_1 = path_prior_dict_1.get(path)

        # Priors are the same prior when their ids agree (`af.Prior.__eq__`): `base.copy()` copies the prior
        # objects but keeps their ids, which is how the model shares the parameter.
        if prior_0 == prior_1:
            continue

        if only == "mesh":
            reason = (
                f"The mesh is built once, from the reference dataset {index_0}, so mesh and image-mesh priors must "
                f"be the same prior object in every dataset"
            )
        else:
            reason = (
                f"Datasets of one band (band {band_1!r}) share their linear parameters and their band reference "
                f"dataset's regularization and mesh, so every light, mesh, image-mesh and regularization prior must "
                f"be the same prior object in every dataset of the band"
            )

        raise exc.AnalysisException(
            f"The prior {_path_text_from(path)} differs between datasets {index_0} (band {band_0!r}) and {index_1} "
            f"(band {band_1!r}): datasets.{index_0}.{_path_text_from(path)} is {prior_0} and "
            f"datasets.{index_1}.{_path_text_from(path)} is {prior_1}. {reason} (rule R5.2). Build the per-dataset "
            f"models with base.copy() and override only per-dataset parameters such as dataset_model priors."
        )


def galaxies_and_path_list_from(instance) -> Tuple[Galaxies, List[Tuple]]:
    """
    The galaxies of one dataset's instance, in the order `Analysis.galaxies_via_instance_from` gives them to the
    fit, and the path of each in the instance (e.g. `("galaxies", "source")`).
    """
    path_by_id = {
        id(galaxy): tuple(path)
        for path, galaxy in instance.path_instance_tuples_for_class(Galaxy)
    }

    galaxy_list = []

    for name in GALAXY_COLLECTION_NAMES:
        collection = getattr(instance, name, None)

        if collection is not None:
            galaxy_list += list(collection)

    return Galaxies(galaxies=galaxy_list), [
        path_by_id.get(id(galaxy), (index,)) for index, galaxy in enumerate(galaxy_list)
    ]


def linear_obj_key_list_from(
    galaxies: List[Galaxy], galaxy_path_list: List[Hashable], band: Hashable
) -> List[Tuple[Hashable, Hashable, int]]:
    """
    The key `(band, galaxy_path, local_index)` of every linear object the inversion of these galaxies has, in the
    order of its `linear_obj_list`.

    The order follows `GalaxiesToInversion.linear_obj_galaxy_dict`: every linear light profile (galaxy by galaxy),
    then every `Basis` holding linear light profiles, then one mapper per galaxy with a pixelization.
    `local_index` counts the linear objects of one galaxy, in that order.

    Only Python structure is read, never an array, so this is used to build a plan before any fit.
    """
    galaxies = Galaxies(galaxies=galaxies)

    key_list = []
    count_dict = {}

    def append(galaxy_path):
        local_index = count_dict.get(galaxy_path, 0)
        count_dict[galaxy_path] = local_index + 1
        key_list.append((band, galaxy_path, local_index))

    if galaxies.has(cls=LightProfileLinear):
        for galaxy, galaxy_path in zip(galaxies, galaxy_path_list):
            if galaxy.has(cls=LightProfileLinear):
                for _ in galaxy.cls_list_from(cls=LightProfileLinear):
                    append(galaxy_path)

    if galaxies.has(cls=Basis):
        for galaxy, galaxy_path in zip(galaxies, galaxy_path_list):
            if galaxy.has(cls=Basis):
                for basis in galaxy.cls_list_from(cls=Basis):
                    if any(
                        isinstance(light_profile, LightProfileLinear)
                        for light_profile in basis.light_profile_list
                    ):
                        append(galaxy_path)

    if galaxies.galaxy_has_cls(cls=aa.Pixelization):
        for galaxy, galaxy_path in zip(galaxies, galaxy_path_list):
            if galaxy.has(cls=aa.Pixelization):
                append(galaxy_path)

    return key_list


def joint_solve_plan_via_key_list_list_from(
    key_list_list: List[List[Hashable]],
    band_list: Sequence[Hashable],
    reference_index: int = 0,
) -> Optional[aa.JointSolvePlan]:
    """
    The `aa.JointSolvePlan` of the given keys, each key represented (its regularization supplied) by its band's
    reference dataset, or the first dataset of the band holding it if the reference does not.

    Returns `None` when no dataset has a linear object (a parametric fit has no inversion).
    """
    if all(len(key_list) == 0 for key_list in key_list_list):
        return None

    empty_list = [
        index for index, key_list in enumerate(key_list_list) if len(key_list) == 0
    ]

    if empty_list:
        raise exc.AnalysisException(
            f"Datasets {empty_list} of a joint fit have no linear objects (linear light profiles or "
            f"pixelizations) while others do. Every dataset of a joint inversion needs at least one."
        )

    band_reference_index_dict = band_reference_index_dict_from(
        band_list, reference_index
    )

    representative_index_dict = {}

    for index, key_list in enumerate(key_list_list):
        for key in key_list:
            if key in representative_index_dict:
                continue

            band_reference_index = band_reference_index_dict[band_list[index]]

            representative_index_dict[key] = (
                band_reference_index
                if key in key_list_list[band_reference_index]
                else index
            )

    return aa.JointSolvePlan(
        key_list_list=key_list_list,
        representative_index_dict=representative_index_dict,
    )


def joint_solve_plan_via_instance_from(
    instance, band_list: Optional[Sequence[Hashable]] = None, reference_index: int = 0
) -> Optional[aa.JointSolvePlan]:
    """
    The `aa.JointSolvePlan` of a joint instance, `instance.datasets[i]` being dataset `i`'s instance.
    """
    dataset_instance_list = list(instance.datasets)
    band_list = band_list_from(band_list, len(dataset_instance_list))

    key_list_list = []

    for dataset_instance, band in zip(dataset_instance_list, band_list):
        galaxies, galaxy_path_list = galaxies_and_path_list_from(dataset_instance)
        key_list_list.append(
            linear_obj_key_list_from(
                galaxies=galaxies, galaxy_path_list=galaxy_path_list, band=band
            )
        )

    return joint_solve_plan_via_key_list_list_from(
        key_list_list=key_list_list,
        band_list=band_list,
        reference_index=reference_index,
    )


def joint_solve_plan_from(
    model, band_list: Optional[Sequence[Hashable]] = None, reference_index: int = 0
) -> Optional[aa.JointSolvePlan]:
    """
    The static `aa.JointSolvePlan` of a joint model: for every dataset, the key `(band, galaxy_path, local_index)`
    of each linear object of its inversion, in the order of the inversion's `linear_obj_list`.

    Datasets of one band have the same keys, so they share one set of linear parameters and are solved as one
    system (route `summed`); different bands share nothing and are solved independently (route `independent`).
    Each key's regularization comes from its band's reference dataset.

    The plan depends only on the model's structure (which galaxies have which linear objects), read from the
    instance of the prior medians, and holds keys and integers only. Returns `None` if the model has no linear
    objects.

    Parameters
    ----------
    model
        The joint model, `af.Collection(datasets=af.Collection(*per_dataset_models))`.
    band_list
        The band of every dataset. `None` puts every dataset in one band.
    reference_index
        The index of the reference dataset.
    """
    _dataset_model_list_from(model)

    instance = model.instance_from_prior_medians(ignore_assertions=True)

    return joint_solve_plan_via_instance_from(
        instance=instance, band_list=band_list, reference_index=reference_index
    )


def check_mesh_family(galaxies_list: List[Galaxies]):
    """
    Raise if a pixelization of a joint fit does not use a mesh of the Delaunay family (`Delaunay`, `DelaunayNN`,
    `KNearestNeighbor`, `KNNBarycentric`), the only meshes whose vertices can be shared between datasets.
    """
    for galaxies in galaxies_list:
        for pixelization in Galaxies(galaxies=galaxies).cls_list_from(
            cls=aa.Pixelization
        ):
            _check_mesh_cls(type(pixelization.mesh))


def check_mesh_family_of_model(model):
    """
    Raise if the model holds a pixelization mesh outside the Delaunay family (see `check_mesh_family`).
    """
    from autogalaxy.analysis import setup_util

    for mesh_cls in setup_util.mesh_classes_from(model):
        _check_mesh_cls(mesh_cls)


def _check_mesh_cls(mesh_cls):
    if not issubclass(mesh_cls, aa.mesh.Delaunay):
        raise aa.exc.MeshException(
            f"A joint fit of several datasets shares one pixelization mesh, built from the reference dataset, and "
            f"supports meshes of the Delaunay family only (Delaunay, DelaunayNN, KNearestNeighbor, "
            f"KNNBarycentric). The mesh {mesh_cls.__name__} builds its pixels from each dataset's own grid, so it "
            f"cannot be shared yet."
        )
