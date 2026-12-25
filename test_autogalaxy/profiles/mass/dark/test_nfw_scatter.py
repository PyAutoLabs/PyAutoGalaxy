import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


# fmt: off
# profile_cls, kwargs, expected_scale_radius
@pytest.mark.parametrize(
    "profile_cls, kwargs, expected_scale_radius",
    [
        (ag.mp.NFWMCRScatterLudlowSph, dict(mass_at_200=1.0e9, scatter_sigma=1.0, redshift_object=0.6, redshift_source=2.5), 0.14978),
        (ag.mp.NFWMCRScatterLudlowSph, dict(mass_at_200=1.0e9, scatter_sigma=-1.0, redshift_object=0.6, redshift_source=2.5), 0.29886),
        (ag.mp.cNFWMCRScatterLudlowSph, dict(mass_at_200=1.0e9, scatter_sigma=1.0, f_c=0.01, redshift_object=0.6, redshift_source=2.5), 0.14978),
        (ag.mp.cNFWMCRScatterLudlowSph, dict(mass_at_200=1.0e9, scatter_sigma=-1.0, f_c=0.01, redshift_object=0.6, redshift_source=2.5), 0.29886),
        (ag.mp.cNFWMCRScatterLudlow, dict(ell_comps=(-0.1, 0.2), mass_at_200=1.0e9, scatter_sigma=1.0, f_c=0.01, redshift_object=0.6, redshift_source=2.5), 0.14978),
        (ag.mp.cNFWMCRScatterLudlow, dict(mass_at_200=1.0e9, scatter_sigma=-1.0, f_c=0.01, redshift_object=0.6, redshift_source=2.5), 0.29886),
    ],
    ids=[
        "sph_scatter_positive", "sph_scatter_negative",
        "cored_sph_scatter_positive", "cored_sph_scatter_negative",
        "cored_ell_scatter_positive", "cored_ell_scatter_negative",
    ],
)
# fmt: on
def test__scatter_is_nonzero__scale_radius(profile_cls, kwargs, expected_scale_radius):
    mp = profile_cls(**kwargs, cosmology=ag.cosmo.Planck15())

    assert mp.scale_radius == pytest.approx(expected_scale_radius, 1.0e-3)


def test__scatter_is_nonzero__ell_scatter_positive():
    nfw_ell = ag.mp.NFWMCRScatterLudlow(
        ell_comps=(0.5, 0.5),
        mass_at_200=1.0e9,
        scatter_sigma=1.0,
        redshift_object=0.6,
        redshift_source=2.5,
        cosmology=ag.cosmo.Planck15(),
    )

    assert nfw_ell.ell_comps == (0.5, 0.5)
    assert nfw_ell.scale_radius == pytest.approx(0.14978, 1.0e-3)


def test__scatter_is_nonzero__ell_scatter_negative__deflections_differ_from_sph():
    mp_sph = ag.mp.NFWMCRScatterLudlowSph(
        mass_at_200=1.0e9,
        scatter_sigma=-1.0,
        redshift_object=0.6,
        redshift_source=2.5,
        cosmology=ag.cosmo.Planck15(),
    )

    nfw_ell = ag.mp.NFWMCRScatterLudlow(
        ell_comps=(0.5, 0.5),
        mass_at_200=1.0e9,
        scatter_sigma=-1.0,
        redshift_object=0.6,
        redshift_source=2.5,
        cosmology=ag.cosmo.Planck15(),
    )

    assert nfw_ell.ell_comps == (0.5, 0.5)
    assert nfw_ell.scale_radius == pytest.approx(0.29886, 1.0e-3)

    deflections_sph = mp_sph.deflections_yx_2d_from(grid=grid)
    deflections_ell = nfw_ell.deflections_yx_2d_from(grid=grid)

    assert deflections_sph[0] != pytest.approx(deflections_ell[0], 1.0e-3)
