Cosmology
=========

The cosmology sets the distances to galaxies. **PyAutoGalaxy** uses its own cosmology objects, which support JAX and whose parameters can be free parameters of a model.

``Planck18`` is the default everywhere. Mass profiles such as ``NFWM200`` and ``dPIEMass`` use it, and in a **PyAutoLens** ``Tracer`` they follow the cosmology of the tracer. You only input a ``cosmology`` to a mass profile to study it on its own in a different one.

.. code-block:: python

    import autofit as af
    import autogalaxy as ag

    cosmology = ag.cosmo.Planck18(H0=70.0)

    cosmology = af.Model(ag.cosmo.FlatLambdaCDM)
    cosmology.Om0 = af.UniformPrior(lower_limit=0.1, upper_limit=0.6)

To fit cosmological parameters, include the ``cosmology`` model beside the ``galaxies``: ``af.Collection(galaxies=galaxies, cosmology=cosmology)``.

.. currentmodule:: autogalaxy.cosmology

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   Planck18
   Planck15
   FlatLambdaCDM
   FlatwCDM
   LensingCosmology

.. autosummary::
   :toctree: _autosummary

   default_cosmology
