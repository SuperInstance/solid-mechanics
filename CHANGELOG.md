# Changelog

## 0.2.0

Breaking:

- `HookeIsotropic::new` and `ElasticityTensor::orthotropic` return `Result`; `has_yielded` returns `Option<bool>`.
- Bar solver methods return `Result<_, SolidError>`.
- Removed `BeamLoad`, `EulerBernoulliBeam::loads` and `with_point_load`, `with_distributed_load`, `with_moment`: no method ever used them.
- Licence is MIT only.

Fixed:

- Plane strain `strain_from_stress_2d` was wrong.
- `castigliano_deflection_beam_ss_centered` used L squared instead of L cubed.
- `orthotropic` put the shear moduli in the wrong Voigt places and returned zero stiffness for singular input.
- `MohrCircle::stress_at_angle` measured the angle from the principal axis, not the x axis.
- Plane normals that were not unit length gave wrong stresses.
- Non-finite stress no longer reads as "not yielded", and bad solver input no longer panics.
