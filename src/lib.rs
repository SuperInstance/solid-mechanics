//! # solid-mechanics
//!
//! Solid mechanics library implementing stress, strain, and deformation of solids.
//!
//! ## Modules
//! - **tensor**: Stress and strain tensors (Cauchy stress, infinitesimal strain)
//! - **constitutive**: Constitutive relations (Hooke's law, isotropic/anisotropic elasticity)
//! - **mohr**: Mohr's circle (principal stresses, maximum shear)
//! - **beam**: Beam mechanics (Euler-Bernoulli beam, deflection, bending moments)
//! - **fem**: Finite element basics (1D bar elements, assembly, boundary conditions)
//! - **yield_criteria**: Yield criteria (von Mises, Tresca)
//! - **plane**: Plane stress and plane strain
//! - **energy**: Energy methods (strain energy, Castigliano's theorem)

#![cfg_attr(doctest, doc = include_str!("../README.md"))]

mod error;
pub use error::SolidError;

pub mod beam;
pub mod constitutive;
pub mod energy;
pub mod fem;
pub mod mohr;
pub mod plane;
pub mod tensor;
pub mod yield_criteria;

pub use beam::EulerBernoulliBeam;
pub use constitutive::{ElasticityTensor, HookeIsotropic};
pub use energy::StrainEnergy;
pub use fem::{BarElement1D, FemAssembler1D};
pub use mohr::MohrCircle;
pub use plane::{PlaneStrain, PlaneStress};
pub use tensor::{StrainTensor, StressTensor};
pub use yield_criteria::{Tresca, VonMises};
