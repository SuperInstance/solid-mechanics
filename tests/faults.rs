//! Checked against identities between independent parts of the theory.
use nalgebra::{Matrix3, Vector3, Vector6};
use solid_mechanics::constitutive::ElasticityTensor;
use solid_mechanics::fem::{BarElement1D, FemAssembler1D};
use solid_mechanics::mohr::stress_transform_2d;
use solid_mechanics::*;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (a.abs() + b.abs()).max(1e-9)
}

#[test]
fn plane_strain_matches_3d_hooke() {
    let m = HookeIsotropic::new(200e9, 0.3).unwrap();
    let ps = PlaneStrain::new(m.clone());
    let (sx, sy, t) = (100e6, -30e6, 20e6);
    let (ex, ey, g) = ps.strain_from_stress_2d(sx, sy, t);
    let s3 = StressTensor::from_components(sx, sy, ps.out_of_plane_stress(sx, sy), t, 0.0, 0.0);
    let e3 = m.strain_from_stress(&s3).matrix;
    assert!(close(ex, e3[(0, 0)]) && close(ey, e3[(1, 1)]) && close(g, 2.0 * e3[(0, 1)]));
    assert!(e3[(2, 2)].abs() < 1e-18);
}

#[test]
fn castigliano_is_the_derivative_of_the_energy() {
    let (p, l, e, i) = (1.0, 2.0, 1.0, 1.0);
    let u = |p| StrainEnergy::beam_bending_simply_supported_centered(p, l, e, i);
    let d = (u(p + 1e-6) - u(p - 1e-6)) / 2e-6;
    let got = StrainEnergy::castigliano_deflection_beam_ss_centered(p, l, e, i);
    assert!((got - d).abs() < 1e-8, "{got} {d}");
}

#[test]
fn orthotropic_shear_moduli_are_in_voigt_order() {
    // Voigt order is xx, yy, zz, yz, xz, xy.
    let c = ElasticityTensor::orthotropic(10.0, 8.0, 6.0, 0.2, 0.2, 0.2, 1.0, 2.0, 3.0).unwrap();
    let s = c.stress_from_strain(&Vector6::new(0.0, 0.0, 0.0, 1.0, 0.0, 0.0));
    assert!(close(s[3], 3.0));
    let s = c.stress_from_strain(&Vector6::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0));
    assert!(close(s[5], 1.0));
    assert!(ElasticityTensor::orthotropic(1.0, 1.0, 1.0, 0.9, 0.9, 0.9, 1.0, 1.0, 1.0).is_err());
    assert!(ElasticityTensor::orthotropic(0.0, 1.0, 1.0, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0).is_err());
}

#[test]
fn mohr_angle_is_measured_from_the_x_axis() {
    let (sx, sy, t) = (80.0, -40.0, 30.0);
    let mc = MohrCircle::from_2d(sx, sy, t);
    for k in 0..24 {
        let a = f64::from(k) * 0.27;
        let (n, s) = mc.stress_at_angle(a);
        let (tn, _, ts) = stress_transform_2d(sx, sy, t, a);
        assert!(close(n, tn) && close(s, ts), "{n} {tn} {s} {ts}");
    }
}

#[test]
fn plane_normal_need_not_be_unit() {
    let s = StressTensor::uniaxial(10.0);
    let n = Vector3::new(2.0, 0.0, 0.0);
    assert!(close(s.normal_stress_on_plane(&n), 10.0));
    assert!(s.shear_stress_on_plane(&n) < 1e-9);
}

#[test]
fn unknown_is_not_a_pass() {
    let bad = StressTensor::new(Matrix3::from_element(f64::NAN));
    assert!(bad.principal_stresses()[0].is_nan());
    assert_eq!(VonMises::new(250.0).has_yielded(&bad), None);
    assert_eq!(Tresca::new(125.0).has_yielded(&bad), None);
    assert!(HookeIsotropic::new(200e9, 0.7).is_err());
    assert!(HookeIsotropic::new(-1.0, 0.3).is_err());
    let beam = EulerBernoulliBeam::new(200e9, 1e-4, 5.0);
    assert!(beam
        .deflection_simply_supported_point(6.0, 1.0, 2.0)
        .is_nan());
}

#[test]
fn unsupported_bar_is_refused_not_solved() {
    let fem = FemAssembler1D::uniform_bar(200e9, 1e-4, 0.3, 7);
    assert!(fem.solve(&[1.0; 8], &[]).is_err());
    assert!(fem.solve(&[1.0; 3], &[0]).is_err());
    assert!(fem.solve(&[1.0; 8], &[99]).is_err());
    let mut loose = FemAssembler1D::new(3);
    loose.add_element(BarElement1D::new(0.1, 0.3, 0.7, 1, 2));
    assert!(loose.solve(&[0.0, 1.0, -0.5], &[0]).is_err());
    loose.add_element(BarElement1D::new(1.0, 1.0, 1.0, 0, 9));
    assert!(loose.solve(&[0.0; 3], &[0]).is_err());
}
