fn main() {
    use solid_mechanics::tensor::StressTensor;

    let sigma = StressTensor::from_components(80.0, -40.0, 20.0, 30.0, 0.0, 0.0);
    println!("Hydrostatic stress: {}", sigma.hydrostatic());
    println!("Von Mises: {}", sigma.von_mises());
    println!("Principal stresses: {:?}", sigma.principal_stresses());
}
