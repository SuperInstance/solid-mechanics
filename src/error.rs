//! Errors for input that has no physical answer.

/// Why a calculation was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolidError {
    /// A value is outside its physical range or not finite, or lengths and node
    /// numbers do not match.
    BadInput(&'static str),
    /// Part of the structure can move freely, so there is no unique solution.
    Singular,
    /// More nodes than the dense solver accepts.
    TooLarge,
}

impl std::fmt::Display for SolidError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadInput(what) => write!(f, "bad input: {what}"),
            Self::Singular => f.write_str("the structure is not held: no unique solution"),
            Self::TooLarge => f.write_str("too many nodes for the dense solver"),
        }
    }
}

impl std::error::Error for SolidError {}
