//! Validated dimensions and public linear map for one scalar code.
use super::FAMILY;
use std::io::{Error, ErrorKind, Result};
pub(super) fn invalid(reason: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, reason)
}

/// Family-specific parameters for one scalar code. The Cargo package selects
/// the backend. [`CodeSpec::new`] checks that the variant matches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeConfig {
    /// Ordinary Reed–Solomon on an additive domain, with no public weights.
    ReedSolomon,
    /// Elliptic Aug-RS. Each window contributes one parity symbol.
    Augmented {
        /// Number `h` of parities. The parent code has dimension `k + h`.
        checks: usize,
        /// Distance between consecutive window starts in cyclic orbit order.
        spacing: usize,
        /// Number of consecutive orbit evaluations used in one parity.
        window: usize,
        /// Number of adjacent FFT positions sharing one correction value before scaling.
        stride: usize,
        /// Dimension cutoff in the list certificate. The message length is `k`.
        dimension: usize,
    },
    /// Projected RS with weights in the 64-bit subfield (the v1 default).
    Projected {
        /// Terms per projected symbol, including the leading term with coefficient one.
        width: usize,
    },
    /// Projected RS with weights in the full 128-bit field.
    Projected128 {
        /// Terms per projected symbol, including the leading term with coefficient one.
        width: usize,
    },
}

impl CodeConfig {
    /// Number of terms per projected symbol, or `None` for RS and Aug-RS.
    pub fn projection_width(self) -> Option<usize> {
        match self {
            Self::Projected { width } | Self::Projected128 { width } => Some(width),
            _ => None,
        }
    }

    /// Bits per public projection coefficient. Message symbols always use 128 bits.
    pub fn projection_bits(self) -> Option<usize> {
        match self {
            Self::Projected { .. } => Some(64),
            Self::Projected128 { .. } => Some(128),
            _ => None,
        }
    }

    /// Select 64 or 128 bits for PRS coefficients. Other families return an error.
    pub fn with_projection_bits(self, bits: usize) -> Result<Self> {
        match (self.projection_width(), bits) {
            (Some(width), 64) => Ok(Self::Projected { width }),
            (Some(width), 128) => Ok(Self::Projected128 { width }),
            _ => Err(invalid("expected 64 or 128 bits for projected RS")),
        }
    }
}

/// Dimensions and family of a single code, before sampling any public weights.
/// The rate is `k/n`. In a 16-way commitment each of the 16 columns has length `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeSpec {
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) code: CodeConfig,
}

impl CodeSpec {
    /// Check FFT and window geometry. This does not certify a decoding radius.
    /// Both lengths must be powers of two, with `256 ≤ k ≤ 2^20` and `2k ≤ n ≤ 2^24`.
    /// Projection widths must lie in `2..=k`.
    pub fn new(k: usize, n: usize, code: CodeConfig) -> Result<Self> {
        if !k.is_power_of_two()
            || !(256..=1 << 20).contains(&k)
            || !n.is_power_of_two()
            || !(2 * k..=1 << 24).contains(&n)
        {
            return Err(invalid(
                "expected powers of two with 256 <= k <= 2^20, 2k <= n <= 2^24",
            ));
        }
        match (FAMILY, code) {
            ("scalar-johnson-ood", CodeConfig::ReedSolomon) => Ok(()),
            // Each window has a leading one and at least one random coefficient.
            (
                "projected-self",
                CodeConfig::Projected { width } | CodeConfig::Projected128 { width },
            ) if (2..=k).contains(&width) => Ok(()),
            (
                "elliptic",
                CodeConfig::Augmented {
                    checks,
                    spacing,
                    window,
                    stride,
                    dimension,
                },
            ) => {
                if !checks.is_power_of_two()
                    || checks > n - k
                    || !stride.is_power_of_two()
                    || stride > n / checks
                    || (checks - 1) * stride >= k + checks
                    || spacing == 0
                    || window > n
                    || spacing > window
                    || dimension == 0
                    || dimension > window - spacing + 1
                    || checks * window > i32::MAX as usize - 64
                {
                    return Err(invalid("invalid elliptic window geometry"));
                }
                Ok(())
            }
            _ => Err(invalid(
                "code family or projection width incompatible with this package",
            )),
        }?;
        Ok(Self { k, n, code })
    }
    /// Each PRS tap uses either one or two 64-bit limbs.
    /// Select 64 or 128 bits for PRS coefficients. Other families return an error.
    pub fn with_projection_bits(mut self, bits: usize) -> Result<Self> {
        self.code = self.code.with_projection_bits(bits)?;
        Ok(self)
    }
    /// Number `k` of field elements in one scalar message.
    pub fn dimension(self) -> usize {
        self.k
    }
    /// Number `n` of field elements in one scalar codeword.
    pub fn block_len(self) -> usize {
        self.n
    }
    /// Family and window parameters supplied at construction.
    pub fn config(self) -> CodeConfig {
        self.code
    }
    /// Bits per public projection coefficient. Message symbols always use 128 bits.
    pub fn projection_bits(self) -> Option<usize> {
        self.code.projection_bits()
    }
}
