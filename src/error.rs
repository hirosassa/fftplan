use core::fmt;

/// Errors returned by planning and execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A transform length of zero was requested.
    InvalidLength,
    /// An input or output buffer does not match the planned length.
    LengthMismatch { expected: usize, actual: usize },
    /// An integer computation overflowed (e.g. a size too large to address).
    Overflow,
    /// A strategy or wisdom string is malformed or does not fit the transform.
    InvalidStrategy,
    /// A worker thread panicked or could not finish its share of a parallel transform.
    WorkerFailed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength => write!(f, "transform length must be non-zero"),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::Overflow => write!(f, "integer overflow while sizing a transform"),
            Self::WorkerFailed => write!(f, "a worker thread failed"),
            Self::InvalidStrategy => write!(f, "invalid or inapplicable planning strategy"),
        }
    }
}

impl core::error::Error for Error {}

/// `Ok` when a buffer has the expected length, [`Error::LengthMismatch`] otherwise.
pub(crate) fn check_len(expected: usize, actual: usize) -> Result<(), Error> {
    if expected == actual {
        Ok(())
    } else {
        Err(Error::LengthMismatch { expected, actual })
    }
}
