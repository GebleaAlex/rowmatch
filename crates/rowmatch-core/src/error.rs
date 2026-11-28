//! The error type shared by the whole crate.

use thiserror::Error;

/// Everything that can go wrong before or during a run.
#[derive(Debug, Error, PartialEq)]
pub enum Error {
    /// The configuration is not usable; the message says which part.
    #[error("invalid configuration: {0}")]
    Config(String),
    /// The configuration names a column the table does not have.
    #[error("column `{0}` is not in the table")]
    MissingColumn(String),
    /// The table itself is malformed.
    #[error("invalid table: {0}")]
    Table(String),
    /// A row index passed to `explain` is past the end of the table.
    #[error("row {row} is out of range: the table has {rows} rows")]
    RowOutOfRange { row: usize, rows: usize },
    /// `explain` was asked to compare a row with itself.
    #[error("row {0} was given twice: an explanation compares two different rows")]
    SameRow(usize),
}

pub type Result<T> = std::result::Result<T, Error>;
