//! The input: a table of text values, stored column by column.

use crate::error::{Error, Result};

/// A table of strings. An empty string means the value is missing.
///
/// Values are kept as text on purpose: entity resolution compares what was written, and a tax
/// id or a postcode read as a number loses its leading zeros.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    columns: Vec<String>,
    data: Vec<Vec<String>>,
}

impl Table {
    /// Builds a table from columns. `data[c]` holds the values of `columns[c]`.
    pub fn new(columns: Vec<String>, data: Vec<Vec<String>>) -> Result<Self> {
        if columns.len() != data.len() {
            return Err(Error::Table(format!(
                "{} column names but {} columns of data",
                columns.len(),
                data.len()
            )));
        }
        for (i, name) in columns.iter().enumerate() {
            if columns[..i].contains(name) {
                return Err(Error::Table(format!("column `{name}` appears twice")));
            }
        }
        let rows = data.first().map_or(0, Vec::len);
        if rows > u32::MAX as usize {
            return Err(Error::Table(format!(
                "{rows} rows; the limit is {}",
                u32::MAX
            )));
        }
        for (name, values) in columns.iter().zip(&data) {
            if values.len() != rows {
                return Err(Error::Table(format!(
                    "column `{name}` has {} values, expected {rows}",
                    values.len()
                )));
            }
        }
        Ok(Self { columns, data })
    }

    /// Builds a table from rows, each with one value per column.
    pub fn from_rows(columns: Vec<String>, rows: Vec<Vec<String>>) -> Result<Self> {
        let mut data: Vec<Vec<String>> = columns
            .iter()
            .map(|_| Vec::with_capacity(rows.len()))
            .collect();
        for (r, row) in rows.into_iter().enumerate() {
            if row.len() != columns.len() {
                return Err(Error::Table(format!(
                    "row {r} has {} values, expected {}",
                    row.len(),
                    columns.len()
                )));
            }
            for (column, value) in data.iter_mut().zip(row) {
                column.push(value);
            }
        }
        Self::new(columns, data)
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn n_rows(&self) -> usize {
        self.data.first().map_or(0, Vec::len)
    }

    /// The values of a column, or an error naming the column if it does not exist.
    pub fn column(&self, name: &str) -> Result<&[String]> {
        self.columns
            .iter()
            .position(|c| c == name)
            .map(|i| self.data[i].as_slice())
            .ok_or_else(|| Error::MissingColumn(name.to_string()))
    }

    /// The value at a row and column index.
    pub fn value(&self, row: usize, column: usize) -> &str {
        &self.data[column][row]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_ragged_columns() {
        let err = Table::new(
            vec!["a".into(), "b".into()],
            vec![vec!["1".into()], vec!["1".into(), "2".into()]],
        )
        .unwrap_err();
        assert!(matches!(err, Error::Table(_)));
    }

    #[test]
    fn rejects_duplicate_column_names() {
        let err = Table::new(vec!["a".into(), "a".into()], vec![vec![], vec![]]).unwrap_err();
        assert!(matches!(err, Error::Table(_)));
    }

    #[test]
    fn from_rows_is_column_major() {
        let table = Table::from_rows(
            vec!["a".into(), "b".into()],
            vec![vec!["1".into(), "x".into()], vec!["2".into(), "y".into()]],
        )
        .unwrap();
        assert_eq!(table.column("b").unwrap(), ["x", "y"]);
        assert_eq!(table.n_rows(), 2);
        assert_eq!(table.column("c"), Err(Error::MissingColumn("c".into())));
    }
}
