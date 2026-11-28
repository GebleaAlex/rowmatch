//! The native half of the `rowmatch` Python package.
//!
//! The boundary is deliberately narrow: columns of optional strings go in together with the
//! configuration as JSON, and structured results come back as JSON. The Python side
//! (`python/rowmatch`) turns that into a pleasant API.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rowmatch_core::cluster::cohesive_clusters;
use rowmatch_core::{Config, Dedupe, Deduper, Table};

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// The outcome of a deduplication run.
#[pyclass(name = "DedupeResult", module = "rowmatch._rowmatch", frozen)]
struct PyDedupe {
    inner: Dedupe,
}

#[pymethods]
impl PyDedupe {
    /// One cluster id per row; rows with the same id are the same entity.
    #[getter]
    fn cluster_ids(&self) -> Vec<u32> {
        self.inner.cluster_ids.clone()
    }

    /// Compared pairs kept for review, as `(row_a, row_b, probability)`.
    #[getter]
    fn pairs(&self) -> Vec<(u32, u32, f64)> {
        self.inner
            .pairs
            .iter()
            .map(|p| (p.a, p.b, p.probability))
            .collect()
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }

    fn stats_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.stats).map_err(value_error)
    }

    fn model_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.model).map_err(value_error)
    }

    fn explain_json(&self, row_a: usize, row_b: usize) -> PyResult<String> {
        let explanation = self.inner.explain(row_a, row_b).map_err(value_error)?;
        serde_json::to_string(&explanation).map_err(value_error)
    }
}

/// Reads the configuration. serde_json ends its messages with a position in the JSON text, which
/// the Python caller never wrote and cannot use, so that part is dropped.
fn parse_config(config_json: &str) -> PyResult<Config> {
    serde_json::from_str(config_json).map_err(|error| {
        let message = error.to_string();
        let message = message.split(" at line ").next().unwrap_or(&message);
        PyValueError::new_err(format!("invalid configuration: {message}"))
    })
}

/// Raises `ValueError` if the configuration could not be run, without needing any data.
#[pyfunction]
fn check_config(config_json: &str) -> PyResult<()> {
    Deduper::new(parse_config(config_json)?).map_err(value_error)?;
    Ok(())
}

/// Runs a deduplication. `data[c]` holds the values of `columns[c]`; `None` is a missing value.
#[pyfunction]
fn dedupe(
    py: Python<'_>,
    columns: Vec<String>,
    data: Vec<Vec<Option<String>>>,
    config_json: &str,
) -> PyResult<PyDedupe> {
    let config = parse_config(config_json)?;
    let data = data
        .into_iter()
        .map(|column| column.into_iter().map(Option::unwrap_or_default).collect())
        .collect();
    let table = Table::new(columns, data).map_err(value_error)?;
    // The run touches no Python objects, so other Python threads may work meanwhile.
    let inner = py
        .detach(|| Deduper::new(config)?.dedupe(&table))
        .map_err(value_error)?;
    Ok(PyDedupe { inner })
}

/// Cluster ids for `rows` rows from scored links, with the cohesion rule of the engine.
#[pyfunction]
fn cluster(
    py: Python<'_>,
    rows: usize,
    links: Vec<(u32, u32, f64)>,
    cohesion: f64,
) -> PyResult<Vec<u32>> {
    if !(0.0..=1.0).contains(&cohesion) {
        return Err(value_error(format!(
            "cohesion must be between 0 and 1, got {cohesion}"
        )));
    }
    if rows > u32::MAX as usize {
        return Err(value_error("at most 4,294,967,295 rows are supported"));
    }
    for &(a, b, probability) in &links {
        if a as usize >= rows || b as usize >= rows {
            return Err(value_error(format!(
                "a link names row {}, but there are {rows} rows, counted from 0",
                a.max(b)
            )));
        }
        if a == b {
            return Err(value_error(format!("a link joins row {a} to itself")));
        }
        if probability.is_nan() {
            return Err(value_error(format!(
                "the link between rows {a} and {b} has no probability"
            )));
        }
    }
    Ok(py.detach(|| cohesive_clusters(rows, &links, cohesion)))
}

#[pymodule]
fn _rowmatch(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(dedupe, module)?)?;
    module.add_function(wrap_pyfunction!(check_config, module)?)?;
    module.add_function(wrap_pyfunction!(cluster, module)?)?;
    module.add_class::<PyDedupe>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
