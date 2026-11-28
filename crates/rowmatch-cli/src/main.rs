//! The `rowmatch` command.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use clap::{Args, Parser, Subcommand};
use rowmatch_core::eval::pairwise_score;
use rowmatch_core::synth::{SynthOptions, generate};
use rowmatch_core::{Config, Dedupe, Deduper, Explanation, FieldConfig, Metric, Normalizer, Table};

#[derive(Parser)]
#[command(
    name = "rowmatch",
    version,
    about = "Find the rows that describe the same real-world thing"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Group the rows of a CSV file that are the same entity
    Dedupe(DedupeArgs),
    /// Show, field by field, why two rows did or did not match
    Explain(ExplainArgs),
    /// Write a synthetic CSV of company records with known duplicates
    Synth(SynthArgs),
}

#[derive(Args)]
struct Setup {
    /// CSV file with a header row
    input: PathBuf,
    /// TOML configuration file
    #[arg(short, long, conflicts_with = "field")]
    config: Option<PathBuf>,
    /// A field to compare, as column[:metric[:normalizer]]. Repeat for several fields.
    /// Metrics: exact, jaro_winkler, levenshtein, token_set. Normalizers: none, text, company, digits.
    #[arg(short, long, value_name = "SPEC")]
    field: Vec<String>,
    /// Probability at or above which two rows are a match (overrides the configuration)
    #[arg(short, long)]
    threshold: Option<f64>,
    /// The character between columns: `,`, `;` or `tab`. Read off the header row when not given.
    #[arg(short, long, value_name = "CHAR", value_parser = parse_delimiter)]
    delimiter: Option<u8>,
}

#[derive(Args)]
struct DedupeArgs {
    #[command(flatten)]
    setup: Setup,
    /// Where to write the input rows with a cluster column added (default: standard output)
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// The name of the added column
    #[arg(long, value_name = "NAME", default_value = "cluster_id")]
    cluster_column: String,
    /// Also write the scored pairs to this CSV file
    #[arg(long)]
    pairs: Option<PathBuf>,
    /// A column holding the true entity of each row; prints precision and recall against it.
    /// Rows where it is empty are left out of the score.
    #[arg(long)]
    truth: Option<String>,
    /// Print the run statistics, the learned model and the score as one JSON document:
    /// on standard output when --out is given, otherwise on standard error
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct ExplainArgs {
    #[command(flatten)]
    setup: Setup,
    /// The two rows to explain, counted from 0 without the header: for example 12,407
    #[arg(short, long, value_name = "A,B")]
    rows: String,
    /// Print the explanation as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct SynthArgs {
    /// Number of distinct companies
    #[arg(short, long, default_value_t = 1000)]
    entities: usize,
    /// Seed; the same seed gives the same file
    #[arg(short, long, default_value_t = 1)]
    seed: u64,
    /// Where to write the CSV (default: standard output)
    #[arg(short, long)]
    out: Option<PathBuf>,
}

fn main() -> ExitCode {
    let outcome = match Cli::parse().command {
        Command::Dedupe(args) => dedupe(args),
        Command::Explain(args) => explain(args),
        Command::Synth(args) => synth(args),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        // The reader of our output went away (`rowmatch ... | head`): not an error.
        Err(error) if is_broken_pipe(&error) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error:?}");
            ExitCode::FAILURE
        }
    }
}

fn is_broken_pipe(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        let io_error = match cause.downcast_ref::<csv::Error>().map(csv::Error::kind) {
            Some(csv::ErrorKind::Io(io_error)) => Some(io_error),
            _ => cause.downcast_ref::<io::Error>(),
        };
        io_error.is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
    })
}

fn parse_delimiter(text: &str) -> Result<u8, String> {
    match text {
        "tab" | "\\t" | "\t" => Ok(b'\t'),
        _ if text.len() == 1 => Ok(text.as_bytes()[0]),
        _ => Err("expected one character, or `tab`".into()),
    }
}

/// The separator of a CSV file, worked out from its first lines.
///
/// Comma, semicolon (what spreadsheets write in many locales) and tab are each tried on the
/// first records. The one that splits them all into the same number of fields, two or more,
/// wins; among several, the one that gives the most fields, and then the one that is not
/// followed by a space in the header ("last, first;city" is separated by semicolons). A file
/// with a single column has no separator to find and is read with commas.
fn sniff_delimiter(start: &[u8]) -> u8 {
    // The buffer may end in the middle of a line; only whole lines are looked at.
    let whole = match start.iter().rposition(|&byte| byte == b'\n') {
        Some(end) => &start[..=end],
        None => start,
    };
    let header = whole.split(|&byte| byte == b'\n').next().unwrap_or(whole);
    let mut best = (b',', (false, 0usize, 0isize));
    for &candidate in b",;\t" {
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(candidate)
            .has_headers(false)
            .flexible(true)
            .from_reader(whole);
        let mut fields = reader
            .byte_records()
            .take(20)
            .map_while(|record| record.ok())
            .map(|record| record.len());
        let Some(first) = fields.next() else {
            continue;
        };
        let consistent = first >= 2 && fields.all(|n| n == first);
        let spaced = header
            .windows(2)
            .filter(|pair| pair[0] == candidate && pair[1] == b' ')
            .count();
        let score = (
            consistent,
            if consistent { first } else { 0 },
            -(spaced as isize),
        );
        if score > best.1 {
            best = (candidate, score);
        }
    }
    best.0
}

/// A CSV file in memory, with what is needed to write it back the way it came.
struct Input {
    table: Table,
    /// The header row as written. The table names a column without a header by its position.
    header: Vec<String>,
    delimiter: u8,
    /// The file started with a UTF-8 byte order mark, as spreadsheets write it.
    bom: bool,
    /// Lines end in CR LF.
    crlf: bool,
}

/// Says what is wrong with a file in terms of the file, not of the parser.
fn csv_error(path: &Path, what: &str, error: csv::Error) -> anyhow::Error {
    if matches!(error.kind(), csv::ErrorKind::Utf8 { .. }) {
        anyhow!(
            "{}: {what} is not UTF-8 text. Save the file as \"CSV UTF-8\" in the spreadsheet \
             program, or convert it, and run this again",
            path.display()
        )
    } else {
        anyhow::Error::new(error).context(format!("{}: cannot read {what}", path.display()))
    }
}

fn read_csv(path: &Path, delimiter: Option<u8>) -> Result<Input> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut file = BufReader::with_capacity(1 << 16, file);
    let start = file
        .fill_buf()
        .with_context(|| format!("cannot read {}", path.display()))?;
    let bom = start.starts_with(b"\xEF\xBB\xBF");
    let crlf = start
        .iter()
        .position(|&byte| byte == b'\n')
        .is_some_and(|end| end > 0 && start[end - 1] == b'\r');
    let delimiter = delimiter.unwrap_or_else(|| sniff_delimiter(start));

    let mut reader = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .trim(csv::Trim::Headers)
        .from_reader(file);
    let header: Vec<String> = reader
        .headers()
        .map_err(|error| csv_error(path, "the header row", error))?
        .iter()
        .map(str::to_string)
        .collect();
    if header.is_empty() {
        bail!("{} is empty: it needs a header row", path.display());
    }
    // Spreadsheets export empty columns without a header; those are named by their position.
    let columns: Vec<String> = header
        .iter()
        .enumerate()
        .map(|(index, name)| {
            if name.is_empty() {
                format!("column {}", index + 1)
            } else {
                name.clone()
            }
        })
        .collect();
    for (index, name) in columns.iter().enumerate() {
        if let Some(earlier) = columns[..index].iter().position(|other| other == name) {
            bail!(
                "{}: the header row names `{name}` twice (columns {} and {}); every column needs \
                 its own name",
                path.display(),
                earlier + 1,
                index + 1
            );
        }
    }
    let mut data: Vec<Vec<String>> = vec![Vec::new(); columns.len()];
    for (index, record) in reader.records().enumerate() {
        let record = record.map_err(|error| csv_error(path, &format!("row {index}"), error))?;
        for (column, value) in data.iter_mut().zip(record.iter()) {
            column.push(value.to_string());
        }
    }
    let table = Table::new(columns, data).with_context(|| format!("{}", path.display()))?;
    Ok(Input {
        table,
        header,
        delimiter,
        bom,
        crlf,
    })
}

fn metric_named(name: &str) -> Option<Metric> {
    Some(match name {
        "jaro_winkler" => Metric::JaroWinkler,
        "exact" => Metric::Exact,
        "levenshtein" => Metric::Levenshtein,
        "token_set" => Metric::TokenSet,
        _ => return None,
    })
}

fn normalizer_named(name: &str) -> Option<Normalizer> {
    Some(match name {
        "text" => Normalizer::Text,
        "none" => Normalizer::None,
        "company" => Normalizer::Company,
        "digits" => Normalizer::Digits,
        _ => return None,
    })
}

/// Reads `column[:metric[:normalizer]]`. A column name may itself contain colons: `columns` are
/// the names in the file, and the longest one that fits wins.
fn parse_field(spec: &str, columns: &[String]) -> Result<FieldConfig> {
    let field = |column: &str, metric, normalizer| {
        Ok(FieldConfig::new(column, metric).normalize(normalizer))
    };
    let known = |column: &str| columns.iter().any(|c| c == column);
    if known(spec) {
        return field(spec, Metric::JaroWinkler, Normalizer::Text);
    }
    if let Some((column, metric)) = spec.rsplit_once(':')
        && known(column)
        && let Some(metric) = metric_named(metric)
    {
        return field(column, metric, Normalizer::Text);
    }
    if let Some((rest, normalizer)) = spec.rsplit_once(':')
        && let Some((column, metric)) = rest.rsplit_once(':')
        && known(column)
        && let (Some(metric), Some(normalizer)) =
            (metric_named(metric), normalizer_named(normalizer))
    {
        return field(column, metric, normalizer);
    }

    // No column of the file fits, so read it plainly; a wrong column name is reported later
    // together with the names the file does have.
    let mut parts = spec.split(':');
    let column = parts
        .next()
        .filter(|c| !c.is_empty())
        .with_context(|| format!("empty column in `{spec}`"))?;
    let metric = match parts.next() {
        None => Metric::JaroWinkler,
        Some(name) => {
            metric_named(name).with_context(|| format!("unknown metric `{name}` in `{spec}`"))?
        }
    };
    let normalizer = match parts.next() {
        None => Normalizer::Text,
        Some(name) => normalizer_named(name)
            .with_context(|| format!("unknown normalizer `{name}` in `{spec}`"))?,
    };
    if parts.next().is_some() {
        bail!("too many parts in `{spec}`; expected column[:metric[:normalizer]]");
    }
    field(column, metric, normalizer)
}

fn load_config(setup: &Setup, columns: &[String]) -> Result<Config> {
    let mut config = match (&setup.config, setup.field.is_empty()) {
        (Some(path), _) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("cannot read {}", path.display()))?;
            toml::from_str(&text)
                .with_context(|| format!("{} is not a valid configuration", path.display()))?
        }
        (None, false) => Config::new(
            setup
                .field
                .iter()
                .map(|s| parse_field(s, columns))
                .collect::<Result<_>>()?,
        ),
        (None, true) => bail!("say what to compare: pass --config FILE or at least one --field"),
    };
    if let Some(threshold) = setup.threshold {
        config.threshold = threshold;
    }
    Ok(config)
}

/// Fails with the names the file does have when the configuration (or `extra`) names a column
/// it does not.
fn check_columns(setup: &Setup, table: &Table, config: &Config, extra: Option<&str>) -> Result<()> {
    let fields = config.fields.iter().map(|f| f.column.as_str());
    let blocking = config.blocking.iter().flat_map(|rule| {
        let keys = rule.keys.iter().map(|k| k.column.as_str());
        keys.chain(rule.tokens.as_deref())
            .chain(rule.minhash.as_deref())
    });
    for name in fields.chain(blocking).chain(extra) {
        if !table.columns().iter().any(|c| c == name) {
            let hint = if table.columns().len() == 1 && setup.delimiter.is_none() {
                ". If the file has several columns, name the character between them with --delimiter"
            } else {
                ""
            };
            bail!(
                "column `{name}` is not in {}; its columns are: {}{hint}",
                setup.input.display(),
                table.columns().join(", ")
            );
        }
    }
    Ok(())
}

/// Reads the file and the configuration and checks them against each other.
fn prepare(setup: &Setup, extra_column: Option<&str>) -> Result<(Input, Deduper)> {
    let input = read_csv(&setup.input, setup.delimiter)?;
    let config = load_config(setup, input.table.columns())?;
    check_columns(setup, &input.table, &config, extra_column)?;
    Ok((input, Deduper::new(config)?))
}

fn run(deduper: &Deduper, table: &Table) -> Result<(Dedupe, f64)> {
    let started = Instant::now();
    let result = deduper.dedupe(table)?;
    Ok((result, started.elapsed().as_secs_f64()))
}

/// Catches a mistyped folder before the run instead of after it, without touching the file.
fn check_writable(path: &Path) -> Result<()> {
    match path.parent() {
        Some(folder) if !folder.as_os_str().is_empty() && !folder.is_dir() => bail!(
            "cannot write {}: the folder {} does not exist",
            path.display(),
            folder.display()
        ),
        _ => Ok(()),
    }
}

/// Whether two paths name the same file, whether or not it exists yet.
fn same_file(a: &Path, b: &Path) -> bool {
    let resolve = |path: &Path| -> Option<PathBuf> {
        if let Ok(resolved) = path.canonicalize() {
            return Some(resolved);
        }
        let folder = match path.parent() {
            Some(folder) if !folder.as_os_str().is_empty() => folder,
            _ => Path::new("."),
        };
        Some(folder.canonicalize().ok()?.join(path.file_name()?))
    };
    match (resolve(a), resolve(b)) {
        // File names differ only by case on Windows and, usually, on macOS.
        (Some(a), Some(b)) if cfg!(any(windows, target_os = "macos")) => {
            a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
        }
        (Some(a), Some(b)) => a == b,
        _ => a == b,
    }
}

/// How a CSV file is written: like the one that was read.
#[derive(Clone, Copy)]
struct Dialect {
    delimiter: u8,
    bom: bool,
    crlf: bool,
}

impl Dialect {
    const PLAIN: Self = Self {
        delimiter: b',',
        bom: false,
        crlf: false,
    };
}

/// A writer to `path`, or to standard output. The byte order mark only goes into files: on
/// standard output it would land in the middle of whatever the output is piped into.
fn csv_writer(path: Option<&Path>, dialect: Dialect) -> Result<csv::Writer<Box<dyn Write>>> {
    let target: Box<dyn Write> = match path {
        Some(path) => {
            let mut file =
                File::create(path).with_context(|| format!("cannot write {}", path.display()))?;
            if dialect.bom {
                file.write_all(b"\xEF\xBB\xBF")?;
            }
            Box::new(file)
        }
        None => Box::new(io::stdout().lock()),
    };
    let terminator = if dialect.crlf {
        csv::Terminator::CRLF
    } else {
        csv::Terminator::Any(b'\n')
    };
    Ok(csv::WriterBuilder::new()
        .delimiter(dialect.delimiter)
        .terminator(terminator)
        .from_writer(target))
}

/// Writes to standard output and reports a closed pipe as an error instead of panicking.
fn print(text: &str) -> Result<()> {
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())?;
    out.flush()?;
    Ok(())
}

fn dedupe(args: DedupeArgs) -> Result<()> {
    let (input, deduper) = prepare(&args.setup, args.truth.as_deref())?;
    let table = &input.table;
    if table.columns().contains(&args.cluster_column) {
        bail!(
            "{} already has a `{}` column; choose another name with --cluster-column",
            args.setup.input.display(),
            args.cluster_column
        );
    }
    if let Some(pairs) = &args.pairs {
        if same_file(pairs, &args.setup.input) {
            bail!("--pairs names the input file, which it would overwrite");
        }
        if args.out.as_deref().is_some_and(|out| same_file(out, pairs)) {
            bail!("--out and --pairs name the same file");
        }
    }
    for path in [&args.out, &args.pairs].into_iter().flatten() {
        check_writable(path)?;
    }

    let (result, seconds) = run(&deduper, table)?;

    let dialect = Dialect {
        delimiter: input.delimiter,
        bom: input.bom,
        crlf: input.crlf,
    };
    // The pairs go first: if the clusters are piped into something that stops reading early,
    // the file asked for is still complete.
    if let Some(path) = &args.pairs {
        let mut writer = csv_writer(
            Some(path),
            Dialect {
                bom: false,
                ..dialect
            },
        )?;
        writer.write_record(["row_a", "row_b", "probability"])?;
        for pair in &result.pairs {
            writer.write_record([
                pair.a.to_string(),
                pair.b.to_string(),
                format!("{:.6}", pair.probability),
            ])?;
        }
        writer.flush()?;
    }

    let mut writer = csv_writer(args.out.as_deref(), dialect)?;
    writer.write_record(
        input
            .header
            .iter()
            .map(String::as_str)
            .chain([args.cluster_column.as_str()]),
    )?;
    for (row, cluster) in result.cluster_ids.iter().enumerate() {
        let cluster = cluster.to_string();
        writer.write_record(
            (0..table.columns().len())
                .map(|c| table.value(row, c))
                .chain([cluster.as_str()]),
        )?;
    }
    writer.flush()?;
    drop(writer);

    // Rows without a true entity cannot be judged either way, so they are left out.
    let score = match &args.truth {
        Some(column) => {
            let truth = table.column(column)?;
            let known: Vec<usize> = (0..truth.len()).filter(|&r| !truth[r].is_empty()).collect();
            let predicted: Vec<u32> = known.iter().map(|&r| result.cluster_ids[r]).collect();
            let actual: Vec<&str> = known.iter().map(|&r| truth[r].as_str()).collect();
            Some((
                column,
                pairwise_score(&predicted, &actual),
                truth.len() - known.len(),
            ))
        }
        None => None,
    };

    let stats = &result.stats;
    if args.json {
        let mut report =
            serde_json::json!({ "seconds": seconds, "stats": stats, "model": result.model });
        if let Some((column, score, unknown)) = &score {
            report["score"] = serde_json::json!({
                "truth": column, "rows_without_truth": unknown, "result": score,
            });
        }
        let report = serde_json::to_string_pretty(&report)?;
        if args.out.is_some() {
            print(&format!("{report}\n"))?;
        } else {
            eprintln!("{report}");
        }
        return Ok(());
    }

    eprintln!(
        "{} rows, {} candidate pairs out of {} possible",
        stats.rows, stats.candidate_pairs, stats.total_pairs
    );
    eprintln!(
        "{} matched pairs, {} entities, {} of them with duplicates ({} rows), largest cluster {}",
        stats.matched_pairs,
        stats.clusters,
        stats.duplicate_clusters,
        stats.duplicate_rows,
        stats.largest_cluster
    );
    if stats.unfollowed_matches > 0 {
        eprintln!(
            "{} of the matched pairs join no clusters: the clusters they link have too few matches between them",
            stats.unfollowed_matches
        );
    }
    if stats.oversized_blocks > 0 {
        eprintln!(
            "{} blocks were larger than max_block_size and were skipped",
            stats.oversized_blocks
        );
    }
    if result.model.equal_only {
        eprintln!(
            "note: only one field has values that differ between rows, so nothing can back it up: \
             rows are matched when that field is equal"
        );
    }
    if !result.model.converged {
        eprintln!(
            "warning: the model did not settle in {} iterations; treat the result with care",
            result.model.iterations
        );
    }
    eprintln!("done in {seconds:.2} s");
    if let Some((column, score, unknown)) = score {
        eprintln!(
            "against `{column}`: precision {:.4}, recall {:.4}, F1 {:.4} ({} of {} true pairs found, {} predicted)",
            score.precision,
            score.recall,
            score.f1,
            score.correct_pairs,
            score.true_pairs,
            score.predicted_pairs
        );
        if unknown > 0 {
            eprintln!("{unknown} rows with an empty `{column}` were left out of the score");
        }
    }
    Ok(())
}

fn explain(args: ExplainArgs) -> Result<()> {
    let (a, b) = args
        .rows
        .split_once(',')
        .and_then(|(a, b)| {
            Some((
                a.trim().parse::<usize>().ok()?,
                b.trim().parse::<usize>().ok()?,
            ))
        })
        .with_context(|| {
            format!(
                "--rows expects two row numbers such as 12,407; got `{}`",
                args.rows
            )
        })?;
    if a == b {
        bail!("--rows expects two different rows; got row {a} twice");
    }
    let (input, deduper) = prepare(&args.setup, None)?;
    let rows = input.table.n_rows();
    for row in [a, b] {
        if row >= rows {
            bail!(
                "row {row} is out of range: {} has {rows} rows, counted from 0 without the header",
                args.setup.input.display()
            );
        }
    }
    let (result, _) = run(&deduper, &input.table)?;
    let explanation = result.explain(a, b)?;
    if args.json {
        print(&format!(
            "{}\n",
            serde_json::to_string_pretty(&explanation)?
        ))
    } else {
        print(&explanation_text(&explanation)?)
    }
}

fn explanation_text(e: &Explanation) -> Result<String> {
    let would_match = e.probability >= e.threshold;
    let verdict = if e.is_match && !e.same_cluster {
        "match, but kept in separate clusters: too few of the pairs between the two clusters match"
    } else if e.is_match {
        "match"
    } else if e.not_compared && would_match && e.same_cluster {
        "not compared (blocking never proposed this pair), but in the same cluster through other rows"
    } else if e.not_compared && would_match {
        "not matched: blocking never proposed this pair, so the rows were not compared"
    } else if e.same_cluster {
        "not a direct match, but in the same cluster through other rows"
    } else {
        "no match"
    };
    let mut text = String::new();
    writeln!(text, "rows {} and {}: {verdict}", e.row_a, e.row_b)?;
    writeln!(
        text,
        "probability {:.4} (threshold {})",
        e.probability, e.threshold
    )?;
    writeln!(text)?;
    writeln!(text, "{:>8}  {:<12} evidence", "bits", "field")?;
    writeln!(
        text,
        "{:>+8.2}  {:<12} how rare matches are among all pairs of rows",
        e.prior_weight, "(prior)"
    )?;
    for field in &e.fields {
        let detail = match field.similarity {
            Some(s) if s < 1.0 => format!("{} ({s:.3})", field.level),
            _ => field.level.clone(),
        };
        writeln!(
            text,
            "{:>+8.2}  {:<12} {detail}: \"{}\" vs \"{}\"",
            field.weight, field.column, field.value_a, field.value_b
        )?;
    }
    writeln!(text, "{:>+8.2}  total", e.weight)?;
    Ok(text)
}

fn synth(args: SynthArgs) -> Result<()> {
    if let Some(path) = &args.out {
        check_writable(path)?;
    }
    let synth = generate(&SynthOptions {
        entities: args.entities,
        seed: args.seed,
        ..SynthOptions::default()
    });
    let mut writer = csv_writer(args.out.as_deref(), Dialect::PLAIN)?;
    writer.write_record(
        synth
            .table
            .columns()
            .iter()
            .map(String::as_str)
            .chain(["entity_id"]),
    )?;
    for row in 0..synth.table.n_rows() {
        let entity = synth.truth[row].to_string();
        writer.write_record(
            (0..3)
                .map(|c| synth.table.value(row, c))
                .chain([entity.as_str()]),
        )?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_specs() {
        let field = parse_field("name", &[]).unwrap();
        assert_eq!(
            (field.compare, field.normalize),
            (Metric::JaroWinkler, Normalizer::Text)
        );
        let field = parse_field("tax_id:exact:digits", &[]).unwrap();
        assert_eq!(
            (field.column.as_str(), field.compare, field.normalize),
            ("tax_id", Metric::Exact, Normalizer::Digits)
        );
        assert!(parse_field("", &[]).is_err());
        assert!(parse_field("name:soundex", &[]).is_err());
        assert!(parse_field("name:exact:text:extra", &[]).is_err());
    }

    #[test]
    fn field_specs_follow_the_columns_of_the_file() {
        let columns: Vec<String> = ["addr:city", "name", "name:exact"]
            .map(String::from)
            .to_vec();
        let parsed = |spec: &str| {
            let field = parse_field(spec, &columns).unwrap();
            (field.column, field.compare, field.normalize)
        };
        assert_eq!(
            parsed("addr:city"),
            ("addr:city".into(), Metric::JaroWinkler, Normalizer::Text)
        );
        assert_eq!(
            parsed("addr:city:exact"),
            ("addr:city".into(), Metric::Exact, Normalizer::Text)
        );
        assert_eq!(
            parsed("addr:city:token_set:none"),
            ("addr:city".into(), Metric::TokenSet, Normalizer::None)
        );
        // A column that looks like a spec is still that column.
        assert_eq!(
            parsed("name:exact"),
            ("name:exact".into(), Metric::JaroWinkler, Normalizer::Text)
        );
        assert_eq!(
            parsed("name:levenshtein"),
            ("name".into(), Metric::Levenshtein, Normalizer::Text)
        );
        assert!(parse_field("addr:town", &columns).is_err());
    }

    #[test]
    fn delimiters_are_worked_out_from_the_first_lines() {
        assert_eq!(sniff_delimiter(b"name,city\nA;B,C\n"), b',');
        assert_eq!(sniff_delimiter(b"name;city;tax\n1,5;2;3\n"), b';');
        assert_eq!(sniff_delimiter(b"name\tcity\n"), b'\t');
        assert_eq!(sniff_delimiter(b"\"a;b;c\",city\n"), b',');
        assert_eq!(sniff_delimiter(b"name\n"), b',');
        assert_eq!(sniff_delimiter(b""), b',');
        // A comma inside the values of a file separated by something else.
        assert_eq!(
            sniff_delimiter(b"last, first;city\nSmith, John;Cluj\nPop, Ana;Iasi\n"),
            b';'
        );
        assert_eq!(
            sniff_delimiter(b"last, first\tcity\nSmith, John\tCluj\n"),
            b'\t'
        );
        // The data decides when the header alone cannot: one comma, one semicolon.
        assert_eq!(sniff_delimiter(b"a,b;c\n1,2;3,4\n5;6\n"), b';');
        // A last line cut off by the end of the buffer is not counted.
        assert_eq!(sniff_delimiter(b"a;b;c\n1;2;3\n4;5"), b';');
        assert_eq!(parse_delimiter("tab"), Ok(b'\t'));
        assert_eq!(parse_delimiter(";"), Ok(b';'));
        assert!(parse_delimiter(";;").is_err());
    }

    #[test]
    fn the_same_file_is_recognised_under_another_spelling() {
        let folder = std::env::temp_dir();
        let plain = folder.join("rowmatch-same-file-test.csv");
        let dotted = folder.join(".").join("rowmatch-same-file-test.csv");
        assert!(same_file(&plain, &dotted));
        assert!(!same_file(
            &plain,
            &folder.join("rowmatch-other-file-test.csv")
        ));
        assert!(same_file(Path::new("out.csv"), Path::new("./out.csv")));
    }

    fn explanation(is_match: bool, not_compared: bool, same_cluster: bool) -> String {
        let text = explanation_text(&Explanation {
            row_a: 1,
            row_b: 2,
            probability: 0.95,
            weight: 4.2,
            prior_weight: -9.0,
            threshold: 0.9,
            is_match,
            not_compared,
            same_cluster,
            fields: Vec::new(),
        })
        .unwrap();
        text.lines().next().unwrap().to_string()
    }

    #[test]
    fn every_outcome_has_its_own_verdict() {
        assert_eq!(explanation(true, false, true), "rows 1 and 2: match");
        assert!(explanation(true, false, false).contains("kept in separate clusters"));
        assert!(explanation(false, true, false).starts_with("rows 1 and 2: not matched"));
        let through_others = explanation(false, true, true);
        assert!(through_others.contains("not compared"));
        assert!(through_others.contains("same cluster through other rows"));
    }

    #[test]
    fn cli_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
