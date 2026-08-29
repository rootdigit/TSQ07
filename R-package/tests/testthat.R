library(testthat)
library(tsq07)  # nolint: unused_import.

test_check(
    package = "tsq07"
    , stop_on_failure = TRUE
    , stop_on_warning = FALSE
    , reporter = testthat::SummaryReporter$new()
)
