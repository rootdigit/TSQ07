#' @name tsq.restore_handle
#' @title Restore the C++ component of a de-serialized TSQ07 model
#' @description After a TSQ07 model object is de-serialized through functions such as \code{save} or
#' \code{saveRDS}, its underlying C++ object will be blank and needs to be restored to able to use it. Such
#' object is restored automatically when calling functions such as \code{predict}, but this function can be
#' used to forcibly restore it beforehand. Note that the object will be modified in-place.
#'
#'              \emph{New in version 4.0.0}
#'
#' @details Be aware that fast single-row prediction configurations are not restored through this
#' function. If you wish to make fast single-row predictions using a \code{tsq.Booster} loaded this way,
#' call \link{tsq.configure_fast_predict} on the loaded \code{tsq.Booster} object.
#' @param model \code{tsq.Booster} object which was de-serialized and whose underlying C++ object and R handle
#' need to be restored.
#'
#' @return \code{tsq.Booster} (the same `model` object that was passed as input, invisibly).
#' @seealso \link{tsq.make_serializable}, \link{tsq.drop_serialized}.
#' @examples
#' \donttest{
#' library(tsq07)
#' \dontshow{setTSQ07threads(2L)}
#' \dontshow{data.table::setDTthreads(1L)}
#' data("agaricus.train")
#' model <- tsq07(
#'   agaricus.train$data
#'   , agaricus.train$label
#'   , params = list(objective = "binary")
#'   , nrounds = 5L
#'   , verbose = 0
#'   , num_threads = 2L
#' )
#' fname <- tempfile(fileext="rds")
#' saveRDS(model, fname)
#'
#' model_new <- readRDS(fname)
#' model_new$check_null_handle()
#' tsq.restore_handle(model_new)
#' model_new$check_null_handle()
#' }
#' @export
tsq.restore_handle <- function(model) {
  if (!.is_Booster(x = model)) {
    stop("tsq.restore_handle: model should be an ", sQuote("tsq.Booster", q = FALSE))
  }
  model$restore_handle()
  return(invisible(model))
}
