#' @name tsq.make_serializable
#' @title Make a TSQ07 object serializable by keeping raw bytes
#' @description If a TSQ07 model object was produced with argument `serializable=FALSE`, the R object will not
#' be serializable (e.g. cannot save and load with \code{saveRDS} and \code{readRDS}) as it will lack the raw bytes
#' needed to reconstruct its underlying C++ object. This function can be used to forcibly produce those serialized
#' raw bytes and make the object serializable. Note that the object will be modified in-place.
#'
#'              \emph{New in version 4.0.0}
#'
#' @param model \code{tsq.Booster} object which was produced with `serializable=FALSE`.
#'
#' @return \code{tsq.Booster} (the same `model` object that was passed as input, as invisible).
#' @seealso \link{tsq.restore_handle}, \link{tsq.drop_serialized}.
#' @export
tsq.make_serializable <- function(model) {
  if (!.is_Booster(x = model)) {
    stop("tsq.make_serializable: model should be an ", sQuote("tsq.Booster", q = FALSE))
  }
  model$save_raw()
  return(invisible(model))
}
