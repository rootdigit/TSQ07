#' @name setTSQ07Threads
#' @title Set maximum number of threads used by TSQ07
#' @description TSQ07 attempts to speed up many operations by using multi-threading.
#'              The number of threads used in those operations can be controlled via the
#'              \code{num_threads} parameter passed through \code{params} to functions like
#'              \link{tsq.train} and \link{tsq.Dataset}. However, some operations (like materializing
#'              a model from a text file) are done via code paths that don't explicitly accept thread-control
#'              configuration.
#'
#'              Use this function to set the maximum number of threads TSQ07 will use for such operations.
#'
#'              This function affects all TSQ07 operations in the same process.
#'
#'              So, for example, if you call \code{setTSQ07threads(4)}, no other multi-threaded TSQ07
#'              operation in the same process will use more than 4 threads.
#'
#'              Call \code{setTSQ07threads(-1)} to remove this limitation.
#' @param num_threads maximum number of threads to be used by TSQ07 in multi-threaded operations
#' @return NULL
#' @seealso \link{getTSQ07threads}
#' @export
setTSQ07threads <- function(num_threads) {
    .Call(
        TSQ07_SetMaxThreads_R,
        num_threads
    )
    return(invisible(NULL))
}

#' @name getTSQ07Threads
#' @title Get default number of threads used by TSQ07
#' @description TSQ07 attempts to speed up many operations by using multi-threading.
#'              The number of threads used in those operations can be controlled via the
#'              \code{num_threads} parameter passed through \code{params} to functions like
#'              \link{tsq.train} and \link{tsq.Dataset}. However, some operations (like materializing
#'              a model from a text file) are done via code paths that don't explicitly accept thread-control
#'              configuration.
#'
#'              Use this function to see the default number of threads TSQ07 will use for such operations.
#' @return number of threads as an integer. \code{-1} means that in situations where parameter \code{num_threads} is
#'         not explicitly supplied, TSQ07 will choose a number of threads to use automatically.
#' @seealso \link{setTSQ07threads}
#' @export
getTSQ07threads <- function() {
    out <- 0L
    .Call(
        TSQ07_GetMaxThreads_R,
        out
    )
    return(out)
}
