test_that("getTSQ07threads() and setTSQ07threads() work as expected", {
    # works with integer input
    ret <- setTSQ07threads(2L)
    expect_null(ret)
    expect_equal(getTSQ07threads(), 2L)

    # works with float input
    ret <- setTSQ07threads(1.0)
    expect_null(ret)
    expect_equal(getTSQ07threads(), 1L)

    # setting to any negative number sets max threads to -1
    ret <- setTSQ07threads(-312L)
    expect_null(ret)
    expect_equal(getTSQ07threads(), -1L)
})
