# This runs the overall tests against the naive_single R implementation.
# library(testthat); library(singlepp.tests); source("setup.R"); source("test-single.R")

test_that("single reference, no fine tuning", {
    ngenes <- 5000
    nlabels <- 5

    # Setting up the data.
    set.seed(10000)
    mat <- matrix(rnorm(ngenes * 100), nrow=ngenes)
    ref <- matrix(rnorm(ngenes * 20), nrow=ngenes)
    labels <- mock.labels(ncol(ref), nlabels)
    markers <- mock.pairwise.markers(ngenes, nlabels, ntop = 20)

    res <- naive_single(mat, ref, labels, markers, fine.tune = FALSE)
    obs <- classify_single(mat, ref, labels, markers, fine_tune = FALSE)
    expect_equal(obs$scores, res$scores)
    expect_identical(obs$best, res$best)
    expect_equal(obs$delta, res$delta)
})

test_that("single reference, standard fine tuning", {
    ngenes <- 1000
    nlabels <- 4

    # Setting up the data.
    set.seed(20000)
    mat <- matrix(rnorm(ngenes * 100), nrow=ngenes)
    ref <- matrix(rnorm(ngenes * 20), nrow=ngenes)
    labels <- mock.labels(ncol(ref), nlabels)
    markers <- mock.pairwise.markers(ngenes, nlabels, ntop = 20)

    # Running the naive_single pipeline.
    res <- naive_single(mat, ref, labels, markers)
    obs <- classify_single(mat, ref, labels, markers)
    expect_equal(obs$scores, res$scores)
    expect_identical(obs$best, res$best)
    expect_equal(obs$delta, res$delta)
})

test_that("single reference, tight fine tuning", {
    ngenes <- 1000
    nlabels <- 6

    # Setting up the data.
    set.seed(30000)
    mat <- matrix(rnorm(ngenes * 100), nrow=ngenes)
    ref <- matrix(rnorm(ngenes * 20), nrow=ngenes)
    labels <- mock.labels(ncol(ref), nlabels)
    markers <- mock.pairwise.markers(ngenes, nlabels, ntop = 20)

    # Running the naive_single pipeline.
    res <- naive_single(mat, ref, labels, markers, tune.thresh=0.01)
    obs <- classify_single(mat, ref, labels, markers, tune_thresh=0.01)
    expect_equal(obs$scores, res$scores)
    expect_identical(obs$best, res$best)
    expect_equal(obs$delta, res$delta)
})

test_that("single reference, different top", {
    ngenes <- 1000
    nlabels <- 3

    # Setting up the data.
    set.seed(40000)
    mat <- matrix(rnorm(ngenes * 100), nrow=ngenes)
    ref <- matrix(rnorm(ngenes * 20), nrow=ngenes)
    labels <- mock.labels(ncol(ref), nlabels)
    markers <- mock.pairwise.markers(ngenes, nlabels, ntop = 10)

    # Running the naive_single pipeline.
    res <- naive_single(mat, ref, labels, markers)
    obs <- classify_single(mat, ref, labels, markers)
    expect_equal(obs$scores, res$scores)
    expect_identical(obs$best, res$best)
    expect_equal(obs$delta, res$delta)
})
