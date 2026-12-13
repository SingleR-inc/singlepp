# This runs the integration tests against the reference R implementation.
# library(testthat); library(singlepp.tests); source("setup.R"); source("test-integrate.R")

test_that("integrated references, no fine tuning", {
    ngenes <- 5000

    # Setting up the data.
    set.seed(10000)
    mat <- matrix(rnorm(ngenes * 100), nrow=ngenes)

    refs <- labels <- markers <- results <- vector("list", 3)
    for (i in seq_along(refs)) {
        nlabels <- 5 + i
        nprofiles <- 10 * i
        refs[[i]] <- matrix(rnorm(ngenes * nprofiles), nrow=ngenes)
        labels[[i]] <- mock.labels(nprofiles, nlabels)
        markers[[i]] <- mock.per.label.markers(ngenes, nlabels, ntop = 20)
        results[[i]] <- sample(nlabels, ncol(mat), replace=TRUE)
    }

    ref <- naive_integrate(mat, results, refs, labels, markers, fine.tune=FALSE)
    obs <- classify_integrate(mat, results, refs, labels, markers, fine_tune=FALSE)

    expect_identical(ref$best, obs$best)
    expect_equal(ref$scores, obs$scores)
    expect_equal(ref$delta, obs$delta)
})

test_that("integrated references, standard fine tuning", {
    ngenes <- 5000

    # Setting up the data.
    set.seed(10001)
    mat <- matrix(rnorm(ngenes * 100), nrow=ngenes)

    refs <- labels <- markers <- results <- vector("list", 3)
    for (i in seq_along(refs)) {
        nlabels <- 5 + i
        nprofiles <- 10 * i
        refs[[i]] <- matrix(rnorm(ngenes * nprofiles), nrow=ngenes)
        labels[[i]] <- mock.labels(nprofiles, nlabels)
        markers[[i]] <- mock.per.label.markers(ngenes, nlabels, ntop = 20)
        results[[i]] <- sample(nlabels, ncol(mat), replace=TRUE)
    }

    ref <- naive_integrate(mat, results, refs, labels, markers)
    obs <- classify_integrate(mat, results, refs, labels, markers)

    expect_identical(ref$best, obs$best)
    expect_equal(ref$scores, obs$scores)
    expect_equal(ref$delta, obs$delta)
})

test_that("integrated references, tight fine tuning", {
    ngenes <- 5000

    # Setting up the data.
    set.seed(10002)
    mat <- matrix(rnorm(ngenes * 100), nrow=ngenes)

    refs <- labels <- markers <- results <- vector("list", 3)
    for (i in seq_along(refs)) {
        nlabels <- 5 + i
        nprofiles <- 10 * i
        refs[[i]] <- matrix(rnorm(ngenes * nprofiles), nrow=ngenes)
        labels[[i]] <- mock.labels(nprofiles, nlabels)
        markers[[i]] <- mock.per.label.markers(ngenes, nlabels, ntop = 20)
        results[[i]] <- sample(nlabels, ncol(mat), replace=TRUE)
    }

    ref <- naive_integrate(mat, results, refs, labels, markers, tune.thresh=0.01)
    obs <- classify_integrate(mat, results, refs, labels, markers, tune_thresh=0.01)

    expect_identical(ref$best, obs$best)
    expect_equal(ref$scores, obs$scores)
    expect_equal(ref$delta, obs$delta)
})

test_that("integrated references, different quantile", {
    ngenes <- 5000

    # Setting up the data.
    set.seed(20000)
    mat <- matrix(rnorm(ngenes * 100), nrow=ngenes)

    refs <- labels <- markers <- results <- vector("list", 3)
    for (i in seq_along(refs)) {
        nlabels <- 5 + i
        nprofiles <- 10 * i
        refs[[i]] <- matrix(rnorm(ngenes * nprofiles), nrow=ngenes)
        labels[[i]] <- mock.labels(nprofiles, nlabels)
        markers[[i]] <- mock.per.label.markers(ngenes, nlabels, ntop = 20)
        results[[i]] <- sample(nlabels, ncol(mat), replace=TRUE)
    }

    ref <- naive_integrate(mat, results, refs, labels, markers, quantile = 0.7)
    obs <- classify_integrate(mat, results, refs, labels, markers, quantile = 0.7)

    expect_identical(ref$best, obs$best)
    expect_equal(ref$scores, obs$scores)
    expect_equal(ref$delta, obs$delta)
})
