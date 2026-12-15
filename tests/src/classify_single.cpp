#include <gtest/gtest.h>

#include "singlepp/classify_single.hpp"
#include "tatami/tatami.hpp"
#include "tatami_test/tatami_test.hpp"

#include "mock_markers.h"
#include "spawn_matrix.h"
#include "naive_method.h"
#include "compare.h"

#include <memory>
#include <vector>
#include <random>

class ClassifySingleSimpleTest : public ::testing::TestWithParam<std::tuple<int, double> > {};

TEST_P(ClassifySingleSimpleTest, Simple) {
    auto param = GetParam();
    int top = std::get<0>(param);
    double quantile = std::get<1>(param);
    unsigned long long base_seed = top + quantile * 987;

    // Mocking up the test and references.
    size_t ngenes = 200;
    auto mat = spawn_matrix(ngenes, 5, /* seed = */ base_seed + 42);
 
    size_t nlabels = 3;
    size_t nrefs = 50;
    auto refs = spawn_matrix(ngenes, nrefs, /* seed= */ base_seed + 100);
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ base_seed + 1000);

    auto markers = mock_pairwise_markers<int>(nlabels, top, ngenes, /* seed = */ base_seed + 789); 

    // Checking the methods of the trained object.
    singlepp::TrainSingleOptions bopt;
    auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);
    {
        EXPECT_EQ(trained.num_genes(), ngenes);
        EXPECT_EQ(trained.num_labels(), nlabels);
        const auto& processed_subset = trained.subset();
        EXPECT_GT(processed_subset.size(), 0); // there had better be at least one gene here.
        EXPECT_LE(processed_subset.size(), ngenes);

        std::vector<char> used(processed_subset.size());
        const auto& processed_markers = trained.markers();
        for (std::size_t l = 0; l < nlabels; ++l) {
            for (std::size_t l2 = 0; l2 < nlabels; ++l2) {
                std::vector<int> remarkers;
                for (auto p : processed_markers[l][l2]) {
                    remarkers.push_back(processed_subset[p]);
                    used[p] = true;
                }
                EXPECT_EQ(remarkers, markers[l][l2]);
            }
            size_t nsamples = 0;
            for (auto l0 : labels) {
                nsamples += sanisizer::is_equal(l, l0);
            }
            EXPECT_EQ(nsamples, trained.num_profiles(l));
        }
        for (auto u : used) {
            EXPECT_TRUE(u);
        }
    }

    // Performing classification without fine-tuning for a reference comparison.
    singlepp::ClassifySingleOptions<double> copt;
    copt.fine_tune = false;
    copt.quantile = quantile;
    auto output = singlepp::classify_single<int>(*mat, trained, copt);
    {
        auto adj_markers = markers;
        auto subset = singlepp::subset_to_markers<int>(ngenes, adj_markers);
        auto naive = naive_method(nlabels, labels, refs, mat, subset, quantile);

        const int NC = mat->ncol();
        for (int c = 0; c < NC; ++c) {
            EXPECT_EQ(naive.best[c], output.best[c]);
            EXPECT_EQ(naive.delta[c], output.delta[c]);
            EXPECT_GT(output.delta[c], 0);
            for (size_t r = 0; r < nlabels; ++r) {
                EXPECT_EQ(naive.scores[r][c], output.scores[r][c]);
            }
        }
    }

    // Same result with multiple threads.
    {
        bopt.num_threads = 3;
        auto ptrained = singlepp::train_single(*refs, labels.data(), markers, bopt);
        copt.num_threads = 3;
        auto poutput = singlepp::classify_single<int>(*mat, ptrained, copt);

        EXPECT_EQ(output.best, poutput.best);
        EXPECT_EQ(output.delta, poutput.delta);
        for (size_t r = 0; r < nlabels; ++r) {
            EXPECT_EQ(output.scores[r], poutput.scores[r]);
        }
    }
}

static void check_almost_equal_sparse_results(
    const std::size_t ntest,
    const std::size_t nlabels,
    const singlepp::ClassifySingleResults<int, double>& expected,
    const singlepp::ClassifySingleResults<int, double>& results
) {
    ASSERT_EQ(expected.best.size(), ntest);
    ASSERT_EQ(results.best.size(), ntest);
    ASSERT_EQ(expected.delta.size(), ntest);
    ASSERT_EQ(results.delta.size(), ntest);
    for (std::size_t t = 0; t < ntest; ++t) {
        check_almost_equal_assignment(expected.best[t], expected.delta[t], results.best[t], results.delta[t]);
    }

    ASSERT_EQ(expected.scores.size(), nlabels);
    ASSERT_EQ(results.scores.size(), nlabels);
    for (std::size_t l = 0; l < nlabels; ++l) {
        ASSERT_EQ(expected.scores[l].size(), ntest);
        ASSERT_EQ(results.scores[l].size(), ntest);
        check_almost_equal_vectors(expected.scores[l], results.scores[l]);
    }
}

static void check_identical_results(
    const singlepp::ClassifySingleResults<int, double>& expected,
    const singlepp::ClassifySingleResults<int, double>& results
) {
    EXPECT_EQ(expected.best, results.best);
    EXPECT_EQ(expected.delta, results.delta);
    const std::size_t nlabels = results.scores.size();
    ASSERT_EQ(expected.scores.size(), nlabels);
    for (std::size_t l = 0; l < nlabels; ++l) {
        EXPECT_EQ(expected.scores[l], results.scores[l]);
    }
}

TEST_P(ClassifySingleSimpleTest, Sparse) {
    auto param = GetParam();
    int top = std::get<0>(param);
    double quantile = std::get<1>(param);
    unsigned long long base_seed = top + quantile * 1000;

    size_t ngenes = 250;
    size_t nlabels = 4;
    auto markers = mock_pairwise_markers<int>(nlabels, top, ngenes, /* seed = */ base_seed + 69); 

    int ntest = 19;
    auto dense_test = spawn_sparse_matrix(ngenes, ntest, /* seed = */ base_seed + 42, /* density = */ 0.24);
    auto sparse_test = tatami::convert_to_compressed_sparse<double, int>(*dense_test, true, {});

    size_t nrefs = 31;
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ base_seed + 1000);
    auto dense_ref = spawn_sparse_matrix(ngenes, nrefs, /* seed = */ base_seed + 100, /* density = */ 0.26);
    auto sparse_ref = tatami::convert_to_compressed_sparse<double, int>(*dense_ref, true, {});

    singlepp::ClassifySingleOptions<double> copt;
    copt.fine_tune = false;
    copt.quantile = quantile;

    auto sparse_trained = singlepp::train_single(*sparse_ref, labels.data(), markers, {});
    auto res_sparse2sparse = singlepp::classify_single<int>(*sparse_test, sparse_trained, copt);

    // Check for near-equality for all dense/sparse combinations.
    {
        auto dense_trained = singlepp::train_single(*dense_ref, labels.data(), markers, {});
        auto expected = singlepp::classify_single<int>(*dense_test, dense_trained, copt);
        check_almost_equal_sparse_results(ntest, nlabels, expected, res_sparse2sparse);

        auto res_sparse2dense = singlepp::classify_single<int>(*sparse_test, dense_trained, copt);
        check_almost_equal_sparse_results(ntest, nlabels, expected, res_sparse2dense);

        auto res_dense2sparse = singlepp::classify_single<int>(*dense_test, sparse_trained, copt);
        check_almost_equal_sparse_results(ntest, nlabels, expected, res_dense2sparse);
    }

    // Check for exact equality when sparse non-zeros are not ordered.
    {
        tatami_test::ReversedIndicesWrapper<double, int> wrap_test(sparse_test);
        tatami_test::ReversedIndicesWrapper<double, int> wrap_ref(sparse_ref);
        auto wtrained = singlepp::train_single(wrap_ref, labels.data(), markers, {});
        const auto& expected = res_sparse2sparse;

        auto res_sparse2wrap = singlepp::classify_single<int>(*sparse_test, wtrained, copt);
        check_identical_results(expected, res_sparse2wrap);

        auto res_wrap2sparse = singlepp::classify_single<int>(wrap_test, sparse_trained, copt);
        check_identical_results(expected, res_wrap2sparse);

        auto res_wrap2wrap = singlepp::classify_single<int>(wrap_test, wtrained, copt);
        check_identical_results(expected, res_wrap2wrap);
    }
}

INSTANTIATE_TEST_SUITE_P(
    ClassifySingle,
    ClassifySingleSimpleTest,
    ::testing::Combine(
        ::testing::Values(5, 10, 20), // number of top genes.
        ::testing::Values(1, 0.93, 0.8, 0.66) // quantile
    )
);

/********************************************/

template<bool ref_sparse_, typename Index_, typename Float_>
auto create_precomputed_quantile_details(const singlepp::TrainedSingle<Index_, Float_>& trained, Float_ quantile) {
    const auto& ref = singlepp::get_per_label_references<ref_sparse_>(trained.built());
    const auto num_labels = ref.size();
    std::vector<singlepp::PrecomputedQuantileDetails<Index_, Float_> > output;
    for (singlepp::I<decltype(num_labels)> r = 0; r < num_labels; ++r) {
        const auto qdeets = singlepp::precompute_quantile_details(singlepp::get_num_samples(ref[r]), quantile);
        output.push_back(qdeets);
    }
    return output;
}

TEST(FineTuneSingle, EdgeCases) {
    size_t ngenes = 200;
    size_t nlabels = 3;
    size_t nprofiles = 50;

    auto markers = mock_pairwise_markers<int>(nlabels, 10, ngenes, /* seed = */ 20); 
    auto reference = spawn_matrix(ngenes, nprofiles, /* seed = */ 200);
    auto labels = spawn_labels(nprofiles, nlabels, /* seed = */ 2000);

    // Performing classification without fine-tuning for a reference comparison.
    auto trained = singlepp::train_single(*reference, labels.data(), markers, {});
    singlepp::FineTuneSingle<false, false, int, int, double, double> ft(trained);
    singlepp::QueryBuffers<false, false, int, double> qb(trained.subset().size());
    singlepp::RankedVector<double, int> placeholder;
    auto qdeets = create_precomputed_quantile_details<false>(trained, 0.8);

    // Check early exit conditions, when there is one clear winner or all of
    // the labels are equal (i.e., no contraction of the feature space).
    {
        std::vector<double> scores { 0.2, 0.5, 0.1 };
        auto output = ft.run(placeholder, trained, qdeets, 0.05, qb, scores);
        EXPECT_EQ(output.first, 1);
        EXPECT_EQ(output.second, 0.3);

        std::fill(scores.begin(), scores.end(), 0.5);
        scores[0] = 0.51;
        output = ft.run(placeholder, trained, qdeets, 0.05, qb, scores);
        EXPECT_EQ(output.first, 0); // first entry of scores is maxed.
        EXPECT_FLOAT_EQ(output.second, 0.01);
    }

    // Check edge case when there is only a single label, based on the length of 'scores'.
    {
        std::vector<double> scores { 0.5 };
        auto output = ft.run(placeholder, trained, qdeets, 0.05, qb, scores);
        EXPECT_EQ(output.first, 0);
        EXPECT_TRUE(std::isnan(output.second));
    }
}

TEST(FineTuneSingle, ExactRecovery) {
    size_t ngenes = 200;
    size_t nlabels = 3;
    size_t nprofiles = 50;

    auto markers = mock_pairwise_markers<int>(nlabels, 10, ngenes, /* seed = */ 30); 
    auto reference = spawn_matrix(ngenes, nprofiles, /* seed = */ 300);
    auto labels = spawn_labels(nprofiles, nlabels, /* seed = */ 3000);

    auto trained = singlepp::train_single(*reference, labels.data(), markers, {});
    singlepp::FineTuneSingle<false, false, int, int, double, double> ft(trained);
    singlepp::QueryBuffers<false, false, int, double> qb(trained.subset().size());

    // Checking that we eventually pick up the reference, if the input profile is identical to one of the profiles.
    const auto nmarkers = trained.subset().size();
    auto wrk = reference->dense(false, std::make_shared<const std::vector<int> >(trained.subset()), {});
    std::vector<double> buffer(nmarkers);

    // We set the quantile to 1 to guarantee a score of 1 from a correlation of 1.
    auto qdeets = create_precomputed_quantile_details<false>(trained, 1.0);

    for (size_t r = 0; r < nprofiles; ++r) {
        auto vec = wrk->fetch(r, buffer.data());
        auto ranked = fill_ranks<int>(nmarkers, vec);

        std::vector<double> scores { 0.5, 0.49, 0.48 };
        scores[(labels[r] + 1) % nlabels] = 0; // forcing another label to be zero so that it actually does the fine-tuning.
        auto output = ft.run(ranked, trained, qdeets, 0.05, qb, scores);
        EXPECT_EQ(output.first, labels[r]);

        scores = std::vector<double>{ 0.5, 0.5, 0.5 };
        scores[labels[r]] = 0; // forcing it to match to some other label. 
        auto output2 = ft.run(ranked, trained, qdeets, 0.05, qb, scores);
        EXPECT_NE(output2.first, labels[r]);
    }
}

TEST(FineTuneSingle, Diagonal) {
    size_t ngenes = 200;
    size_t nlabels = 3;
    size_t nprofiles = 50;

    // This time there are only markers on the diagonals.
    auto markers = mock_diagonal_markers<int>(nlabels, 10, ngenes, /* seed = */ 40); 
    auto reference = spawn_matrix(ngenes, nprofiles, /* seed = */ 400);
    auto labels = spawn_labels(nprofiles, nlabels, /* seed = */ 4000);

    auto trained = singlepp::train_single(*reference, labels.data(), markers, {});
    singlepp::FineTuneSingle<false, false, int, int, double, double> ft(trained);
    singlepp::QueryBuffers<false, false, int, double> qb(trained.subset().size());

    const auto nmarkers = trained.subset().size();
    auto wrk = reference->dense(false, std::make_shared<const std::vector<int> >(trained.subset()), {});
    std::vector<double> buffer(nmarkers);

    auto qdeets = create_precomputed_quantile_details<false>(trained, 1.0);

    for (size_t r = 0; r < nprofiles; ++r) {
        auto vec = wrk->fetch(r, buffer.data()); 
        auto ranked = fill_ranks<int>(nmarkers, vec);

        std::vector<double> scores { 0.49, 0.5, 0.48 };
        scores[(labels[r] + 1) % nlabels] = 0; // forcing another label to be zero so that it actually does the fine-tuning.
        auto output = ft.run(ranked, trained, qdeets, 0.05, qb, scores);

        // The key point here is that the diagonals are actually used,
        // so we don't end up with an empty ranking vector and NaN scores.
        EXPECT_EQ(output.first, labels[r]);
        EXPECT_TRUE(output.second > 0);
    }
}

TEST(FineTuneSingle, Sparse) {
    size_t ngenes = 213;
    size_t nlabels = 4;
    size_t nprofiles = 50;

    auto markers = mock_pairwise_markers<int>(nlabels, 10, ngenes, /* seed = */ 4060); 
    auto labels = spawn_labels(nprofiles, nlabels, /* seed = */ 4070);

    auto new_reference = spawn_sparse_matrix(ngenes, nprofiles, /* seed = */ 4080, /* density = */ 0.3);
    auto new_trained = singlepp::train_single<double>(*new_reference, labels.data(), markers, {});
    singlepp::FineTuneSingle<false, false, int, int, double, double> new_ft(new_trained);
    singlepp::FineTuneSingle<true, false, int, int, double, double> new_ft2(new_trained);
    singlepp::QueryBuffers<false, false, int, double> new_qb(new_trained.subset().size());
    singlepp::QueryBuffers<true, false, int, double> new_qb2(new_trained.subset().size());

    auto sparse_reference = tatami::convert_to_compressed_sparse<double, int>(*new_reference, true, {});
    auto sparse_trained = singlepp::train_single<double>(*sparse_reference, labels.data(), markers, {});
    singlepp::FineTuneSingle<false, true, int, int, double, double> sparse_ft(sparse_trained);
    singlepp::FineTuneSingle<true, true, int, int, double, double> sparse_ft2(sparse_trained);
    singlepp::QueryBuffers<false, true, int, double> sparse_qb(sparse_trained.subset().size());
    singlepp::QueryBuffers<true, true, int, double> sparse_qb2(sparse_trained.subset().size());

    const int ntest = 100; 
    auto new_test = spawn_sparse_matrix(ngenes, ntest, /* seed = */ 5060, /* density = */ 0.2);

    const auto nmarkers = new_trained.subset().size();
    auto wrk = new_test->dense(false, std::make_shared<const std::vector<int> >(new_trained.subset()), {});
    std::vector<double> buffer(nmarkers);

    auto qdeets = create_precomputed_quantile_details<false>(new_trained, 0.8);
    auto sparse_qdeets = create_precomputed_quantile_details<true>(sparse_trained, 0.8);

    for (int t = 0; t < ntest; ++t) {
        auto vec = wrk->fetch(t, buffer.data()); 
        auto ranked = fill_ranks<int>(nmarkers, vec);

        std::vector<double> scores(nlabels, 0.5);
        const auto empty = t % nlabels;
        scores[empty] = 0; // forcing one of the labels to be zero so that it actually does the fine-tuning.

        auto score_copy = scores;
        auto expected = new_ft.run(ranked, new_trained, qdeets, 0.05, new_qb, score_copy);
        EXPECT_NE(expected.first, empty);

        // Due to differences in numerical precision between dense/sparse calculations, comparisons may not be exact.
        // This results in different 'best' labels in the presence of near-ties, so if there's a mismatch,
        // we check that the delta is indeed near-zero, i.e., there is a near-tie. 
        score_copy = scores;
        auto dense_to_sparse = sparse_ft.run(ranked, sparse_trained, sparse_qdeets, 0.05, sparse_qb, score_copy);
        check_almost_equal_assignment(expected.first, expected.second, dense_to_sparse.first, dense_to_sparse.second);

        singlepp::RankedVector<double, int> sparse_ranked;
        for (auto r : ranked) {
            if (r.first) {
                sparse_ranked.push_back(r);
            }
        }

        score_copy = scores;
        auto sparse_to_dense = new_ft2.run(sparse_ranked, new_trained, qdeets, 0.05, new_qb2, score_copy);
        check_almost_equal_assignment(expected.first, expected.second, sparse_to_dense.first, sparse_to_dense.second);

        score_copy = scores;
        auto sparse_to_sparse = sparse_ft2.run(sparse_ranked, sparse_trained, sparse_qdeets, 0.05, sparse_qb2, score_copy);
        check_almost_equal_assignment(expected.first, expected.second, sparse_to_sparse.first, sparse_to_sparse.second);
    }
}

/********************************************/

TEST(ClassifySingle, Simple) {
    // Mocking up the references.
    size_t ngenes = 200;
 
    size_t nlabels = 3;
    size_t nrefs = 50;
    auto refs = spawn_matrix(ngenes, nrefs, /* seed = */ 11);
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 111);

    auto markers = mock_pairwise_markers<int>(nlabels, 50, ngenes, /* seed = */ 1111); 

    // Checking that we get an exact match when we use the references
    // directly for annotation. We set quantile = 1 so that a perfect
    // correlation to any reference profile guarantees a match.
    singlepp::TrainSingleOptions bopt;
    auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);
    singlepp::ClassifySingleOptions<double> copt;
    copt.quantile = 1;
    auto output = singlepp::classify_single<int>(*refs, trained, copt);

    for (size_t r = 0; r < nrefs; ++r) {
        EXPECT_EQ(labels[r], output.best[r]);
        EXPECT_TRUE(output.delta[r] > 0);
    }
}

TEST(ClassifySingle, Empty) {
    size_t nlabels = 3;
    size_t nrefs = 50;

    auto mat = spawn_matrix(0, 10, /* seed = */ 100);
    auto refs = spawn_matrix(0, nrefs, /* seed = */ 101);
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 102);
    auto markers = mock_pairwise_markers<int>(nlabels, 20, 0, /* seed = */ 103); 

    singlepp::TrainSingleOptions bopt;
    auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);
    EXPECT_EQ(trained.subset().size(), 0);

    singlepp::ClassifySingleOptions<double> copt;
    auto output = singlepp::classify_single<int>(*mat, trained, copt);
    for (const auto& curscore : output.scores) {
        for (auto s : curscore) {
            EXPECT_EQ(s, 1); // distance of zero when there are no genes ==> correlation of 1.
        }
    }

    EXPECT_EQ(output.delta, std::vector<double>(mat->ncol())); // all-zeros, no differences between first and second.
}

TEST(ClassifySingle, Nulls) {
    // Mocking up the test and references.
    size_t ngenes = 200;
    auto mat = spawn_matrix(ngenes, 5, /* seed = */ 42);
 
    size_t nlabels = 3;
    size_t nrefs = 50;
    auto refs = spawn_matrix(ngenes, nrefs, /* seed = */ 43);
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 44);

    auto markers = mock_pairwise_markers<int>(nlabels, 50, ngenes,  /* seed = */ 45); 

    singlepp::TrainSingleOptions bopt;
    auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);
    singlepp::ClassifySingleOptions<double> copt;
    auto full = singlepp::classify_single<int>(*mat, trained, copt);

    // Checking that nulls are respected.
    std::vector<int> best(mat->ncol());
    singlepp::ClassifySingleBuffers<int, double> buffers;
    buffers.best = best.data();
    buffers.delta = NULL;
    buffers.scores.resize(nlabels, NULL);
    singlepp::classify_single(*mat, trained, buffers, copt);

    EXPECT_EQ(best, full.best);
}

TEST(ClassifySingle, TrainError) {
    size_t ngenes = 200;
    size_t nlabels = 3;
    size_t nrefs = 50;

    auto refs = spawn_matrix(ngenes, nrefs, /* seed = */ 22);
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 23);
    singlepp::TrainSingleOptions bopt;
    auto markers = mock_pairwise_markers<int>(nlabels, 50, ngenes, /* seed = */ 24); 

    {
        tatami::DenseMatrix<double, int, std::vector<double> > empty(ngenes, 0, std::vector<double>(), true);
        std::string msg;
        try {
            singlepp::train_single(empty, labels.data(), markers, bopt);
        } catch (std::exception& e) {
            msg = e.what();
        }
        EXPECT_TRUE(msg.find("at least one column") != std::string::npos);
    }

    {
        std::vector<int> empty_labels(nrefs); // only the first label has any samples.
        std::string msg;
        try {
            singlepp::train_single(*refs, empty_labels.data(), markers, bopt);
        } catch (std::exception& e) {
            msg = e.what();
        }
        EXPECT_TRUE(msg.find("no profiles") != std::string::npos);
    }
}

TEST(ClassifySingle, Mismatch) {
    size_t ngenes = 200;
    size_t nlabels = 3;
    size_t nrefs = 50;

    auto refs = spawn_matrix(ngenes, nrefs, /* seed = */ 22);
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 23);
    auto markers = mock_pairwise_markers<int>(nlabels, 50, ngenes, /* seed = */ 24); 

    singlepp::TrainSingleOptions bopt;
    auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);

    size_t ntest = 20;
    auto test = spawn_matrix(ngenes + 10, ntest, /* seed = */ 25);
    singlepp::ClassifySingleOptions<double> copt;
    copt.quantile = 1;

    bool failed = false;
    try {
        singlepp::classify_single<int>(*test, trained, copt);
    } catch (std::exception& e) {
        failed = true;
        EXPECT_TRUE(std::string(e.what()).find("number of rows") != std::string::npos);
    }
    EXPECT_TRUE(failed);
}

TEST(ClassifySingle, QuantileFail) {
    // Mocking up the references.
    size_t ngenes = 100;
    size_t nlabels = 3;
    size_t nrefs = 10;

    auto refs = spawn_matrix(ngenes, nrefs, /* seed = */ 33);
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 333);
    auto markers = mock_pairwise_markers<int>(nlabels, 20, ngenes, /* seed = */ 3333); 

    singlepp::TrainSingleOptions bopt;
    auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);

    size_t ntest = 20;
    auto test = spawn_matrix(ngenes, ntest, /* seed = */ 33333);
    singlepp::ClassifySingleOptions<double> copt;

    copt.quantile = -1;
    std::string msg;
    try {
        singlepp::classify_single<int>(*test, trained, copt);
    } catch (std::exception& e) {
        msg = e.what();
    }
    EXPECT_TRUE(msg.find("[0, 1]") != std::string::npos);

    copt.quantile = 2;
    msg.clear();
    try {
        singlepp::classify_single<int>(*test, trained, copt);
    } catch (std::exception& e) {
        msg = e.what();
    }
    EXPECT_TRUE(msg.find("[0, 1]") != std::string::npos);
}

TEST(ClassifySingle, NoGenes) {
    // Actually no genes.
    {
        size_t ngenes = 0;
        size_t nlabels = 3;
        size_t nrefs = 10;

        auto refs = spawn_matrix(ngenes, nrefs, /* seed = */ 77);
        auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 777);
        auto markers = mock_pairwise_markers<int>(nlabels, 20, ngenes, /* seed = */ 7777); 

        singlepp::TrainSingleOptions bopt;
        auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);
        EXPECT_EQ(trained.subset().size(), 0);

        size_t ntest = 20;
        auto test = spawn_matrix(ngenes, ntest, /* seed = */ 77777);
        singlepp::ClassifySingleOptions<double> copt;
        auto res = singlepp::classify_single<int>(*test, trained, copt);

        std::vector<int> best(ntest); 
        EXPECT_EQ(res.best, best);
        std::vector<double> delta(ntest); 
        EXPECT_EQ(res.delta, delta);
        std::vector<double> scores(ntest, 1); 
        for (const auto& sc : res.scores) {
            EXPECT_EQ(sc, scores);
        }
    }

    // No genes.
    {
        size_t ngenes = 100;
        size_t nlabels = 3;
        size_t nrefs = 10;

        auto refs = spawn_matrix(ngenes, nrefs, /* seed = */ 77);
        auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 777);
        auto markers = mock_pairwise_markers<int>(nlabels, 0, ngenes, /* seed = */ 7777); 

        singlepp::TrainSingleOptions bopt;
        auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);
        EXPECT_EQ(trained.subset().size(), 0);

        size_t ntest = 20;
        auto test = spawn_matrix(ngenes, ntest, /* seed = */ 77777);
        singlepp::ClassifySingleOptions<double> copt;
        auto res = singlepp::classify_single<int>(*test, trained, copt);

        std::vector<int> best(ntest); 
        EXPECT_EQ(res.best, best);
        std::vector<double> delta(ntest); 
        EXPECT_EQ(res.delta, delta);
        std::vector<double> scores(ntest, 1); 
        for (const auto& sc : res.scores) {
            EXPECT_EQ(sc, scores);
        }
    }
}

TEST(ClassifySingle, SingleLabel) {
    size_t ngenes = 100;
    size_t nlabels = 1;
    size_t nrefs = 10;

    auto refs = spawn_matrix(ngenes, nrefs, /* seed = */ 88);
    auto labels = spawn_labels(nrefs, nlabels, /* seed = */ 888);
    auto markers = mock_pairwise_markers<int>(nlabels, 20, ngenes, /* seed = */ 8888); 

    singlepp::TrainSingleOptions bopt;
    auto trained = singlepp::train_single(*refs, labels.data(), markers, bopt);

    size_t ntest = 20;
    auto test = spawn_matrix(ngenes, ntest, /* seed = */ 88888);
    singlepp::ClassifySingleOptions<double> copt;
    auto res = singlepp::classify_single<int>(*test, trained, copt);

    std::vector<int> best(ntest); 
    EXPECT_EQ(res.best, best);
    for (auto d : res.delta) {
        EXPECT_TRUE(std::isnan(d));
    }

    // Same without fine-tuning, for some coverage of find_best_and_delta.
    copt.fine_tune = false;
    res = singlepp::classify_single<int>(*test, trained, copt);
    for (auto d : res.delta) {
        EXPECT_TRUE(std::isnan(d));
    }
}
