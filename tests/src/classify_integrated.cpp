#include <gtest/gtest.h>

#include "singlepp/classify_integrated.hpp"
#include "singlepp/classify_single.hpp"

#include "tatami_test/tatami_test.hpp"

#include "spawn_matrix.h"
#include "mock_markers.h"
#include "naive_method.h"
#include "compare.h"

#include <unordered_set>
#include <vector>
#include <cstddef>
#include <memory>

class IntegratedTestCore {
protected:
    inline static std::vector<std::shared_ptr<tatami::Matrix<double, int> > > references;
    inline static std::vector<int> num_labels;
    inline static std::vector<std::vector<int> > labels;

    inline static size_t ngenes = 2000;
    inline static size_t nsamples = 50;
    inline static size_t nrefs = 3;

    static void assemble() {
        if (references.size()) { 
            return;
        }

        for (std::size_t r = 0; r < nrefs; ++r) {
            unsigned long long seed = r * 1000u;
            std::size_t nlabels = 3 + r;
            num_labels.push_back(nlabels);
            references.push_back(spawn_matrix(ngenes, nsamples, /* seed = */ seed));
            labels.push_back(spawn_labels(nsamples, nlabels, /* seed = */ seed * 2));
        }
    }

protected:
    static std::vector<int> simulate_ids(std::size_t ngenes, unsigned long long seed, int placeholder) {
        std::vector<int> keep;
        keep.reserve(ngenes);
        std::mt19937_64 rng(seed);
        for (size_t s = 0; s < ngenes; ++s) {
            if (rng() % 100 < 90) {
                keep.push_back(s);
            } else {
                keep.push_back(placeholder);
            }
        }
        return keep;
    }

    static constexpr int MISSING_TEST_ID = -2;
    static std::vector<int> simulate_test_ids(std::size_t ngenes, unsigned long long seed) {
        return simulate_ids(ngenes, seed, MISSING_TEST_ID); // -2 => unique to the test dataset.
    }

    static constexpr int MISSING_REF_ID = -1;
    static std::vector<int> simulate_ref_ids(std::size_t ngenes, unsigned long long seed) {
        return simulate_ids(ngenes, seed, MISSING_REF_ID); // -1 => unique to the reference(s), i.e., won't overlap with the test.
    }
};

static std::vector<std::vector<int> > simulate_markers(std::size_t nlabels, std::size_t ngenes, std::size_t nmarkers, unsigned long long seed) {
    std::vector<std::vector<int> > output(nlabels);
    std::mt19937_64 rng(seed);
    for (auto& o : output) {
        fill_markers(o, nmarkers, ngenes, rng);
    }
    return output;
}

static std::vector<std::vector<int> > mock_best_choices(std::size_t ntest, const std::vector<int>& num_labels, unsigned long long seed) {
    const auto nrefs = num_labels.size();
    std::vector<std::vector<int> > chosen(nrefs);

    std::mt19937_64 rng(seed);
    for (std::size_t r = 0; r < nrefs; ++r) {
        const auto nlabels = num_labels[r]; 
        for (std::size_t t = 0; t < ntest; ++t) {
            chosen[r].push_back(rng() % nlabels);
        }
    }

    return chosen;
}

template<typename Value_>
static std::vector<const Value_*> pointerize_best_choices(const std::vector<std::vector<Value_> >& choices) {
    std::vector<const Value_*> output;
    for (const auto& ch : choices) {
        output.emplace_back(ch.data());
    }
    return output;
}

/********************************************/

class ClassifyIntegratedTest : public ::testing::TestWithParam<std::tuple<int, double> >, public IntegratedTestCore {
protected:
    static void SetUpTestSuite() {
        assemble();
        test = spawn_matrix(ngenes, ntest, /* seed = */ 69);
    }

    inline static size_t ntest = 20;
    inline static std::shared_ptr<tatami::Matrix<double, int> > test;

protected:
    static auto split_by_labels(const std::vector<std::vector<int> >& labels) {
        std::vector<std::vector<std::vector<int> > > by_labels(labels.size());
        for (size_t r = 0, nrefs = labels.size(); r < nrefs; ++r) {
            const auto& current = labels[r];
            size_t nlabels = *std::max_element(current.begin(), current.end()) + 1;
            by_labels[r] = split_by_label(nlabels, current);
        }
        return by_labels;
    }

    static std::vector<double> quick_scaled_ranks(const std::vector<double>& col, const std::vector<int>& universe) {
        std::vector<double> copy;
        copy.reserve(universe.size());
        for (auto u : universe) {
            copy.push_back(col[u]);
        }
        return ::quick_scaled_ranks(copy);
    }
};

TEST_P(ClassifyIntegratedTest, Basic) {
    auto param = GetParam();
    int ntop = std::get<0>(param);
    double quantile = std::get<1>(param);
    unsigned long long base_seed = ntop + quantile * 50u;

    // Creating the integrated set of references.
    std::vector<singlepp::PerLabelMarkers<int> > markers;
    markers.reserve(nrefs);
    std::vector<singlepp::TrainIntegratedInput<double, int, int> > integrated_inputs;
    integrated_inputs.reserve(nrefs);

    for (std::size_t r = 0; r < nrefs; ++r) {
        markers.emplace_back(simulate_markers(num_labels[r], ngenes, /* markers = */ ntop, /* seed = */ 12 + r));
        integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(references[r], labels[r].data(), markers.back()));
    }

    // Checking the methods of the trained object.
    singlepp::TrainIntegratedOptions iopt;
    auto integrated = singlepp::train_integrated(std::move(integrated_inputs), iopt);
    {
        EXPECT_EQ(integrated.num_genes(), ngenes);
        EXPECT_EQ(integrated.num_references(), nrefs);
        const auto& processed_subset = integrated.subset();
        EXPECT_GT(processed_subset.size(), 0); // there had better be at least one gene here.
        EXPECT_LE(processed_subset.size(), ngenes);

        std::vector<char> used(processed_subset.size());
        for (std::size_t r = 0; r < nrefs; ++r) {
            const auto& processed_markers = integrated.markers(r);
            const std::size_t nlabels = integrated.num_labels(r);
            EXPECT_EQ(nlabels, num_labels[r]);

            for (std::size_t l = 0; l < nlabels; ++l) {
                std::vector<int> remarkers;
                for (auto p : processed_markers[l]) {
                    remarkers.push_back(processed_subset[p]);
                    used[p] = true;
                }
                EXPECT_EQ(remarkers, markers[r][l]);

                size_t nsamples = 0;
                for (auto l0 : labels[r]) {
                    nsamples += sanisizer::is_equal(l, l0);
                }
                EXPECT_EQ(nsamples, integrated.num_profiles(r, l));
            }
        }
        for (auto u : used) {
            EXPECT_TRUE(u);
        }
    }

    // Mocking up some of the best choices.
    auto chosen = mock_best_choices(ntest, num_labels, /* seed = */ base_seed);
    auto chosen_ptrs = pointerize_best_choices(chosen);

    // Comparing the classify_integrated output to a reference calculation.
    // This requires disabling of fine-tuning as there's no easy way to test that.
    singlepp::ClassifyIntegratedOptions<double> copt;
    copt.fine_tune = false;
    copt.quantile = quantile;
    auto output = singlepp::classify_integrated<int>(*test, chosen_ptrs, integrated, copt);
    {
        auto by_labels = split_by_labels(labels);
        auto wrk = test->dense(false, {});
        std::vector<double> buffer(test->nrow());

        for (std::size_t t = 0; t < ntest; ++t) {
            std::unordered_set<int> tmp;
            for (std::size_t r = 0; r < nrefs; ++r) {
                const auto& curmarkers = markers[r][chosen[r][t]];
                tmp.insert(curmarkers.begin(), curmarkers.end());
            }
            std::vector<int> universe(tmp.begin(), tmp.end());
            std::sort(universe.begin(), universe.end());

            auto col = wrk->fetch(t, buffer.data());
            tatami::copy_n(col, test->nrow(), buffer.data());
            auto scaled = quick_scaled_ranks(buffer, universe);

            std::vector<double> all_scores;
            for (size_t r = 0; r < nrefs; ++r) {
                double score = naive_score(scaled, by_labels[r][chosen[r][t]], references[r].get(), universe, quantile);
                EXPECT_LT(std::abs(score - output.scores[r][t]), 1e-12);
                all_scores.push_back(score);
            }

            auto bestIt = std::max_element(all_scores.begin(), all_scores.end());
            const auto expected_best = bestIt - all_scores.begin();
            const double best_score = *bestIt;
            *bestIt = -100000;
            const double expected_delta = best_score - *std::max_element(all_scores.begin(), all_scores.end());

            // We need to account for tied labels when there are very few markers. 
            check_almost_equal_assignment(expected_best, expected_delta, output.best[t], output.delta[t]);
        }
    }

    // Same results in parallel.
    {
        copt.num_threads = 3;
        auto poutput = singlepp::classify_integrated<int>(*test, chosen_ptrs, integrated, copt);
        EXPECT_EQ(output.best, poutput.best);
        EXPECT_EQ(output.delta, poutput.delta);
        for (size_t r = 0; r < nrefs; ++r) {
            EXPECT_EQ(output.scores[r], poutput.scores[r]);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    ClassifyIntegrated,
    ClassifyIntegratedTest,
    ::testing::Combine(
        ::testing::Values(5, 10, 20), // number of top genes.
        ::testing::Values(0.5, 0.8, 0.9) // number of quantiles.
    )
);

/********************************************/

class ClassifyIntegratedSparseTest : public ::testing::TestWithParam<std::tuple<int, double> > {
protected:
    inline static std::vector<std::shared_ptr<tatami::Matrix<double, int> > > dense_references, sparse_references;
    inline static std::vector<int> num_labels;
    inline static std::vector<std::vector<int> > labels;

    inline static size_t ngenes = 1234;
    inline static size_t nsamples = 40;
    inline static size_t nrefs = 4;

    inline static size_t ntest = 20;
    inline static std::shared_ptr<tatami::Matrix<double, int> > dense_test, sparse_test; 

protected:
    static void SetUpTestSuite() {
        for (std::size_t r = 0; r < nrefs; ++r) {
            unsigned long long seed = r * 123u;
            std::size_t nlabels = 3 + r;
            num_labels.push_back(nlabels);
            dense_references.push_back(spawn_sparse_matrix(ngenes, nsamples, /* seed = */ seed, /* density = */ 0.3));
            sparse_references.push_back(tatami::convert_to_compressed_sparse<double, int>(*(dense_references.back()), true, {}));
            labels.push_back(spawn_labels(nsamples, nlabels, /* seed = */ seed * 2));
        }

        dense_test = spawn_sparse_matrix(ngenes, ntest, /* seed = */ 6969, /* density = */ 0.3);
        sparse_test = tatami::convert_to_compressed_sparse<double, int>(*dense_test, true, {});
    }

    void check_almost_equal_sparse_results(
        const singlepp::ClassifyIntegratedResults<int, double>& expected,
        const singlepp::ClassifyIntegratedResults<int, double>& results
    ) const {
        ASSERT_EQ(expected.best.size(), ntest);
        ASSERT_EQ(results.best.size(), ntest);
        ASSERT_EQ(expected.delta.size(), ntest);
        ASSERT_EQ(results.delta.size(), ntest);
        for (std::size_t t = 0; t < ntest; ++t) {
            check_almost_equal_assignment(expected.best[t], expected.delta[t], results.best[t], results.delta[t]);
        }

        ASSERT_EQ(expected.scores.size(), nrefs);
        ASSERT_EQ(results.scores.size(), nrefs);
        for (std::size_t l = 0; l < nrefs; ++l) {
            ASSERT_EQ(expected.scores[l].size(), ntest);
            ASSERT_EQ(results.scores[l].size(), ntest);
            check_almost_equal_vectors(expected.scores[l], results.scores[l]);
        }
    }

    void check_identical_results(
        const singlepp::ClassifyIntegratedResults<int, double>& expected,
        const singlepp::ClassifyIntegratedResults<int, double>& results
    ) {
        EXPECT_EQ(expected.best, results.best);
        EXPECT_EQ(expected.delta, results.delta);
        const std::size_t nlabels = results.scores.size();
        ASSERT_EQ(expected.scores.size(), nlabels);
        for (std::size_t l = 0; l < nlabels; ++l) {
            EXPECT_EQ(expected.scores[l], results.scores[l]);
        }
    }
};

TEST_P(ClassifyIntegratedSparseTest, Basic) {
    auto param = GetParam();
    int ntop = std::get<0>(param);
    double quantile = std::get<1>(param);
    unsigned long long base_seed = ntop + quantile * 50;

    // Creating the integrated set of references.
    std::vector<singlepp::TrainedSingle<int, double> > prebuilts;
    prebuilts.reserve(nrefs); // ensure that no reallocations happen that might invalidate pointers in the integrated_inputs.
    std::vector<singlepp::TrainIntegratedInput<double, int, int> > dense_integrated_inputs, sparse_integrated_inputs, wrap_integrated_inputs;
    dense_integrated_inputs.reserve(nrefs);
    sparse_integrated_inputs.reserve(nrefs);
    wrap_integrated_inputs.reserve(nrefs);

    for (std::size_t r = 0; r < nrefs; ++r) {
        const auto labptr = labels[r].data();
        auto markers = simulate_markers(num_labels[r], ngenes, ntop, base_seed + r);
        dense_integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(dense_references[r], labptr, markers));
        sparse_integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(sparse_references[r], labptr, markers));
        auto wrapped = std::make_shared<tatami_test::ReversedIndicesWrapper<double, int> >(sparse_references[r]);
        wrap_integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(std::move(wrapped), labptr, std::move(markers)));
    }

    // Mocking up some of the best choices.
    auto chosen = mock_best_choices(ntest, num_labels, /* seed = */ base_seed);
    auto chosen_ptrs = pointerize_best_choices(chosen);

    singlepp::ClassifyIntegratedOptions<double> copt;
    copt.quantile = quantile;

    singlepp::TrainIntegratedOptions iopt;
    auto sparse_integrated = singlepp::train_integrated(sparse_integrated_inputs, iopt);
    auto res_sparse2sparse = singlepp::classify_integrated<int>(*sparse_test, chosen_ptrs, sparse_integrated, copt);

    // Check for near-equality between dense and sparse results.
    {
        auto dense_integrated = singlepp::train_integrated(dense_integrated_inputs, iopt);
        auto expected = singlepp::classify_integrated<int>(*dense_test, chosen_ptrs, dense_integrated, copt);
        check_almost_equal_sparse_results(expected, res_sparse2sparse);

        auto res_sparse2dense = singlepp::classify_integrated<int>(*sparse_test, chosen_ptrs, dense_integrated, copt);
        check_almost_equal_sparse_results(expected, res_sparse2dense);

        auto res_dense2sparse = singlepp::classify_integrated<int>(*dense_test, chosen_ptrs, sparse_integrated, copt);
        check_almost_equal_sparse_results(expected, res_dense2sparse);
    }

    // Check for exact equality when sparse non-zeros are not ordered.
    {
        tatami_test::ReversedIndicesWrapper<double, int> wrap_test(sparse_test);
        auto wrap_integrated = singlepp::train_integrated(wrap_integrated_inputs, iopt);
        const auto& expected = res_sparse2sparse;

        auto res_sparse2wrap = singlepp::classify_integrated<int>(*sparse_test, chosen_ptrs, wrap_integrated, copt);
        check_identical_results(expected, res_sparse2wrap);

        auto res_wrap2sparse = singlepp::classify_integrated<int>(wrap_test, chosen_ptrs, sparse_integrated, copt);
        check_identical_results(expected, res_wrap2sparse);

        auto res_wrap2wrap = singlepp::classify_integrated<int>(wrap_test, chosen_ptrs, wrap_integrated, copt);
        check_identical_results(expected, res_wrap2wrap);
    }
}

INSTANTIATE_TEST_SUITE_P(
    ClassifyIntegrated,
    ClassifyIntegratedSparseTest,
    ::testing::Combine(
        ::testing::Values(10, 20, 50), // number of top genes.
        ::testing::Values(0.5, 0.8, 0.9) // number of quantiles.
    )
);

/********************************************/

class ClassifyIntegratedOtherTest : public ::testing::Test, public IntegratedTestCore {
protected:
    inline static std::vector<singlepp::TrainIntegratedInput<double, int, int> > integrated_inputs;

    static void SetUpTestSuite() {
        assemble();
        integrated_inputs.reserve(nrefs);
        for (std::size_t r = 0; r < nrefs; ++r) {
            auto markers = simulate_markers(num_labels[r], references[r]->nrow(), 25, 999 + r);
            integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(references[r], labels[r].data(), std::move(markers)));
        }
    }
};

TEST_F(ClassifyIntegratedOtherTest, Mismatch) {
    singlepp::TrainIntegratedOptions iopt;
    auto integrated = singlepp::train_integrated(integrated_inputs, iopt);

    // Mocking up the test dataset and its choices.
    size_t ntest = 20;
    auto test = spawn_matrix(ngenes * 2, ntest, /* seed = */ 69); // more genes than expected.
    auto chosen = mock_best_choices(ntest, num_labels, /* seed = */ 70);
    auto chosen_ptrs = pointerize_best_choices(chosen);

    // Verifying that it does, in fact, fail.
    singlepp::ClassifyIntegratedOptions<double> copt;
    bool failed = false;
    try {
        singlepp::classify_integrated(*test, chosen_ptrs, integrated, copt);
    } catch (std::exception& e) {
        EXPECT_TRUE(std::string(e.what()).find("number of rows") != std::string::npos);
        failed = true;
    }
    EXPECT_TRUE(failed);
}

TEST_F(ClassifyIntegratedOtherTest, FineTuneEdgeCase) {
    singlepp::TrainIntegratedOptions iopt;
    auto integrated = singlepp::train_integrated(integrated_inputs, iopt);

    auto precomp = singlepp::precompute_integrated_details(integrated, 0.8);
    singlepp::AnnotateIntegrated<false, int, double, double> ft(precomp);
    singlepp::RankedVector<double, int> query_ranked;

    // We need at least 3 references to have any kind of fine-tuning.
    ASSERT_GE(nrefs, 3);

    // Checking that we abort early in various circumstances.
    std::vector<int> dummy_assigned(1);
    std::vector<const int*> assigned_ptrs(nrefs, dummy_assigned.data());

    std::vector<double> scores(nrefs, 0.5);
    scores[1] = 0.7;
    std::vector<int> reflabels_in_use;
    auto out = ft.run_fine(0, query_ranked, integrated, assigned_ptrs, precomp.quantile_details, 0.05, scores, reflabels_in_use);
    EXPECT_EQ(out.first, 1);
    EXPECT_FLOAT_EQ(out.second, 0.2);

    scores[1] = 0.5;
    scores[nrefs - 1] = 0.51;
    out = ft.run_fine(0, query_ranked, integrated, assigned_ptrs, precomp.quantile_details, 0.05, scores, reflabels_in_use);
    EXPECT_EQ(out.first, nrefs - 1);
    EXPECT_FLOAT_EQ(out.second, 0.01);
}

TEST_F(ClassifyIntegratedOtherTest, FineTuneExactRecovery) {
    singlepp::TrainIntegratedOptions iopt;
    auto integrated = singlepp::train_integrated(integrated_inputs, iopt);

    // Use a quantile of 1 so that an exact match is respected with the maximum correlation.
    auto precomp = singlepp::precompute_integrated_details(integrated, 1.0);
    singlepp::AnnotateIntegrated<false, int, double, double> ft(precomp);
    singlepp::RankedVector<double, int> query_ranked;

    // We need at least 3 references to have any kind of fine-tuning.
    ASSERT_GE(nrefs, 3);

    std::vector<double> scores(nrefs);
    std::vector<int> reflabels_in_use;

    for (size_t r = 0; r < nrefs; ++r) {
        const auto& refmat = *(references[r]);
        const int NC = refmat.ncol();
        const int NR = refmat.nrow();
        auto ext = refmat.dense(false, {});
        std::vector<double> buffer(NR);

        std::vector<int> dummy_assigned(NC);
        std::vector<const int*> assigned_ptrs(nrefs);
        for (size_t r2 = 0; r2 < nrefs; ++r2) {
            if (r2 == r) {
                assigned_ptrs[r2] = labels[r2].data();
            } else {
                assigned_ptrs[r2] = dummy_assigned.data();
            }
        }

        for (int c = 0; c < NC; ++c) {
            auto ptr = ext->fetch(c, buffer.data());
            query_ranked.clear();
            int counter = 0;
            for (auto r : integrated.subset()) {
                query_ranked.emplace_back(ptr[r], counter);
                ++counter;
            }
            std::sort(query_ranked.begin(), query_ranked.end());

            // Mock up the scores to have two labels, to force it to go through one fine-tuning iteration. 
            scores.clear();
            scores.resize(nrefs);
            scores[r] = 0.5;
            scores[(r + 1) % nrefs] = 0.51;

            // Exact match should be respected as we use a quantile of 1.
            auto out = ft.run_fine(c, query_ranked, integrated, assigned_ptrs, precomp.quantile_details, 0.05, scores, reflabels_in_use);
            EXPECT_EQ(out.first, r);
        }
    }
}

TEST_F(ClassifyIntegratedOtherTest, QuantileFail) {
    singlepp::TrainIntegratedOptions iopt;
    auto integrated = singlepp::train_integrated(integrated_inputs, iopt);

    size_t ntest = 20;
    auto test = spawn_matrix(ngenes, ntest, /* seed = */ 69);
    auto chosen = mock_best_choices(ntest, num_labels, /* seed = */ 70);
    auto chosen_ptrs = pointerize_best_choices(chosen);

    singlepp::ClassifyIntegratedOptions<double> copt;
    copt.quantile = -1;
    std::string msg;
    try {
        singlepp::classify_integrated(*test, chosen_ptrs, integrated, copt);
    } catch (std::exception& e) {
        msg = e.what();
    }
    EXPECT_TRUE(msg.find("[0, 1]") != std::string::npos);

    copt.quantile = 2;
    msg.clear();
    try {
        singlepp::classify_integrated(*test, chosen_ptrs, integrated, copt);
    } catch (std::exception& e) {
        msg = e.what();
    }
    EXPECT_TRUE(msg.find("[0, 1]") != std::string::npos);
}

TEST_F(ClassifyIntegratedOtherTest, NoGenes) {
    std::vector<singlepp::TrainIntegratedInput<double, int, int> > integrated_inputs_nogenes;
    integrated_inputs_nogenes.reserve(nrefs);
    for (std::size_t r = 0; r < nrefs; ++r) {
        auto markers = simulate_markers(num_labels[r], references[r]->nrow(), 0, 999 + r);
        integrated_inputs_nogenes.push_back(singlepp::prepare_integrated_input<double, int>(references[r], labels[r].data(), std::move(markers)));
    }

    singlepp::TrainIntegratedOptions iopt;
    auto integrated = singlepp::train_integrated(integrated_inputs_nogenes, iopt);

    std::size_t ntest = 20;
    auto test = spawn_matrix(ngenes, ntest, /* seed = */ 69);
    auto chosen = mock_best_choices(ntest, num_labels, /* seed = */ 70);
    auto chosen_ptrs = pointerize_best_choices(chosen);

    singlepp::ClassifyIntegratedOptions<double> copt;
    auto pred = singlepp::classify_integrated(*test, chosen_ptrs, integrated, copt);

    std::vector<int> best(ntest); 
    EXPECT_EQ(pred.best, best);
    std::vector<double> delta(ntest); 
    EXPECT_EQ(pred.delta, delta);
    std::vector<double> scores(ntest, 1); 
    for (const auto& sc : pred.scores) {
        EXPECT_EQ(sc, scores);
    }
}

/********************************************/

class ClassifyIntegratedTrainErrorTest : public ::testing::Test, public IntegratedTestCore {
protected:
    static void SetUpTestSuite() {
        assemble();
    }
};

TEST_F(ClassifyIntegratedTrainErrorTest, ZeroColumns) {
    std::vector<singlepp::TrainIntegratedInput<double, int, int> > integrated_inputs;
    integrated_inputs.reserve(nrefs);
    for (std::size_t r = 0; r < nrefs; ++r) {
        auto markers = simulate_markers(num_labels[r], references[r]->nrow(), 25, 999 + r);
        if (r) {
            integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(references[r], labels[r].data(), std::move(markers)));
        } else {
            auto empty = std::make_shared<tatami::DenseMatrix<double, int, std::vector<double> > >(ngenes, 0, std::vector<double>(), true);
            integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(std::move(empty), labels[r].data(), std::move(markers)));
        }
    }

    std::string msg;
    try {
        singlepp::train_integrated(integrated_inputs, {});
    } catch (std::exception& e) {
        msg = e.what();
    }
    EXPECT_TRUE(msg.find("at least one column") != std::string::npos);
}

TEST_F(ClassifyIntegratedTrainErrorTest, AbsentLabels) {
    std::vector<singlepp::TrainIntegratedInput<double, int, int> > integrated_inputs;
    integrated_inputs.reserve(nrefs);
    std::vector<std::vector<int> > empty_labels(nrefs);
    for (std::size_t r = 0; r < nrefs; ++r) {
        auto markers = simulate_markers(num_labels[r], references[r]->nrow(), 25, 999 + r);
        empty_labels[r].resize(references[r]->ncol(), num_labels[r] - 1); // only the last label has any samples.
        integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(references[r], empty_labels[r].data(), std::move(markers)));
    }

    std::string msg;
    try {
        singlepp::train_integrated(integrated_inputs, {});
    } catch (std::exception& e) {
        msg = e.what();
    }
    EXPECT_TRUE(msg.find("no profiles") != std::string::npos);
}

TEST_F(ClassifyIntegratedTrainErrorTest, InconsistentTestNrows) {
    std::vector<singlepp::TrainIntegratedInput<double, int, int> > integrated_inputs;
    integrated_inputs.reserve(nrefs);
    for (std::size_t r = 0; r < nrefs; ++r) {
        auto markers = simulate_markers(num_labels[r], references[r]->nrow(), 25, 999 + r);
        auto halfgenes = ngenes / (r + 1);
        auto halved = std::make_shared<tatami::DenseMatrix<double, int, std::vector<double> > >(halfgenes, nsamples, std::vector<double>(halfgenes * nsamples), true);
        integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(std::move(halved), labels[r].data(), std::move(markers)));
    }

    std::string msg;
    try {
        singlepp::train_integrated(integrated_inputs, {});
    } catch (std::exception& e) {
        msg = e.what();
    }
    EXPECT_TRUE(msg.find("inconsistent number of rows") != std::string::npos);
}

/********************************************/

TEST(ClassifyIntegrated, FineTuneSparse) {
    std::size_t ngenes = 1000;
    std::size_t nsamples = 50;
    std::size_t nrefs = 4; // Needs at least 3 references for fine-tuning to actually happen.

    std::vector<int> num_labels;
    std::vector<std::vector<int> > labels;
    std::vector<singlepp::PerLabelMarkers<int> > markers;
    num_labels.reserve(nrefs);
    labels.reserve(nrefs);
    markers.reserve(nrefs);

    for (std::size_t r = 0; r < nrefs; ++r) {
        unsigned long long seed = r * 1055u;
        std::size_t nlabels = 3 + r;
        num_labels.push_back(nlabels);
        labels.push_back(spawn_labels(nsamples, nlabels, /* seed = */ seed * 10));
        markers.push_back(simulate_markers(nlabels, nlabels, /* markers = */ 40, /* seed = */ seed * 20));
    }

    std::vector<std::shared_ptr<tatami::Matrix<double, int> > > dense_references, sparse_references;
    dense_references.reserve(nrefs);
    sparse_references.reserve(nrefs);

    // Creating the integrated set of references.
    std::vector<singlepp::TrainIntegratedInput<double, int, int> > dense_integrated_inputs, sparse_integrated_inputs;
    dense_integrated_inputs.reserve(nrefs);
    sparse_integrated_inputs.reserve(nrefs);

    for (std::size_t r = 0; r < nrefs; ++r) {
        std::size_t seed = r * 456;
        dense_references.push_back(spawn_sparse_matrix(ngenes, nsamples, /* seed = */ seed, /* density = */ 0.3));
        sparse_references.push_back(tatami::convert_to_compressed_sparse<double, int>(*(dense_references.back()), true, {}));
        const auto labptr = labels[r].data();
        dense_integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(dense_references[r], labptr, markers[r]));
        sparse_integrated_inputs.push_back(singlepp::prepare_integrated_input<double, int>(sparse_references[r], labptr, markers[r]));
    }

    singlepp::TrainIntegratedOptions iopt;
    auto dense_integrated = singlepp::train_integrated(dense_integrated_inputs, iopt);
    auto sparse_integrated = singlepp::train_integrated(sparse_integrated_inputs, iopt);

    const int ntest = 100; 
    auto new_test = spawn_sparse_matrix(ngenes, ntest, /* seed = */ 302, /* density = */ 0.2);

    // Mocking up some of the best choices.
    auto chosen = mock_best_choices(ntest, num_labels, /* seed = */ 88);
    auto chosen_ptrs = pointerize_best_choices(chosen);

    auto dense_precomp = singlepp::precompute_integrated_details(dense_integrated, 0.8);
    singlepp::AnnotateIntegrated<false, int, double, double> dense_ft(dense_precomp);
    singlepp::AnnotateIntegrated<true, int, double, double> dense_ft2(dense_precomp);

    auto sparse_precomp = singlepp::precompute_integrated_details(sparse_integrated, 0.8);
    singlepp::AnnotateIntegrated<false, int, double, double> sparse_ft(sparse_precomp);
    singlepp::AnnotateIntegrated<true, int, double, double> sparse_ft2(sparse_precomp);

    const auto nmarkers = dense_integrated.subset().size();
    auto wrk = new_test->dense(false, std::make_shared<const std::vector<int> >(dense_integrated.subset()), {});
    std::vector<double> buffer(nmarkers);
    std::vector<int> refs_in_use;

    for (int t = 0; t < ntest; ++t) {
        auto vec = wrk->fetch(t, buffer.data()); 
        auto ranked = fill_ranks<int>(nmarkers, vec);

        std::vector<double> scores(nrefs, 0.5);
        const auto empty = t % nrefs;
        scores[empty] = 0; // forcing one of the labels to be zero so that it actually does the fine-tuning.

        auto score_copy = scores;
        auto expected = dense_ft.run_fine(t, ranked, dense_integrated, chosen_ptrs, dense_precomp.quantile_details, 0.05, score_copy, refs_in_use);
        EXPECT_NE(expected.first, empty);

        // Due to differences in numerical precision between dense/sparse calculations, comparisons may not be exact.
        // This results in different 'best' labels in the presence of near-ties, so if there's a mismatch,
        // we check that the delta is indeed near-zero, i.e., there is a near-tie. 
        score_copy = scores;
        auto dense_to_sparse = sparse_ft.run_fine(t, ranked, sparse_integrated, chosen_ptrs, sparse_precomp.quantile_details, 0.05, score_copy, refs_in_use);
        check_almost_equal_assignment(expected.first, expected.second, dense_to_sparse.first, dense_to_sparse.second);

        singlepp::RankedVector<double, int> sparse_ranked;
        for (auto r : ranked) {
            if (r.first) {
                sparse_ranked.push_back(r);
            }
        }

        score_copy = scores;
        auto sparse_to_dense = dense_ft2.run_fine(t, sparse_ranked, dense_integrated, chosen_ptrs, dense_precomp.quantile_details, 0.05, score_copy, refs_in_use);
        check_almost_equal_assignment(expected.first, expected.second, sparse_to_dense.first, sparse_to_dense.second);

        score_copy = scores;
        auto sparse_to_sparse = sparse_ft2.run_fine(t, sparse_ranked, sparse_integrated, chosen_ptrs, sparse_precomp.quantile_details, 0.05, score_copy, refs_in_use);
        check_almost_equal_assignment(expected.first, expected.second, sparse_to_sparse.first, sparse_to_sparse.second);
    }
}
