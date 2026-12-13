#ifndef SINGLEPP_TRAIN_INTEGRATED_HPP
#define SINGLEPP_TRAIN_INTEGRATED_HPP

#include "defs.hpp"

#include "tatami/tatami.hpp"

#include "build_reference.hpp"
#include "Markers.hpp"
#include "utils.hpp"

#include <vector>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <cassert>

/**
 * @file train_integrated.hpp
 * @brief Prepare for integrated classification across references.
 */

namespace singlepp {

/**
 * @brief Input to `train_integrated()`.
 *
 * Instances of this class should not be manually created but instead returned by `prepare_integrated_input()`. 
 *
 * @tparam Value_ Numeric type of the matrix values.
 * @tparam Index_ Integer type of the row/column indices of the matrix.
 * @tparam Label_ Integer type of the reference labels.
 */
template<typename Value_, typename Index_, typename Label_>
struct TrainIntegratedInput {
    /**
     * @cond
     */
    std::shared_ptr<const tatami::Matrix<Value_, Index_> > ref;
    const Label_* labels;
    PerLabelMarkers<Index_> markers;
    Index_ test_nrow;
    /**
     * @endcond
     */
};

/**
 * Prepare a reference dataset for `train_integrated()`.
 * This overload assumes that the reference and test datasets have the same genes.
 * All inputs are expected to remain valid until `train_integrated()` is called.
 *
 * @tparam Value_ Numeric type of the matrix values.
 * @tparam Index_ Integer type of the row/column indices of the matrix.
 * @tparam Label_ Integer type of the labels.
 *
 * @param ref Pointer to a matrix containing the reference expression values, where rows are genes and columns are reference profiles.
 * The number and identity of genes should be identical to the test dataset to be classified in `classify_integrated()`.
 * The matrix should have at least one column.
 * @param[in] labels Pointer to an array of length equal to the number of columns of `ref`, containing the label for each reference profile.
 * Labels should be integers in `[0, markers.size())`.
 * Each label in this range should occur at least once in `labels`, i.e., each label should be represented by at least one reference profile.
 * @param markers Vector of label-specific markers, of length equal to the number of unique labels.
 * Each marker gene should be defined as a row index in `ref`.
 * See `singlepp::PerLabelMarkers` for more details.
 *
 * @return An opaque input object for `train_integrated()`.
 */
template<typename Value_, typename Index_, typename Label_>
TrainIntegratedInput<Value_, Index_, Label_> prepare_integrated_input(
    std::shared_ptr<const tatami::Matrix<Value_, Index_> > ref,
    const Label_* labels, 
    PerLabelMarkers<Index_> markers
) {
    TrainIntegratedInput<Value_, Index_, Label_> output;
    output.ref = std::move(ref);
    output.labels = labels;
    output.markers = std::move(markers);
    output.test_nrow = output.ref->nrow(); // remember, test and ref are assumed to have the same features.
    return output;
}

/**
 * @cond
 */
template<typename Index_>
struct IntegratedReference {
    struct DensePerLabel {
        Index_ num_samples;
        std::vector<Index_> markers; // indices to 'universe'
        RankedVector<Index_, Index_> all_ranked; // .second contains indices to 'universe'
    };

    struct SparsePerLabel {
        Index_ num_samples;
        std::vector<Index_> markers; // indices to 'universe'
        RankedVector<Index_, Index_> negative_ranked, positive_ranked; // .second contains indices to 'universe'
        std::vector<std::size_t> negative_indptrs, positive_indptrs; 
    };

    std::optional<std::vector<DensePerLabel> > dense;
    std::optional<std::vector<SparsePerLabel> > sparse;
};
/**
 * @endcond
 */

/**
 * @brief Classifier that integrates multiple reference datasets.
 * @tparam Index_ Integer type of the row/column indices of the matrix.
 */
template<typename Index_>
class TrainedIntegrated {
public:
    /**
     * @cond
     */
    TrainedIntegrated(Index_ test_nrow, std::vector<Index_> universe, std::vector<IntegratedReference<Index_> > references) :
        my_test_nrow(test_nrow),
        my_universe(std::move(universe)),
        my_references(std::move(references))
    {
        assert(is_sorted_unique(my_universe.size(), my_universe.data()));
    }

    const auto& references() const {
        return my_references;
    }
    /**
     * @endcond
     */

private:
    Index_ my_test_nrow;
    std::vector<Index_> my_universe;
    std::vector<IntegratedReference<Index_> > my_references;

public:
    /**
     * @return Number of reference datasets.
     */
    std::size_t num_references() const {
        return my_references.size();
    }

    /**
     * @return Number of rows that should be present in the test dataset.
     */
    Index_ test_nrow() const {
        return my_test_nrow;
    }

    /**
     * @return The subset of genes in the test dataset to be used for classification.
     * Each value is a row index into the test matrix.
     * Values are sorted and unique.
     */
    const std::vector<Index_>& subset() const {
        return my_universe;
    }

    /**
     * @param r Reference dataset of interest.
     * @return Number of labels in this reference.
     */
    std::size_t num_labels(std::size_t r) const {
        const auto& ref = my_references[r];
        if (ref.dense.has_value()) {
            return ref.dense->size();
        } else {
            return ref.sparse->size();
        }
    }

    /**
     * @param r Reference dataset of interest.
     * @return Number of profiles in this reference.
     */
    std::size_t num_profiles(std::size_t r) const {
        std::size_t num_prof = 0;
        const auto& ref = my_references[r];
        if (ref.dense.has_value()) {
            for (const auto& lab : *(ref.dense)) {
                num_prof += sanisizer::sum<std::size_t>(num_prof, lab.num_samples);
            }
        } else {
            for (const auto& lab : *(ref.sparse)) {
                num_prof += sanisizer::sum<std::size_t>(num_prof, lab.num_samples);
            }
        }
        return num_prof;
    }
};

/**
 * @brief Options for `train_integrated()`. 
 */
struct TrainIntegratedOptions {
    /**
     * Number of threads to use.
     * The parallelization scheme is determined by `tatami::parallelize()`.
     */
    int num_threads = 1;
};

/**
 * @cond
 */
template<bool ref_sparse_, typename Value_, typename Index_, typename Label_>
void train_integrated_per_reference_simple(
    const TrainIntegratedInput<Value_, Label_, Index_>& input,
    const std::vector<Index_>& universe,
    const std::vector<Index_>& remap_test_to_universe,
    const TrainIntegratedOptions& options,
    const std::vector<Index_>& positions,
    std::vector<std::vector<RankedVector<Index_, Index_> > >& out_ranked,
    typename std::conditional<ref_sparse_, std::vector<std::vector<RankedVector<Index_, Index_> > >&, bool>::type other_ranked 
) {
    const auto& ref = *(input.ref);
    const auto NC = ref.ncol();
    const auto num_universe = universe.size();

    tatami::parallelize([&](int, Index_ start, Index_ len) {
        auto vbuffer = sanisizer::create<std::vector<Value_> >(num_universe);
        auto ibuffer = [&](){
            if constexpr(ref_sparse_) {
                return sanisizer::create<std::vector<Index_> >(num_universe);
            } else {
                return false;
            }
        }();

        RankedVector<Value_, Index_> tmp_ranked;
        tmp_ranked.reserve(num_universe);

        // 'universe' technically refers to the row indices of the test matrix,
        // but in simple mode, the rows of the test and reference are the same, so we can use it directly here.
        tatami::VectorPtr<Index_> universe_ptr(tatami::VectorPtr<Index_>{}, &universe);
        tatami::Options opt;
        opt.sparse_ordered_index = false; // doesn't need ordering as fill_ranks() will resort by value anyway.
        auto ext = tatami::consecutive_extractor<ref_sparse_>(ref, false, start, len, std::move(universe_ptr), opt);

        for (Index_ c = start, end = start + len; c < end; ++c) {
            tmp_ranked.clear();

            if constexpr(ref_sparse_) {
                auto info = ext->fetch(vbuffer.data(), ibuffer.data());
                for (I<decltype(info.number)> i = 0; i < info.number; ++i) {
                    const auto remapped = remap_test_to_universe[info.index[i]];
                    assert(sanisizer::is_less_than(remapped, num_universe));
                    tmp_ranked.emplace_back(info.value[i], remapped);
                }
            } else {
                auto ptr = ext->fetch(vbuffer.data());
                for (I<decltype(num_universe)> i = 0; i < num_universe; ++i) {
                    tmp_ranked.emplace_back(ptr[i], i); // a.k.a. remap_test_to_universe[universe[i]]. 
                }
            }

            std::sort(tmp_ranked.begin(), tmp_ranked.end());

            if constexpr(ref_sparse_) {
                const auto tStart = tmp_ranked.begin(), tEnd = tmp_ranked.end();
                auto zero_ranges = find_zero_ranges<Value_, Index_>(tStart, tEnd);
                simplify_ranks<Value_, Index_>(tStart, zero_ranges.first, out_ranked[input.labels[c]][positions[c]]);
                simplify_ranks<Value_, Index_>(zero_ranges.second, tEnd, other_ranked[input.labels[c]][positions[c]]);
            } else {
                simplify_ranks(tmp_ranked, out_ranked[input.labels[c]][positions[c]]);
            }
        }
    }, NC, options.num_threads);
}
/**
 * @endcond
 */

/**
 * @tparam Value_ Numeric type of the matrix values.
 * @tparam Index_ Integer type of the row/column indices of the matrix.
 * @tparam Label_ Integer type of the labels.
 *
 * @param inputs Vector of references, each of which is typically constructed with `prepare_integrated_input()`.
 * @param options Further options.
 *
 * @return A pre-built classifier that integrates multiple references, for use in `classify_integrated()`.
 */
template<typename Value_, typename Index_, typename Label_>
TrainedIntegrated<Index_> train_integrated(const std::vector<TrainIntegratedInput<Value_, Index_, Label_> >& inputs, const TrainIntegratedOptions& options) {
    const auto nrefs = inputs.size();

    // Checking that the number of genes in the test dataset are consistent.
    Index_ test_nrow = 0;
    if (inputs.size()) {
        test_nrow = inputs.front().test_nrow;
        for (const auto& in : inputs) {
            if (!sanisizer::is_equal(in.test_nrow, test_nrow)) {
                throw std::runtime_error("inconsistent number of rows in the test dataset across entries of 'inputs'");
            }
        }
    }

    // Identify the union of all marker genes as the universe.
    std::vector<Index_> universe;
    auto remap_test_to_universe = sanisizer::create<std::vector<Index_> >(test_nrow, test_nrow); 
    {
        auto present = sanisizer::create<std::vector<char> >(test_nrow);
        auto count_refs = sanisizer::create<std::vector<I<decltype(nrefs)> > >(test_nrow);
        universe.reserve(test_nrow);

        for (I<decltype(nrefs)> r  = 0; r < nrefs; ++r) {
            const auto& markers = inputs[r].markers;
            for (const auto& labmrk : markers) {
                for (const auto y : labmrk) {
                    if (!present[y]) {
                        present[y] = true;
                        universe.push_back(y);
                    }
                }
            }
        }

        universe.shrink_to_fit();
        std::sort(universe.begin(), universe.end());
        const auto num_universe = universe.size();
        for (I<decltype(num_universe)> u = 0; u < num_universe; ++u) {
            remap_test_to_universe[universe[u]] = u;
        }
    }

    // Remapping the per-label markers for this reference to refer to our universe.
    auto references = sanisizer::create<std::vector<IntegratedReference<Index_> > >(nrefs);
    for (I<decltype(nrefs)> r = 0; r < nrefs; ++r) {
        const auto& curinput = inputs[r];
        const auto& currefmarkers = curinput.markers;
        const auto nlabels = currefmarkers.size();
        auto& currefout = references[r];

        if (curinput.ref->is_sparse()) {
            currefout.sparse.emplace(sanisizer::as_size_type<I<decltype(*(currefout.sparse))> >(nlabels));
            for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
                auto& markers = (*(currefout.sparse))[l].markers; 
                const auto& curlabmarkers = currefmarkers[l];
                markers.reserve(curlabmarkers.size());
                for (const auto y : curlabmarkers) {
                    markers.push_back(remap_test_to_universe[y]);
                }
            }

        } else {
            currefout.dense.emplace(sanisizer::as_size_type<I<decltype(*(currefout.dense))> >(nlabels));
            for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
                auto& markers = (*(currefout.dense))[l].markers; 
                const auto& curlabmarkers = currefmarkers[l];
                markers.reserve(curlabmarkers.size());
                for (const auto y : curlabmarkers) {
                    markers.push_back(remap_test_to_universe[y]);
                }
            }
        }
    }

    // Now, we create ranked vectors for each profile in the reference.
    for (I<decltype(nrefs)> r = 0; r < nrefs; ++r) {
        const auto& curinput = inputs[r];
        auto& currefout = references[r];

        // We enforce a non-zero number of samples as this implies that there is at least one label.
        // Otherwise, if we had no labels, we would have to explicitly ignore this reference during classification.
        // Specifically, the 'assigned' vector in classify_integrated() wouldn't refer to a valid label and have to be handled specially.
        const Index_ NC = curinput.ref->ncol();
        if (NC == 0) {
            throw std::runtime_error("reference dataset must have at least one column");
        }
        std::vector<Index_> positions;
        sanisizer::reserve(positions, NC);

        const auto nlabels = curinput.markers.size();
        auto samples_per_label = sanisizer::create<std::vector<Index_> >(nlabels);
        for (Index_ c = 0; c < NC; ++c) {
            auto& pos = samples_per_label[curinput.labels[c]];
            positions.push_back(pos);
            ++pos;
        }

        // We check that each label is non-empty to avoid having to deal with labels that emit invalid scores,
        // in the unusual case that the 'assigned' vector is set to that label.
        // This is also consistent with the behavior of train_single().
        for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
            if (samples_per_label[l] == 0) {
                throw std::runtime_error("no profiles available for label " + std::to_string(l) + " in reference " + std::to_string(r));
            }
        }

        if (curinput.ref->is_sparse()) {
            auto negative_ranked = sanisizer::create<std::vector<std::vector<RankedVector<Index_, Index_> > > >(nlabels);
            auto positive_ranked = sanisizer::create<std::vector<std::vector<RankedVector<Index_, Index_> > > >(nlabels);
            for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
                const auto num_samples = samples_per_label[l];
                sanisizer::resize(negative_ranked[l], num_samples);
                sanisizer::resize(positive_ranked[l], num_samples);
            }

            train_integrated_per_reference_simple<true, Value_>(
                curinput,
                universe,
                remap_test_to_universe,
                options,
                positions,
                negative_ranked,
                positive_ranked
            );

            for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
                auto& curlabout = (*(currefout.sparse))[l];
                const auto num_samples = samples_per_label[l];
                curlabout.num_samples = num_samples;

                I<decltype(curlabout.negative_ranked.size())> num_neg = 0;
                for (const auto& x : negative_ranked[l]) {
                    num_neg = sanisizer::sum<I<decltype(num_neg)> >(num_neg, x.size());
                }

                I<decltype(curlabout.positive_ranked.size())> num_pos = 0;
                for (const auto& x : positive_ranked[l]) {
                    num_pos = sanisizer::sum<I<decltype(num_pos)> >(num_pos, x.size());
                }

                curlabout.negative_ranked.reserve(num_neg);
                curlabout.negative_indptrs.reserve(sanisizer::sum<I<decltype(curlabout.negative_indptrs.size())> >(num_samples, 1));
                curlabout.negative_indptrs.push_back(0);
                for (const auto& x : negative_ranked[l]) {
                    curlabout.negative_ranked.insert(curlabout.negative_ranked.end(), x.begin(), x.end());
                    curlabout.negative_indptrs.push_back(curlabout.negative_ranked.size());
                }

                curlabout.positive_ranked.reserve(num_pos);
                curlabout.positive_indptrs.reserve(sanisizer::sum<I<decltype(curlabout.positive_indptrs.size())> >(num_samples, 1));
                curlabout.positive_indptrs.push_back(0);
                for (const auto& x : positive_ranked[l]) {
                    curlabout.positive_ranked.insert(curlabout.positive_ranked.end(), x.begin(), x.end());
                    curlabout.positive_indptrs.push_back(curlabout.positive_ranked.size());
                }
            }

        } else {
            auto out_ranked = sanisizer::create<std::vector<std::vector<RankedVector<Index_, Index_> > > >(nlabels);
            for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
                const auto num_samples = samples_per_label[l];
                sanisizer::resize(out_ranked[l], num_samples);
            }

            train_integrated_per_reference_simple<false, Value_>(
                curinput,
                universe,
                remap_test_to_universe,
                options,
                positions,
                out_ranked,
                true
            );

            for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
                auto& curlabout = (*(currefout.dense))[l];
                curlabout.num_samples = samples_per_label[l];
                curlabout.all_ranked.reserve(sanisizer::product<I<decltype(curlabout.all_ranked.size())> >(universe.size(), curlabout.num_samples));
                for (const auto& x : out_ranked[l]) {
                    curlabout.all_ranked.insert(curlabout.all_ranked.end(), x.begin(), x.end());
                }
            }
        }
    }

    return TrainedIntegrated<Index_>(test_nrow, std::move(universe), std::move(references));
}

}

#endif
