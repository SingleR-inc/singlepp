#ifndef SINGLEPP_TRAIN_SINGLE_HPP
#define SINGLEPP_TRAIN_SINGLE_HPP

#include "defs.hpp"

#include "tatami/tatami.hpp"

#include "build_reference.hpp"
#include "subset_to_markers.hpp"
#include "utils.hpp"

#include <vector>
#include <memory>
#include <cstddef>
#include <cassert>

/**
 * @file train_single.hpp
 * @brief Train a classifier from a single reference.
 */

namespace singlepp {

/**
 * @brief Options for `train_single()` and friends.
 */
struct TrainSingleOptions {
    /**
     * Number of threads to use.
     * The parallelization scheme is determined by `tatami::parallelize()`.
     */
    int num_threads = 1;
};

/**
 * @brief Classifier trained from a single reference.
 *
 * Instances of this class should not be directly constructed, but instead returned by calling `train_single()` on a reference dataset.
 * Each instance can be used in `classify_single()` with a test dataset that has the same number and order of genes as the reference dataset. 
 * 
 * @tparam Index_ Integer type of the row/column indices of the matrix.
 * @tparam Float_ Floating-point type of the correlations and scores.
 */
template<typename Index_, typename Float_> 
class TrainedSingle {
public:
    /**
     * @cond
     */
    TrainedSingle(
        Index_ nrow,
        PairwiseMarkers<Index_> markers,
        std::vector<Index_> subset,
        BuiltReference<Index_, Float_> built
    ) : 
        my_nrow(nrow),
        my_markers(std::move(markers)),
        my_subset(std::move(subset)),
        my_built(std::move(built)) 
    {
        assert(is_sorted_unique(subset.size(), subset.data()));

        [[maybe_unused]] const auto nlabels = my_built.dense.has_value() ? my_built.dense->size() : my_built.sparse->size();
        assert(sanisizer::is_equal(my_markers.size(), nlabels));
        for ([[maybe_unused]] const auto& mm : my_markers) {
            assert(sanisizer::is_equal(mm.size(), nlabels));
        }
    }
    /**
     * @endcond
     */

private:
    Index_ my_nrow;
    PairwiseMarkers<Index_> my_markers;
    std::vector<Index_> my_subset;
    BuiltReference<Index_, Float_> my_built;

public:
    /**
     * @return Number of genes in this reference.
     */
    Index_ num_genes() const {
        return my_nrow;
    }

    /**
     * @return Number of labels in this reference.
     */
    Index_ num_labels() const { // Number of labels <= number of profiles as each label is non-empty, so it must fit in an Index_. 
        if (my_built.sparse.has_value()) {
            return my_built.sparse->size();
        } else {
            return my_built.dense->size();
        }
    }

    /**
     * @param l Label of interest.
     * This should be a non-negative integer that is less than `num_labels()`.
     * @return Number of profiles in this reference for the `l`-th label.
     */
    Index_ num_profiles(Index_ l) const {
        if (my_built.sparse.has_value()) {
            return get_num_samples((*(my_built.sparse))[l]);
        } else {
            return get_num_samples((*(my_built.dense))[l]);
        }
    }

    /**
     * @return Markers for each pairwise comparison between labels, see `PairwiseMarkers` for a description of the structure.
     * However, each marker is no longer represented by a row index into the reference matrix.
     * Instead, each marker is represented by an index into the subset vector returned by `subset()`,
     * e.g., `subset()[markers()[2][1].front()]` is the row index of the first marker of the third label over the first label.
     */
    const PairwiseMarkers<Index_>& markers() const {
        return my_markers;
    }

    /**
     * @return The subset of genes in this reference that were used in the classification.
     * Each entry is a row index into the reference matrix.
     * Entries are guaranteed to be sorted and unique.
     */
    const std::vector<Index_>& subset() const {
        return my_subset;
    }

    /**
     * @cond
     */
    const auto& built() const {
        return my_built;
    }
    /**
     * @endcond
     */
};

/**
 * Prepare a single labelled reference dataset for use in `classify_single()`.
 * This involves pre-ranking the markers based on their expression in each reference profile, so that the Spearman correlations can be computed without repeated sorting. 
 * The classifier returned by this function should only be used in `classify_single()` with a test dataset that has the same genes as the reference dataset.
 * 
 * @tparam Value_ Numeric type of the matrix values.
 * @tparam Index_ Integer type of the row/column indices of the matrix.
 * @tparam Label_ Integer type of the reference labels.
 * @tparam Float_ Floating-point type of the correlations and scores.
 *
 * @param ref Matrix for the reference expression profiles.
 * Rows are genes while columns are profiles.
 * @param[in] labels An array of length equal to the number of columns of `ref`, containing the label for each reference profile.
 * Labels should be integers in \f$[0, L)\f$ where \f$L\f$ is the number of unique labels.
 * Each label in this range should occur at least once in `labels`, i.e., each label should be represented by at least one reference profile.
 * @param markers A vector of vectors of ranked marker genes for each pairwise comparison between labels. 
 * Both `markers.size()` and `markers[i].size()` should be equal to the number of unique labels \f$L\f$.
 * Each marker gene should be defined as a row index in `ref`.
 * See `singlepp::PairwiseMarkers` for more details.
 * @param options Further options.
 *
 * @return A pre-built classifier that can be used in `classify_single()` with a test dataset.
 */
template<typename Float_ = double, typename Value_, typename Index_, typename Label_>
TrainedSingle<Index_, Float_> train_single(
    const tatami::Matrix<Value_, Index_>& ref,
    const Label_* labels,
    PairwiseMarkers<Index_> markers,
    const TrainSingleOptions& options
) {
    auto subset = subset_to_markers(ref.nrow(), markers);
    const auto num_labels = markers.size();
    auto subref = build_reference<Float_>(ref, labels, num_labels, subset, options.num_threads);
    const Index_ test_nrow = ref.nrow(); // remember, test and ref are assumed to have the same features.
    return TrainedSingle<Index_, Float_>(test_nrow, std::move(markers), std::move(subset), std::move(subref));
}

}

#endif
