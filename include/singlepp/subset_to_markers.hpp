#ifndef SINGLEPP_SUBSET_TO_MARKERS_HPP
#define SINGLEPP_SUBSET_TO_MARKERS_HPP

#include "Markers.hpp"
#include "utils.hpp"

#include <vector>
#include <algorithm>

#include "sanisizer/sanisizer.hpp"

namespace singlepp {

// Use this method when the feature spaces are already identical.
template<typename Index_>
std::vector<Index_> subset_to_markers(const Index_ ref_nrow, PairwiseMarkers<Index_>& markers) {
    // Using ref_nrow as a missing-value placeholder, as all indices should be less than it.
    auto available = sanisizer::create<std::vector<Index_> >(ref_nrow, ref_nrow);
    std::vector<Index_> subset;
    for (const auto& mrk : markers) {
        for (const auto& mm : mrk) {
            for (const auto y : mm) {
                auto& av = available[y];
                if (av == ref_nrow) {
                    av = 0; // any value != ref_nrow will do here, and ref_nrow > 0 at this point (otherwise we'd segfault).
                    subset.emplace_back(y);
                }
            }
        }
    }

    // Output is sorted by the row indices, which are the same in both test and reference matrices.
    std::sort(subset.begin(), subset.end());
    const auto nsubset = subset.size();
    for (I<decltype(nsubset)> s = 0; s < nsubset; ++s) {
        available[subset[s]] = s;
    }

    for (auto& mrk : markers) {
        for (auto& mm : mrk) {
            for (auto& y : mm) {
                y = available[y];
            }
        }
    }

    return subset;
}

}

#endif
