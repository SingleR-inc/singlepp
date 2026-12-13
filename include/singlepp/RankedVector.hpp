#ifndef SINGLEPP_RANKED_VECTOR_HPP
#define SINGLEPP_RANKED_VECTOR_HPP

#include "utils.hpp"

#include "tatami/tatami.hpp"
#include "sanisizer/sanisizer.hpp"

#include <algorithm>
#include <vector>
#include <type_traits>
#include <cassert>

namespace singlepp {

template<typename Stat_, typename Index_>
using RankedVector = std::vector<std::pair<Stat_, Index_> >;

template<bool sparse_, typename Index_>
class RankedVectorFiller {
private:
    typename std::conditional<sparse_, std::vector<Index_>, bool>::type my_remapping;
    typename std::conditional<sparse_, Index_, bool>::type my_remap_start = 0;
    typename std::conditional<sparse_, bool, Index_>::type my_subset_size = 0;

public:
    RankedVectorFiller(const std::vector<Index_>& sub) {
        assert(is_sorted_unique(sub.size(), sub.data()));
        if constexpr(sparse_) {
            const auto num_subset = sub.size();
            if (num_subset) {
                my_remap_start = sub[0];
                tatami::resize_container_to_Index_size(my_remapping, sub[num_subset - 1] - my_remap_start + 1);
                for (I<decltype(num_subset)> s = 0; s < num_subset; ++s) {
                    my_remapping[sub[s] - my_remap_start] = s;
                }
            }
        } else {
            my_subset_size = sub.size(); // cast to Index_ is known to be safe, subset must be less than the number of rows.
        }
    }

public:
    template<typename Input_, typename Stat_>
    void fill_ranks(const Input_& input, RankedVector<Stat_, Index_>& vec) const {
        // The indices in the output 'vec' refer to positions on the subset
        // vector, as if the input data was already subsetted. 
        vec.clear();

        if constexpr(sparse_) {
            for (I<decltype(input.number)> s = 0; s < input.number; ++s) {
                vec.emplace_back(input.value[s], my_remapping[input.index[s] - my_remap_start]);
            }
        } else {
            for (Index_ s = 0; s < my_subset_size; ++s) {
                vec.emplace_back(input[s], s);
            }
        }

        // RankedVector's whole schtick is that it's sorted, so we make sure of it here.
        std::sort(vec.begin(), vec.end());
    }
};

}

#endif
