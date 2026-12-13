#include <gtest/gtest.h>

#include "singlepp/RankedVector.hpp"

TEST(RankedVectorFiller, DenseNoOp) {
    std::vector<int> foo{ 2, 6, 18, 23, 53, 99 };
    singlepp::RankedVectorFiller<false, int> ss(foo);

    std::vector<double> stuff { 0.34817868, 0.24918308, 0.75879770, 0.71893282, 0.78199329, 0.09039928 };
    singlepp::RankedVector<double, int> vec;
    ss.fill_ranks(stuff.data(), vec);

    EXPECT_EQ(vec.size(), foo.size());
    std::vector<double> reformatted(stuff.size());
    for (auto rr : vec) {
        reformatted[rr.second] = rr.first;
    }
    EXPECT_EQ(reformatted, stuff);
}

TEST(RankedVectorFiller, SparseNoOp) {
    std::vector<int> foo{ 2, 6, 18, 23, 53, 99 };
    EXPECT_TRUE(singlepp::is_sorted_unique(foo.size(), foo.data()));

    std::vector<double> vstuff{ 0.31, -0.23, 0.45 };
    std::vector<int> istuff{ 6, 18, 99 };
    tatami::SparseRange<double, int> stuff(3, vstuff.data(), istuff.data());

    singlepp::RankedVectorFiller<true, int> ss(foo);
    singlepp::RankedVector<double, int> vec;
    ss.fill_ranks(stuff, vec);

    singlepp::RankedVector<double, int> expected;
    for (std::size_t i = 0; i < vstuff.size(); ++i) {
        expected.emplace_back(vstuff[i], istuff[i]);
    }
    std::sort(expected.begin(), expected.end());
    auto transformed = vec;
    for (auto& tt : transformed) {
        tt.second = foo[tt.second];
    }
    EXPECT_EQ(transformed, expected);
}
