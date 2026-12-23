#include "tensor_assignment.cuh"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace ta = Chimera::tensor_assignment;

namespace {
// Small integers make the L2 reference exact in FP32. Include a duplicate
// centroid in a later partition to test deterministic tie breaking.
void exercise(int clusters) {
    std::mt19937 gen(1234);
    std::vector<uint16_t> centers(clusters * ta::D);
    std::vector<int> exact(centers.size());
    for (size_t i = 0; i < centers.size(); ++i) {
        exact[i] = static_cast<int>(gen() % 15) - 7;
        centers[i] = __half_as_ushort(__float2half(float(exact[i])));
    }
    if (clusters > ta::W) {
        std::copy_n(centers.begin(), ta::D, centers.end() - ta::D);
        std::copy_n(exact.begin(), ta::D, exact.end() - ta::D);
    }
    ta::Workspace workspace(centers);
    std::vector<uint16_t> rows(ta::B * ta::D);
    std::vector<uint32_t> labels(ta::B + 1);
    for (int count : {1, 31, 32, 127, 128, 129, ta::B, 13}) {
        // Reuse the workspace after a full batch, including both tail shapes.
        std::fill_n(rows.begin(), count * ta::D, uint16_t(0));
        for (int i = 1; i < count; ++i) {
            auto src = centers.begin() + (i % clusters) * ta::D;
            std::copy_n(src, ta::D, rows.begin() + i * ta::D);
        }
        labels[count] = UINT32_MAX;
        workspace.run(rows.data(), count, labels.data());
        if (labels[count] != UINT32_MAX)
            throw std::runtime_error("Overwrote a label outside the batch");
        // A zero row must select the shortest real centroid, never padding.
        int nearest = 0, best = INT32_MAX;
        for (int i = 0; i < clusters; ++i) {
            int norm = 0;
            for (int j = 0; j < ta::D; ++j) {
                int x = exact[i * ta::D + j];
                norm += x * x;
            }
            if (norm < best) {
                nearest = i;
                best = norm;
            }
        }
        for (int i = 0; i < count; ++i) {
            int expected = i ? i % clusters : nearest;
            if (clusters > ta::W && expected == clusters - 1)
                expected = 0;
            if (labels[i] != static_cast<unsigned>(expected))
                throw std::runtime_error("Unexpected nearest centroid");
        }
    }
}
} // namespace

int main() {
    for (int clusters : {1, 63, 64, 65, 511, 512, 513, 1027})
        exercise(clusters);
    std::puts("Tensor assignment passed all batch, centroid and tie checks");
}
