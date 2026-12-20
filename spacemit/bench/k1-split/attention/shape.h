#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <iterator>

constexpr int workers = 8, group_size = 4, dim = 256;
constexpr int head_counts[] = {8, 16};
constexpr int histories[] = {8192, 16384, 32768};

struct Shape {
    int heads;
    int n;
    std::string arm;
};

// Use the same shapes for the plan and the command line.
template<size_t N>
static Shape read_shape(int argc, char ** argv, const char * const (&arms)[N],
                        int queries, int repeats, float tolerance) {
    const bool list = argc == 2 && std::string(argv[1]) == "--plan";
    for (int heads : head_counts) {
        for (int n : histories) {
            for (auto arm : arms) {
                if (list) {
                    std::printf("%d %d %s %d %d %d %.9g\n", heads, n, arm, workers, heads / group_size,
                                heads * queries * dim * repeats, tolerance);
                } else if (argc == 4 && std::to_string(heads) == argv[1] &&
                           std::to_string(n) == argv[2] && std::string(arm) == argv[3]) {
                    return {heads, n, arm};
                }
            }
        }
    }
    if (list) {
        std::printf("end %zu\n", std::size(head_counts) * std::size(histories) * N);
        std::exit(0);
    }
    std::fprintf(stderr, "Use probe HEADS HISTORY MODE. See probe --plan for valid values.\n");
    std::exit(2);
}
