// A 40-line unit test framework so you don't need to install anything.
// Usage (in exactly one .cu file per test binary):
//
//   #include "minitest.h"
//   TEST(adds_two_numbers) { EXPECT_EQ(1 + 1, 2); }
//   MINITEST_MAIN
//
// The binary exits with 0 when every test passes, 1 otherwise, which is
// what CTest looks at.
#pragma once
#include <cmath>
#include <cstdio>
#include <vector>

namespace minitest {
struct Test { const char* name; void (*fn)(); };
inline std::vector<Test>& all() { static std::vector<Test> t; return t; }
inline int& failures() { static int f = 0; return f; }
struct Register { Register(const char* n, void (*f)()) { all().push_back({n, f}); } };
inline int run() {
    int failedTests = 0;
    for (auto& t : all()) {
        int before = failures();
        t.fn();
        bool ok = failures() == before;
        if (!ok) failedTests++;
        printf("[%s] %s\n", ok ? " OK " : "FAIL", t.name);
    }
    printf("%zu tests, %d failed\n", all().size(), failedTests);
    return failedTests == 0 ? 0 : 1;
}
}  // namespace minitest

#define TEST(name)                                                        \
    static void name();                                                   \
    static minitest::Register reg_##name(#name, name);                    \
    static void name()

#define EXPECT_TRUE(cond)                                                 \
    do { if (!(cond)) { minitest::failures()++;                           \
        printf("    %s:%d: expected %s\n", __FILE__, __LINE__, #cond); }  \
    } while (0)

#define EXPECT_EQ(a, b)                                                   \
    do { auto va = (a); auto vb = (b); if (!(va == vb)) {                 \
        minitest::failures()++;                                           \
        printf("    %s:%d: %s == %s failed\n", __FILE__, __LINE__, #a, #b); } \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                            \
    do { double va = (a), vb = (b); if (std::fabs(va - vb) > (tol)) {     \
        minitest::failures()++;                                           \
        printf("    %s:%d: |%g - %g| > %g\n", __FILE__, __LINE__, va, vb, (double)(tol)); } \
    } while (0)

#define MINITEST_MAIN int main() { return minitest::run(); }
