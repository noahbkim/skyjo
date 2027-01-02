#pragma once

#include <stdio.h>
#include <stdlib.h>

#include "skyjo.h"

/// Fail the whole test program with a message.
#define CHECK(condition, ...)                                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(condition))                                                                                              \
        {                                                                                                              \
            printf("FAILED %s:%d: %s\n  ", __FILE__, __LINE__, #condition);                                            \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

/// Small deterministic generator, so failures reproduce on every platform.
static uint64_t random_state = 1;

static inline void
random_seed(uint64_t seed)
{
    random_state = seed * 0x9E3779B97F4A7C15u + 1;
}

/// Get a random integer in [0, n).
static inline int
random_below(int n)
{
    random_state ^= random_state << 13;
    random_state ^= random_state >> 7;
    random_state ^= random_state << 17;
    return (int)((random_state >> 33) % (uint64_t)n);
}
