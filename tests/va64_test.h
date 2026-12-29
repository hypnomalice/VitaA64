/* SPDX-License-Identifier: MIT */
#ifndef VA64_TEST_H
#define VA64_TEST_H

#include <stdio.h>
#include <stdlib.h>

#define VA64_CHECK(expr)                                                      \
    do {                                                                      \
        if (!(expr)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

#endif /* VA64_TEST_H */
