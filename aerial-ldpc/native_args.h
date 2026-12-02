#pragma once
#include <stdint.h>
struct native_args_t {
    uint64_t input_addr, output_addr, table_addr;
    uint32_t puncture;
    uint32_t pad;
};
