#pragma once
#include <stdint.h>
struct frontend_args_t {
    uint64_t p0,p1,p2,p3,p4,p5;
    uint32_t slot,dmrs_id,scid,data_cinit;
};
