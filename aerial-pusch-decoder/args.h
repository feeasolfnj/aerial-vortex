#pragma once
#include <stdint.h>
// Two-code-block RV0 profile; all bit positions are in the full BG1 graph.
struct decode_args_t {
    uint64_t p0,p1,p2,p3,p4,p5;
    uint32_t z,a,kprime,e,qm,max_iter;
    float llr_scale;
};
