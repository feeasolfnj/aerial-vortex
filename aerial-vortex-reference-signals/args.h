#pragma once
#include <stdint.h>

struct IQ {float r, i;};
struct PilotTerm {uint32_t sc, sym, m; int32_t sign;};
struct PilotPlan {uint32_t port, out_rb, count; PilotTerm t[8];};
struct arg_t {
    uint64_t p[6];
    uint32_t n, nsc, nant, rows_out, ports, slot, identity, prime, root, symbol, comb_offset;
    float beta;
};
static_assert(sizeof(PilotPlan)==140, "host/device plan layout");

