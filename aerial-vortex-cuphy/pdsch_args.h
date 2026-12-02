#pragma once
#include <stdint.h>
struct pdsch_vortex_args_t {
    uint64_t p0,p1,p2;
    uint32_t slot,dmrs_id,scid,mask,start_sym,n_sym,half_output;
    float beta_qam,beta_dmrs;
};
