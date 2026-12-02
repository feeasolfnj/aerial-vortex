#pragma once
// Actual cuPHY public ABI header from the locally checked-out Aerial revision.
#include <cuphy_api.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint64_t device_cycles;
    uint64_t instructions;
    uint64_t ch_est_cycles;
    uint64_t noise_cycles;
    uint64_t symbol_cycles;
    uint64_t rate_recovery_cycles;
    uint64_t ldpc_cycles;
    uint64_t crc_cycles;
    uint32_t iterations[2];
    uint32_t syndrome[2];
    uint32_t cores,warps,threads,block_threads;
    float noise_variance;
} cuphyVortexPuschStats_t;
// Private diagnostics, not part of the original Aerial API.
cuphyStatus_t cuphyVortexGetPuschStats(cuphyPuschRxHndl_t,cuphyVortexPuschStats_t*);
typedef struct {
    uint64_t device_cycles,instructions;
    uint64_t tb_crc_cycles,cb_crc_cycles,ldpc_cycles,rate_match_cycles;
    uint64_t scramble_cycles,dmrs_cycles,map_cycles;
    uint32_t cores,warps,threads,block_threads;
} cuphyVortexPdschStats_t;
cuphyStatus_t cuphyVortexGetPdschStats(cuphyPdschTxHndl_t,cuphyVortexPdschStats_t*);
const char* cuphyVortexBackendName(void);
#ifdef __cplusplus
}
#endif
