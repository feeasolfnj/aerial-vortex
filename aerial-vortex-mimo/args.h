#pragma once
#include <stdint.h>
// v: F, layers, receive antennas, data symbols, Qm, auxiliary flags, ...
struct MimoArg { uint64_t p[8]; uint32_t v[16]; float f[4]; };
