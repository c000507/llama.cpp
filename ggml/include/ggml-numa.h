#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// backend API
//

// Registers a backend that creates a ggml_backend_device for each NUMA node.
// Returns NULL if NUMA is not available or only one node is present.
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_numa_reg(void);

#ifdef __cplusplus
}
#endif
