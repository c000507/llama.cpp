#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-numa.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

int main(void) {
    fprintf(stderr, "Testing NUMA backend\n");

    ggml_backend_reg_t numa_reg = ggml_backend_numa_reg();

    if (numa_reg == NULL) {
        fprintf(stderr, "NUMA not available or only one node, skipping test.\n");
        return 0;
    }

    size_t dev_count = ggml_backend_reg_dev_count(numa_reg);
    fprintf(stderr, "Found %zu NUMA nodes\n", dev_count);

    assert(dev_count > 1);

    for (size_t i = 0; i < dev_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(numa_reg, i);
        const char * name = ggml_backend_dev_name(dev);
        size_t free_mem = 0;
        size_t total_mem = 0;
        ggml_backend_dev_memory(dev, &free_mem, &total_mem);

        fprintf(stderr, "Device %zu: %s, free: %zu MB, total: %zu MB\n", i, name, free_mem / (1024 * 1024), total_mem / (1024 * 1024));
        std::string expected_name = "CPU " + std::to_string(i);
        assert(std::string(name) == expected_name);

        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        assert(buft != NULL);

        const size_t buffer_size = 1024;
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, buffer_size);
        assert(buffer != NULL);

        void * base = ggml_backend_buffer_get_base(buffer);
        assert(base != NULL);

        // A simple check to see if we can write to the buffer
        ((char *)base)[0] = (char)i;
        assert(((char *)base)[0] == (char)i);

        ggml_backend_buffer_free(buffer);
    }

    fprintf(stderr, "NUMA backend test passed.\n");

    return 0;
}
