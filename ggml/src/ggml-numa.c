#include "ggml-numa.h"
#include "ggml-backend-impl.h"
#include "ggml.h"

#ifdef GGML_USE_NUMA

#include <numa.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UNUSED(x) (void)(x)

//
// Backend buffer
//

static void ggml_backend_numa_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    numa_free(buffer->context, buffer->size);
}

static void * ggml_backend_numa_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static void ggml_backend_numa_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor->buffer == buffer);
    GGML_ASSERT(tensor->data != NULL);
    memset((char *)tensor->data + offset, value, size);
}

static void ggml_backend_numa_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor->buffer == buffer);
    GGML_ASSERT(tensor->data != NULL);
    memcpy((char *)tensor->data + offset, data, size);
}

static void ggml_backend_numa_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor->buffer == buffer);
    GGML_ASSERT(tensor->data != NULL);
    memcpy(data, (const char *)tensor->data + offset, size);
}

static void ggml_backend_numa_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static struct ggml_backend_buffer_i numa_buffer_i = {
    .free_buffer   = ggml_backend_numa_buffer_free_buffer,
    .get_base      = ggml_backend_numa_buffer_get_base,
    .init_tensor   = NULL, // use default
    .memset_tensor = ggml_backend_numa_buffer_memset_tensor,
    .set_tensor    = ggml_backend_numa_buffer_set_tensor,
    .get_tensor    = ggml_backend_numa_buffer_get_tensor,
    .cpy_tensor    = NULL, // use default copy
    .clear         = ggml_backend_numa_buffer_clear,
    .reset         = NULL,
};

//
// Backend buffer type
//

struct ggml_backend_numa_buffer_type_context {
    int node;
};

static const char * ggml_backend_numa_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    struct ggml_backend_numa_buffer_type_context * ctx = (struct ggml_backend_numa_buffer_type_context *)buft->context;
    static char name[32];
    snprintf(name, sizeof(name), "NUMA node %d", ctx->node);
    return name;
}

static ggml_backend_buffer_t ggml_backend_numa_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    struct ggml_backend_numa_buffer_type_context * buft_ctx = (struct ggml_backend_numa_buffer_type_context *)buft->context;

    void * data = numa_alloc_onnode(size, buft_ctx->node);
    if (!data) {
        fprintf(stderr, "failed to allocate memory on NUMA node %d\n", buft_ctx->node);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, numa_buffer_i, data, size);
}

static size_t ggml_backend_numa_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    UNUSED(buft);
    return GGML_MEM_ALIGN;
}

static bool ggml_backend_numa_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    UNUSED(buft);
    return true;
}

static struct ggml_backend_buffer_type_i numa_buffer_type_i = {
    .get_name       = ggml_backend_numa_buffer_type_get_name,
    .alloc_buffer   = ggml_backend_numa_buffer_type_alloc_buffer,
    .get_alignment  = ggml_backend_numa_buffer_type_get_alignment,
    .get_max_size   = NULL, // use default
    .get_alloc_size = NULL, // use default
    .is_host        = ggml_backend_numa_buffer_type_is_host,
};

//
// Backend device
//

struct ggml_backend_numa_device_context {
    int node;
    ggml_backend_buffer_type_t buft;
};

static const char * ggml_backend_numa_device_get_name(ggml_backend_dev_t dev) {
    struct ggml_backend_numa_device_context * ctx = (struct ggml_backend_numa_device_context *)dev->context;
    static char name[32];
    snprintf(name, sizeof(name), "CPU %d", ctx->node);
    return name;
}

static void ggml_backend_numa_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    struct ggml_backend_numa_device_context * ctx = (struct ggml_backend_numa_device_context *)dev->context;
    long long node_free;
    long long node_size = numa_node_size(ctx->node, &node_free);
    if (node_size == -1) {
        *free = 0;
        *total = 0;
        return;
    }
    *free = (size_t)node_free;
    *total = (size_t)node_size;
}

static enum ggml_backend_dev_type ggml_backend_numa_device_get_type(ggml_backend_dev_t dev) {
    UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_CPU;
}

static ggml_backend_buffer_type_t ggml_backend_numa_device_get_buffer_type(ggml_backend_dev_t dev) {
    struct ggml_backend_numa_device_context * ctx = (struct ggml_backend_numa_device_context *)dev->context;
    return ctx->buft;
}

static bool ggml_backend_numa_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    // NUMA devices are CPU devices, so they support all CPU ops.
    UNUSED(dev);
    UNUSED(op);
    return true;
}

static struct ggml_backend_device_i numa_device_i = {
    .get_name           = ggml_backend_numa_device_get_name,
    .get_description    = NULL, // use default
    .get_memory         = ggml_backend_numa_device_get_memory,
    .get_type           = ggml_backend_numa_device_get_type,
    .get_props          = NULL, // use default
    .init_backend       = NULL, // use default CPU backend
    .get_buffer_type    = ggml_backend_numa_device_get_buffer_type,
    .get_host_buffer_type = NULL, // no special host buffer
    .buffer_from_host_ptr = NULL,
    .supports_op        = ggml_backend_numa_device_supports_op,
    .supports_buft      = NULL, // use default
    .offload_op         = NULL, // use default
    .event_new          = NULL,
    .event_free         = NULL,
    .event_synchronize  = NULL,
};

//
// Backend registry
//

struct ggml_backend_numa_reg_context {
    ggml_backend_dev_t * devices;
    int n_nodes;
};

static const char * ggml_backend_numa_reg_get_name(ggml_backend_reg_t reg) {
    UNUSED(reg);
    return "NUMA";
}

static size_t ggml_backend_numa_reg_get_device_count(ggml_backend_reg_t reg) {
    struct ggml_backend_numa_reg_context * ctx = (struct ggml_backend_numa_reg_context *)reg->context;
    return ctx->n_nodes;
}

static ggml_backend_dev_t ggml_backend_numa_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    struct ggml_backend_numa_reg_context * ctx = (struct ggml_backend_numa_reg_context *)reg->context;
    GGML_ASSERT(index < (size_t)ctx->n_nodes);
    return ctx->devices[index];
}

static struct ggml_backend_reg_i numa_reg_i = {
    .get_name           = ggml_backend_numa_reg_get_name,
    .get_device_count   = ggml_backend_numa_reg_get_device_count,
    .get_device         = ggml_backend_numa_reg_get_device,
    .get_proc_address   = NULL,
};

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_numa_reg(void) {
    if (numa_available() == -1) {
        return NULL;
    }

    int n_nodes = numa_max_node() + 1;
    if (n_nodes <= 1) {
        return NULL; // No NUMA or only one node, no need for this backend
    }

    struct ggml_backend_numa_reg_context * ctx = malloc(sizeof(struct ggml_backend_numa_reg_context));
    ctx->n_nodes = n_nodes;
    ctx->devices = malloc(sizeof(ggml_backend_dev_t) * n_nodes);

    ggml_backend_reg_t reg = malloc(sizeof(struct ggml_backend_reg));
    reg->api_version = GGML_BACKEND_API_VERSION;
    reg->iface = numa_reg_i;
    reg->context = ctx;

    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_backend_numa_device_context * dev_ctx = malloc(sizeof(struct ggml_backend_numa_device_context));
        dev_ctx->node = i;

        struct ggml_backend_numa_buffer_type_context * buft_ctx = malloc(sizeof(struct ggml_backend_numa_buffer_type_context));
        buft_ctx->node = i;

        ggml_backend_dev_t dev = malloc(sizeof(struct ggml_backend_device));
        dev->iface = numa_device_i;
        dev->context = dev_ctx;
        dev->reg = reg;

        ggml_backend_buffer_type_t buft = malloc(sizeof(struct ggml_backend_buffer_type));
        buft->iface = numa_buffer_type_i;
        buft->context = buft_ctx;
        buft->device = dev;

        dev_ctx->buft = buft;
        ctx->devices[i] = dev;
    }

    return reg;
}

#endif // GGML_USE_NUMA
