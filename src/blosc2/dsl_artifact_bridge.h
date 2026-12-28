/* Copyright (c) 2026, Blosc Development Team <blosc@blosc.org>
 * SPDX-License-Identifier: BSD-3-Clause
 * Menudet manifest and prepared-kernel bindings. */
#ifndef B2_DSL_ARTIFACT_BRIDGE_H
#define B2_DSL_ARTIFACT_BRIDGE_H
#include "miniexpr.h"
#include "miniexpr_kernel.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Formula discovery uses the same typed contract as formula execution. Never
 * wrap a formula in a different language merely to ask for its string width. */
static int b2_formula_describe(const char *source, const me_input_spec *inputs,
    size_t ninputs, me_dtype *dtype, size_t *width) {
    me_signature signature = ME_SIGNATURE_INITIALIZER;
    signature.inputs = inputs;
    signature.ninputs = ninputs;
    me_kernel *kernel = NULL;
    int rc = me_prepare_formula(source, &signature, NULL, &kernel, NULL);
    if (rc == ME_SUCCESS) {
        me_kernel_info info = ME_KERNEL_INFO_INITIALIZER;
        rc = me_describe(kernel, &info);
        if (rc == ME_SUCCESS) {
            *dtype = info.output_dtype;
            *width = info.output_itemsize;
        }
    }
    me_kernel_free(kernel);
    return rc;
}

typedef struct {
    const char *name;
    me_dtype dtype;
    const void *data;
    size_t nitems;
} b2_artifact_input;
typedef struct {
    int native_status;
    int line;
    int column;
    char message[256];
} b2_artifact_error;

typedef struct {
    const char *name;
    me_dtype dtype;
    size_t itemsize;
    const void *data;
    size_t capacity;
} b2_artifact_buffer;
typedef struct {
    size_t struct_size;
    unsigned int version;
    size_t nitems;
    size_t output_capacity;
    const uint8_t *valid_mask;
    size_t valid_mask_capacity;
    int ndim;
    const int64_t *logical_shape;
    const int64_t *block_origin;
    const int64_t *block_extent;
} b2_artifact_descriptor;
typedef struct { unsigned flags; unsigned supported; } b2_artifact_fp_status;

typedef struct {
    me_kernel *kernel;
    bool borrowed_kernel;
    char *source;
    char **input_names;
    size_t ninputs;
    me_kernel_info info;
    me_input_spec inputs[ME_MAX_VARS];
} b2_core_kernel_handle;

static char *b2_core_strdup(const char *s) {
    if (!s) {
        return NULL;
    }
    size_t len = strlen(s);
    char *copy = (char *)malloc(len + 1);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, s, len + 1);
    return copy;
}

static int b2_core_status_to_artifact_rc(me_status st, int is_prepare) {
    switch (st) {
    case ME_SUCCESS:
        return 0;
    case ME_ERR_OOM:
        return -6;
    case ME_ERR_UNSUPPORTED:
        return -2;
    case ME_ERR_INVALID_ARG:
    case ME_ERR_SIGNATURE:
        return -4;
    case ME_ERR_SOURCE:
        return -3;
    case ME_ERR_EVAL:
        return -5;
    default:
        return is_prepare ? -3 : -5;
    }
}

static void b2_core_set_error(b2_artifact_error *error, const me_error *src,
                              const char *fallback, int native_status) {
    if (!error) {
        return;
    }
    memset(error, 0, sizeof(*error));
    if (src) {
        error->native_status = (int)src->status;
        error->line = src->line;
        error->column = src->column;
        snprintf(error->message, sizeof(error->message), "%s", src->message);
    } else {
        error->native_status = native_status;
        if (fallback) {
            snprintf(error->message, sizeof(error->message), "%s", fallback);
        }
    }
}

static const me_kernel *b2_core_kernel_unwrap(const void *handle) {
    return handle ? ((const b2_core_kernel_handle *)handle)->kernel : NULL;
}

static void b2_core_kernel_free(void *handle) {
    b2_core_kernel_handle *h = (b2_core_kernel_handle *)handle;
    if (!h) {
        return;
    }
    if (h->kernel && !h->borrowed_kernel) {
        me_kernel_free(h->kernel);
    }
    free(h->source);
    if (h->input_names) {
        for (size_t i = 0; i < h->ninputs; i++) {
            free(h->input_names[i]);
        }
        free(h->input_names);
    }
    free(h);
}

/* Execution-only adapter over an already-prepared typed map. The Python
 * wrapper pins the native plan; this adapter owns its names, never the kernel.
 * Runtime inputs are ordinal in MiniExpr, so host aliases need not match the
 * internal lowering's generated parameter names. */
static inline int b2_core_kernel_borrow(const me_kernel *kernel, const char *const *names,
    size_t ninputs, void **out, b2_artifact_error *error) {
    *out = NULL;
    size_t count = 0;
    if (!kernel || ninputs > ME_MAX_VARS || (ninputs && !names) ||
        me_describe_input_count(kernel, &count) != ME_SUCCESS || count != ninputs) {
        b2_core_set_error(error, NULL, "invalid borrowed map signature", ME_ERR_SIGNATURE);
        return -4;
    }
    b2_core_kernel_handle *h = calloc(1, sizeof(*h));
    if (!h) return -6;
    h->kernel = (me_kernel *)kernel;
    h->borrowed_kernel = true;
    h->info = (me_kernel_info)ME_KERNEL_INFO_INITIALIZER;
    if (me_describe(kernel, &h->info) != ME_SUCCESS) {
        b2_core_kernel_free(h);
        return -4;
    }
    h->ninputs = ninputs;
    h->source = b2_core_strdup("");
    h->input_names = ninputs ? calloc(ninputs, sizeof(*h->input_names)) : NULL;
    if (!h->source || (ninputs && !h->input_names)) {
        b2_core_kernel_free(h);
        return -6;
    }
    for (size_t i = 0; i < ninputs; i++) {
        if (!names[i] || me_describe_input(kernel, i, &h->inputs[i]) != ME_SUCCESS) {
            b2_core_kernel_free(h);
            return -4;
        }
        h->input_names[i] = b2_core_strdup(names[i]);
        if (!h->input_names[i]) {
            b2_core_kernel_free(h);
            return -6;
        }
    }
    *out = h;
    return 0;
}

static int b2_core_kernel_prepare(const char *version, const char *display_source,
    const char *compile_source, const me_signature *signature, int jit_mode,
    unsigned forbidden_features, const me_jit_options *jit_options,
    int inherit_environment, void **out, b2_artifact_error *error) {
    if (!out) {
        b2_core_set_error(error, NULL, "invalid output handle", ME_ERR_INVALID_ARG);
        return -4;
    }
    *out = NULL;
    if (!version || !display_source || !signature) {
        b2_core_set_error(error, NULL, "missing version, source, or signature", ME_ERR_INVALID_ARG);
        return -4;
    }
    me_execution_policy exec_pref;
    switch (jit_mode) {
    case 0:
    case 2:
        exec_pref = ME_EXEC_INTERPRET;
        break;
    case 1:
        exec_pref = ME_EXEC_PREFER_JIT;
        break;
    case 3:
        exec_pref = ME_EXEC_AUTO;
        break;
    default:
        b2_core_set_error(error, NULL, "invalid host JIT mode", ME_ERR_INVALID_ARG);
        return -4;
    }
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = exec_pref;
    opts.inherit_environment = inherit_environment ? true : false;
    opts.menudet_forbidden_features = forbidden_features;
    opts.jit_options = jit_options;

    me_kernel *kernel = NULL;
    me_error err;
    memset(&err, 0, sizeof(err));
    me_status st = me_prepare_menudet(
        version, compile_source ? compile_source : display_source,
        signature, &opts, &kernel, &err);
    if (st != ME_SUCCESS) {
        b2_core_set_error(error, &err, NULL, (int)st);
        return b2_core_status_to_artifact_rc(st, 1);
    }

    b2_core_kernel_handle *h = (b2_core_kernel_handle *)calloc(1, sizeof(*h));
    if (!h) {
        me_kernel_free(kernel);
        b2_core_set_error(error, NULL, "out of memory allocating kernel handle", ME_ERR_OOM);
        return -6;
    }
    h->kernel = kernel;
    h->info = (me_kernel_info)ME_KERNEL_INFO_INITIALIZER;
    st = me_describe(kernel, &h->info);
    if (st == ME_SUCCESS) {
        st = me_describe_input_count(kernel, &h->ninputs);
    }
    if (st != ME_SUCCESS || h->ninputs > ME_MAX_VARS || h->ninputs != signature->ninputs) {
        b2_core_kernel_free(h);
        b2_core_set_error(error, NULL, "cannot describe prepared kernel inputs", (int)st);
        return b2_core_status_to_artifact_rc(st == ME_SUCCESS ? ME_ERR_SIGNATURE : st, 1);
    }
    h->source = b2_core_strdup(display_source);
    if (!h->source) {
        b2_core_kernel_free(h);
        b2_core_set_error(error, NULL, "out of memory duplicating kernel metadata", ME_ERR_OOM);
        return -6;
    }
    if (h->ninputs > 0) {
        h->input_names = (char **)calloc(h->ninputs, sizeof(char *));
        if (!h->input_names) {
            b2_core_kernel_free(h);
            b2_core_set_error(error, NULL, "out of memory allocating input names", ME_ERR_OOM);
            return -6;
        }
        for (size_t i = 0; i < h->ninputs; i++) {
            st = me_describe_input(kernel, i, &h->inputs[i]);
            if (st != ME_SUCCESS) {
                b2_core_kernel_free(h);
                b2_core_set_error(error, NULL, "cannot describe input slot", (int)st);
                return b2_core_status_to_artifact_rc(st, 1);
            }
            const char *nm = signature->inputs[i].name;
            if (!nm) {
                b2_core_kernel_free(h);
                b2_core_set_error(error, NULL, "missing input slot name", ME_ERR_SIGNATURE);
                return -4;
            }
            h->input_names[i] = b2_core_strdup(nm);
            if (!h->input_names[i]) {
                b2_core_kernel_free(h);
                b2_core_set_error(error, NULL, "out of memory allocating input name", ME_ERR_OOM);
                return -6;
            }
        }
    }
    *out = h;
    return 0;
}

static const char *b2_core_kernel_source(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? h->source : NULL;
}

static const char *b2_core_kernel_entry(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? me_kernel_entry_point(h->kernel) : NULL;
}

static int b2_core_kernel_ninputs(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? (int)h->ninputs : 0;
}

static const char *b2_core_kernel_name(const void *handle, int index) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    if (!h || index < 0 || (size_t)index >= h->ninputs) {
        return NULL;
    }
    return h->input_names[index];
}

static me_dtype b2_core_kernel_dtype(const void *handle, int index) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    if (!h || index < 0 || (size_t)index >= h->ninputs) {
        return ME_AUTO;
    }
    return h->inputs[index].dtype;
}

static me_dtype b2_core_kernel_output(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? h->info.output_dtype : ME_AUTO;
}

static me_dtype b2_core_kernel_inferred(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? me_kernel_inferred_dtype(h->kernel) : ME_AUTO;
}

static size_t b2_core_kernel_width(const void *handle, int index) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    if (!h) {
        return 0;
    }
    if (index < 0) {
        return h->info.output_itemsize;
    }
    if ((size_t)index >= h->ninputs) {
        return 0;
    }
    return h->inputs[index].itemsize;
}

static int b2_core_kernel_cardinality(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    if (!h) {
        return 0;
    }
    return h->info.cardinality == ME_BLOCK_SCALAR ? 1 : 0;
}

static int b2_core_kernel_rank(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? h->info.context_ndim : 0;
}

static int b2_core_kernel_jit(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return (h && me_kernel_has_jit(h->kernel)) ? 1 : 0;
}

static int b2_core_kernel_partitionable(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    if (!h) {
        return -1;
    }
    return me_kernel_is_partitionable(h->kernel) ? 1 : 0;
}

static const char *b2_core_kernel_version(const void *handle) {
    return handle ? ME_MENUDET_DSL_VERSION : "unsupported";
}

static const char *b2_core_kernel_execution_kind(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? me_kernel_execution_kind(h->kernel) : "unknown";
}

static const char *b2_core_kernel_math(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? me_kernel_math_backend(h->kernel) : "unknown";
}

static const char *b2_core_kernel_math_ulp(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? me_kernel_sleef_accuracy(h->kernel) : "";
}

static const char *b2_core_kernel_fp(const void *handle) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    return h ? me_kernel_fp_mode(h->kernel) : "unknown";
}

static int b2_core_kernel_eval_status(const void *handle, const b2_artifact_buffer *inputs, int ninputs,
    void *output, const b2_artifact_descriptor *descriptor, unsigned mask,
    b2_artifact_fp_status *status, b2_artifact_error *error) {
    if (status) {
        status->flags = 0;
        status->supported = 0;
    }
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    if (!h || !descriptor || ninputs < 0 || (size_t)ninputs != h->ninputs || (!inputs && ninputs > 0)) {
        b2_core_set_error(error, NULL, "invalid kernel evaluation binding", ME_ERR_SIGNATURE);
        return -4;
    }
    me_buffer ordered[ME_MAX_VARS];
    unsigned char seen[ME_MAX_VARS];
    memset(seen, 0, sizeof(seen));
    for (int k = 0; k < ninputs; k++) {
        const char *name = inputs[k].name;
        if (!name) {
            b2_core_set_error(error, NULL, "missing input binding name", ME_ERR_SIGNATURE);
            return -4;
        }
        int matched = -1;
        for (size_t slot = 0; slot < h->ninputs; slot++) {
            if (!strcmp(name, h->input_names[slot])) {
                matched = (int)slot;
                break;
            }
        }
        if (matched < 0 || seen[matched]) {
            b2_core_set_error(error, NULL, "unknown or duplicate input binding", ME_ERR_SIGNATURE);
            return -4;
        }
        if (inputs[k].dtype != h->inputs[matched].dtype ||
            inputs[k].itemsize != h->inputs[matched].itemsize) {
            b2_core_set_error(error, NULL, "input dtype or itemsize disagrees with signature", ME_ERR_SIGNATURE);
            return -4;
        }
        seen[matched] = 1;
        ordered[matched] = (me_buffer){inputs[k].data, inputs[k].capacity};
    }

    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = descriptor->nitems;
    blk.valid_mask = descriptor->valid_mask;
    blk.valid_mask_capacity = descriptor->valid_mask_capacity;
    blk.ndim = descriptor->ndim;
    blk.logical_shape = descriptor->logical_shape;
    blk.origin = descriptor->block_origin;
    blk.extent = descriptor->block_extent;

    me_fp_status me_fp = {0, false};
    me_run_options run_opts = ME_RUN_OPTIONS_INITIALIZER;
    run_opts.raise_mask = mask;
    run_opts.fp_status = status ? &me_fp : NULL;

    me_error err;
    memset(&err, 0, sizeof(err));
    me_status st = me_eval_block(h->kernel, ordered, h->ninputs,
        (me_mut_buffer){output, descriptor->output_capacity}, &blk, &run_opts, &err);
    if (status) {
        status->flags = me_fp.flags;
        status->supported = me_fp.supported ? 1u : 0u;
    }
    if (st != ME_SUCCESS) {
        b2_core_set_error(error, &err, NULL, (int)st);
        return b2_core_status_to_artifact_rc(st, 0);
    }
    return 0;
}

static int b2_core_kernel_eval(const void *handle, const b2_artifact_input *inputs, int ninputs,
    void *output, size_t count, b2_artifact_error *error) {
    const b2_core_kernel_handle *h = (const b2_core_kernel_handle *)handle;
    if (!h || ninputs < 0 || (size_t)ninputs != h->ninputs || (!inputs && ninputs > 0)) {
        b2_core_set_error(error, NULL, "invalid kernel evaluation binding", ME_ERR_SIGNATURE);
        return -4;
    }
    me_buffer ordered[ME_MAX_VARS];
    unsigned char seen[ME_MAX_VARS];
    memset(seen, 0, sizeof(seen));
    for (int k = 0; k < ninputs; k++) {
        const char *name = inputs[k].name;
        if (!name) {
            b2_core_set_error(error, NULL, "missing input binding name", ME_ERR_SIGNATURE);
            return -4;
        }
        int matched = -1;
        for (size_t slot = 0; slot < h->ninputs; slot++) {
            if (!strcmp(name, h->input_names[slot])) {
                matched = (int)slot;
                break;
            }
        }
        if (matched < 0 || seen[matched]) {
            b2_core_set_error(error, NULL, "unknown or duplicate input binding", ME_ERR_SIGNATURE);
            return -4;
        }
        if (inputs[k].dtype != h->inputs[matched].dtype || inputs[k].nitems != count) {
            b2_core_set_error(error, NULL, "input dtype or item count disagrees with signature", ME_ERR_SIGNATURE);
            return -4;
        }
        size_t itemsize = h->inputs[matched].itemsize;
        if (!itemsize || count > SIZE_MAX / itemsize) {
            b2_core_set_error(error, NULL, "input buffer capacity overflow", ME_ERR_SIGNATURE);
            return -4;
        }
        seen[matched] = 1;
        ordered[matched] = (me_buffer){inputs[k].data, count * itemsize};
    }
    size_t out_width = h->info.output_itemsize;
    size_t out_count = (h->info.cardinality == ME_BLOCK_SCALAR && count == 0) ? 1 : count;
    if (!out_width || out_count > SIZE_MAX / out_width) {
        b2_core_set_error(error, NULL, "output buffer capacity overflow", ME_ERR_SIGNATURE);
        return -4;
    }
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = count;
    me_error err;
    memset(&err, 0, sizeof(err));
    me_status st = me_eval_block(h->kernel, ordered, h->ninputs,
        (me_mut_buffer){output, out_count * out_width}, &blk, NULL, &err);
    if (st != ME_SUCCESS) {
        b2_core_set_error(error, &err, NULL, (int)st);
        return b2_core_status_to_artifact_rc(st, 0);
    }
    return 0;
}
#endif
