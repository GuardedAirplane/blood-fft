// Optional OpenCL 1.2 backend. Handles never escape the linear Blood owner.
#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// One work group per row. Binary reversal lets each radix-4 pass combine
// two radix-2 passes without an intermediate barrier. The inverse uses
// conjugation at the input and conjugation + normalization at the output.
#define PROGRAM(...) #__VA_ARGS__
static const char *source = PROGRAM(
    float2 mul(float2 a, float2 b) {
        return a.x * b + a.y * (float2)(-b.y, b.x);
    }
    kernel void transform(global float2 *data, global const float2 *turn, uint op, global const float2 *gains) {
        uint inverse = op == 1;
        local float2 x[N];
        uint lane = get_local_id(0), step = get_local_size(0);
        data += get_group_id(0) * N;
        // Read contiguous quarters. Fuse the first two stages with reversal.
        for (uint i = lane; i < N/4; i += step) {
            uint rev = 0;
            for (uint bit = 1; bit < N/4; bit *= 2)
                rev = 2 * rev + ((i & bit) != 0);
            float2 sign = (float2)(1.0f, inverse ? -1.0f : 1.0f);
            float2 a = data[i] * sign, b = data[i+N/2] * sign;
            float2 c = data[i+N/4] * sign, d = data[i+3*N/4] * sign;
            float2 v = (float2)(c.y - d.y, d.x - c.x);
            x[4*rev] = (a + b) + (c + d);
            x[4*rev+1] = (a - b) + v;
            x[4*rev+2] = (a + b) - (c + d);
            x[4*rev+3] = (a - b) - v;
        }
        if (N == 2) {
            x[0] = data[0]; x[1] = data[1];
            if (inverse) { x[0].y = -x[0].y; x[1].y = -x[1].y; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint h = N == 2 ? 1 : 4;
        for (; 4 * h <= N; h *= 4) {
            for (uint i = lane; i < N/4; i += step) {
                uint k = i % h, j = (i - k) * 4 + k, t = k * (N / (4*h));
                float2 w = turn[t], w2 = turn[2*t];
                float2 a = x[j], b = mul(x[j+h], w2);
                float2 c = x[j+2*h], d = mul(x[j+3*h], w2);
                float2 u = mul(c + d, w), v = mul(c - d, (float2)(w.y, -w.x));
                x[j] = (a + b) + u;
                x[j+h] = (a - b) + v;
                x[j+2*h] = (a + b) - u;
                x[j+3*h] = (a - b) - v;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (h < N) {
            for (uint i = lane; i < N/2; i += step) {
                float2 a = x[i], b = mul(x[i+N/2], turn[i]);
                x[i] = a + b;
                x[i+N/2] = a - b;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint i = lane; i < N; i += step)
            data[i] = op == 2 ? mul(x[i], gains[i]) :
                      inverse ? x[i] * (float2)(1.0f/N, -1.0f/N) : x[i];
    }
);

// Radix-16 Stockham passes for devices that can assign 16 points per lane.
// The first radix consumes the remaining one to four bits. A pass
// reads sixteen contiguous streams and writes the next digit in natural order.
static const char *stockham = PROGRAM(
    float2 mul(float2 a, float2 b) {
        return a.x * b + a.y * (float2)(-b.y, b.x);
    }
    float2 rotate_i(float2 a) { return (float2)(a.y, -a.x); }
    void four(float2 *x, uint s) {
        float2 a = x[0], b = x[s], c = x[2*s], d = x[3*s];
        float2 q = rotate_i(b - d);
        x[0] = (a + c) + (b + d);
        x[s] = (a - c) + q;
        x[2*s] = (a + c) - (b + d);
        x[3*s] = (a - c) - q;
    }
    void eight(float2 *x, uint s) {
        four(x, 2*s);
        four(x + s, 2*s);
        float2 a = x[0], b = x[2*s], c = x[4*s], d = x[6*s];
        float2 e = x[s], f = (x[3*s] + rotate_i(x[3*s])) * 0.7071067811865475f;
        float2 g = rotate_i(x[5*s]), h = (rotate_i(x[7*s]) - x[7*s]) * 0.7071067811865475f;
        x[0] = a + e; x[s] = b + f; x[2*s] = c + g; x[3*s] = d + h;
        x[4*s] = a - e; x[5*s] = b - f; x[6*s] = c - g; x[7*s] = d - h;
    }

    // Two four-point passes leave the two base-four digits transposed.
    void sixteen(float2 *x) {
        four(x, 4); four(x+1, 4); four(x+2, 4); four(x+3, 4);
        float2 w1 = (float2)(0.923879533f, -0.382683432f);
        float2 w3 = (float2)(0.382683432f, -0.923879533f);
        x[5] = mul(x[5], w1);
        x[6] = (x[6] + rotate_i(x[6])) * 0.707106781f;
        x[7] = mul(x[7], w3);
        x[9] = (x[9] + rotate_i(x[9])) * 0.707106781f;
        x[10] = rotate_i(x[10]);
        x[11] = (rotate_i(x[11]) - x[11]) * 0.707106781f;
        x[13] = mul(x[13], w3);
        x[14] = (rotate_i(x[14]) - x[14]) * 0.707106781f;
        x[15] = -mul(x[15], w1);
        four(x, 1); four(x+4, 1); four(x+8, 1); four(x+12, 1);
    }
    uint slot(uint j) { return 4*(j & 3) + j/4; }
    // Spread neighboring 16-point strips over different memory banks.
    uint swizzle(uint i) { return i ^ (i >> 4); }
    __attribute__((reqd_work_group_size(N/16, 1, 1)))
    kernel void transform(global float2 *data, global const float2 * restrict turn, uint op, global const float2 * restrict gains) {
        local float2 x[N];
        uint lane = get_local_id(0);
        data += get_group_id(0) * N;
        float2 sign = (float2)(1.0f, op == 1 ? -1.0f : 1.0f);
        float2 v[16];
        for (uint b = 0; b < 16/FIRST; b++) {
            uint i = lane + b*(N/16);
            for (uint j = 0; j < FIRST; j++) v[j] = data[i + j*(N/FIRST)] * sign;
            if (FIRST == 16) sixteen(v);
            if (FIRST == 8) eight(v, 1);
            if (FIRST == 4) four(v, 1);
            if (FIRST == 2) {
                float2 a = v[0], b1 = v[1];
                v[0] = a + b1; v[1] = a - b1;
            }
            for (uint j = 0; j < FIRST; j++) x[swizzle(i*FIRST+j)] = v[FIRST == 16 ? slot(j) : j];
        }
        for (uint h = FIRST; h < N; h *= 16) {
            uint k = lane & (h - 1);
            // j = 4r + c. Form the powers from two host-rounded roots.
            uint base = 2 * ((h - FIRST) / 15);
            float2 u = turn[base + k], w = turn[base + h + k];
            float2 c[4] = {(float2)(1,0), u, mul(u,u), mul(mul(u,u),u)};
            float2 r[4] = {(float2)(1,0), w, mul(w,w), mul(mul(w,w),w)};
            barrier(CLK_LOCAL_MEM_FENCE);
            v[0] = x[swizzle(lane)];
            for (uint j = 1; j < 16; j++)
                v[j] = mul(x[swizzle(lane + j*(N/16))], mul(c[j%4], r[j/4]));
            sixteen(v);
            if (h < N/16) {
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint j = 0; j < 16; j++) x[swizzle(16*(lane-k) + k + j*h)] = v[slot(j)];
            }
        }
        for (uint j = 0; j < 16; j++) {
            uint i = lane + j*(N/16);
            data[i] = op == 2 ? mul(v[slot(j)], gains[i]) :
                      op == 1 ? v[slot(j)] * (float2)(1.0f/N, -1.0f/N) : v[slot(j)];
        }
    }
);

typedef struct {
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel kernel;
    cl_mem data, turns, gains;
    cl_event last;
    cl_uint operation;
    size_t bytes, row_bytes, global, local;
} Batch;

static cl_device_id device_at(uint32_t index) {
    cl_platform_id platforms[32];
    cl_uint count;
    if (clGetPlatformIDs(32, platforms, &count)) return NULL;
    for (cl_uint i = 0; i < count && i < 32; i++) {
        cl_device_id devices[32];
        cl_uint num;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 32, devices, &num)) continue;
        if (index < num) return index < 32 ? devices[index] : NULL;
        index -= num;
    }
    return NULL;
}

static cl_int complete(Batch *p) {
    if (!p->last) return CL_SUCCESS;
    cl_int status = clWaitForEvents(1, &p->last);
    clReleaseEvent(p->last);
    p->last = NULL;
    return status;
}

static void destroy(Batch *p) {
    complete(p);
    if (p->queue) clFinish(p->queue);
    if (p->kernel) clReleaseKernel(p->kernel);
    if (p->program) clReleaseProgram(p->program);
    if (p->turns) clReleaseMemObject(p->turns);
    if (p->gains) clReleaseMemObject(p->gains);
    if (p->data) clReleaseMemObject(p->data);
    if (p->queue) clReleaseCommandQueue(p->queue);
    if (p->context) clReleaseContext(p->context);
    free(p);
}

// A legal kernel work-group size can exceed the limit on its first axis.
// Implementation-private local memory counts in addition to our row.
static int configure(Batch *p, cl_device_id device, size_t n, int fast) {
    cl_ulong capacity, required, max_alloc;
    cl_uint bits, dims;
    size_t limit;
    if (clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, NULL) ||
        clGetDeviceInfo(device, CL_DEVICE_ADDRESS_BITS, sizeof(bits), &bits, NULL) ||
        p->bytes > max_alloc || (bits == 32 && p->bytes > UINT32_MAX) ||
        clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(capacity), &capacity, NULL) ||
        clGetKernelWorkGroupInfo(p->kernel, device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(required), &required, NULL) ||
        p->row_bytes > capacity || required > capacity ||
        clGetKernelWorkGroupInfo(p->kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(limit), &limit, NULL) ||
        clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(dims), &dims, NULL) || !dims)
        return 0;
    size_t *sizes = calloc(dims, sizeof(*sizes));
    if (!sizes) return 0;
    cl_int status = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, dims * sizeof(*sizes), sizes, NULL);
    if (sizes[0] < limit) limit = sizes[0];
    free(sizes);
    if (status || !limit) return 0;
    if (fast) {
        p->local = n / 16;
        return p->local <= limit;
    }
    p->local = n == 2 ? 1 : n / 4;
    while (p->local > 256 || p->local > limit) p->local /= 2;
    return 1;
}

static Batch *create(cl_device_id device, size_t n, size_t rows, cl_command_queue_properties flags) {
    if (!device || n < 2 || n > 4096 || (n & (n-1)) || !rows ||
        rows > SIZE_MAX / (n * sizeof(cl_float2))) return NULL;
    Batch *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->row_bytes = n * sizeof(cl_float2);
    p->bytes = rows * p->row_bytes;
    p->context = clCreateContext(NULL, 1, &device, NULL, NULL, NULL);
    if (!p->context) goto fail;
    p->queue = clCreateCommandQueue(p->context, device, flags, NULL);
    if (!p->queue) goto fail;
    size_t first = n;
    while (first > 16) first /= 16;
    int fast = n >= 256;
    for (;;) {
        char options[64];
        snprintf(options, sizeof(options), "-cl-std=CL1.2 -DN=%zu -DFIRST=%zu", n, first);
        const char *code = fast ? stockham : source;
        p->program = clCreateProgramWithSource(p->context, 1, &code, NULL, NULL);
        if (p->program && !clBuildProgram(p->program, 1, &device, options, NULL, NULL)) {
            p->kernel = clCreateKernel(p->program, "transform", NULL);
            if (p->kernel && configure(p, device, n, fast)) break;
        }
        if (!fast) goto fail;
        if (p->kernel) clReleaseKernel(p->kernel);
        if (p->program) clReleaseProgram(p->program);
        p->kernel = NULL;
        p->program = NULL;
        fast = 0;
    }
    p->global = p->local * rows;
    p->data = clCreateBuffer(p->context, CL_MEM_READ_WRITE, p->bytes, NULL, NULL);
    float table[4096];
    size_t count = 0;
    // In the Stockham path, sum of prior spans is (h - first) / 15.
    // Store just W and W^4, computed independently in double precision.
    for (size_t h = fast ? first : n/2; h < n; h *= 16) {
        for (size_t j = 1; j <= (fast ? 4u : 1u); j *= 4) {
            for (size_t k = 0; k < h; k++) {
                double theta = -6.28318530717958647693 * (j*k) / (fast ? 16*h : n);
                table[count++] = (float)cos(theta);
                table[count++] = (float)sin(theta);
            }
        }
    }
    p->turns = clCreateBuffer(p->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              count * sizeof(float), table, NULL);
    p->gains = clCreateBuffer(p->context, CL_MEM_READ_ONLY, p->row_bytes, NULL, NULL);
    if (!p->data || !p->turns || !p->gains ||
        clSetKernelArg(p->kernel, 2, sizeof(p->operation), &p->operation) ||
        clSetKernelArg(p->kernel, 3, sizeof(p->gains), &p->gains) ||
        clSetKernelArg(p->kernel, 0, sizeof(p->data), &p->data) ||
        clSetKernelArg(p->kernel, 1, sizeof(p->turns), &p->turns)) goto fail;
    return p;
fail:
    destroy(p);
    return NULL;
}

uint64_t blood_fft_open(uint64_t n, uint64_t rows, uint32_t index) {
    return (uintptr_t)create(device_at(index), n, rows, 0);
}

int32_t blood_fft_upload(uint64_t handle, const float *data, size_t count) {
    Batch *p = (Batch *)(uintptr_t)handle;
    if (count != p->bytes / sizeof(float) || complete(p)) return -1;
    return clEnqueueWriteBuffer(p->queue, p->data, CL_TRUE, 0, p->bytes, data, 0, NULL, NULL);
}

int32_t blood_fft_filter(uint64_t handle, const float *data, size_t count) {
    Batch *p = (Batch *)(uintptr_t)handle;
    if (count != p->row_bytes / sizeof(float) || complete(p)) return -1;
    return clEnqueueWriteBuffer(p->queue, p->gains, CL_TRUE, 0, p->row_bytes, data, 0, NULL, NULL);
}

int32_t blood_fft_download(uint64_t handle, float *data, size_t count) {
    Batch *p = (Batch *)(uintptr_t)handle;
    if (count != p->bytes / sizeof(float) || complete(p)) return -1;
    return clEnqueueReadBuffer(p->queue, p->data, CL_TRUE, 0, p->bytes, data, 0, NULL, NULL);
}

// Operation 0 = forward, 1 = normalized inverse, 2 = forward times gains.
int32_t blood_fft_enqueue(uint64_t handle, uint32_t op) {
    Batch *p = (Batch *)(uintptr_t)handle;
    cl_int status;
    if (p->operation != op) {
        status = clSetKernelArg(p->kernel, 2, sizeof(op), &op);
        if (status) return status;
        p->operation = op;
    }
    cl_event event;
    status = clEnqueueNDRangeKernel(p->queue, p->kernel, 1, NULL, &p->global, &p->local,
                                    p->last != NULL, p->last ? &p->last : NULL, &event);
    if (!status) {
        if (p->last) clReleaseEvent(p->last);
        p->last = event;
    }
    return status;
}

int32_t blood_fft_finish(uint64_t handle) { return complete((Batch *)(uintptr_t)handle); }
void blood_fft_close(uint64_t handle) { destroy((Batch *)(uintptr_t)handle); }
