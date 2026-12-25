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

typedef struct {
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel kernel;
    cl_mem data, turns, gains;
    cl_event last;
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
static int configure(Batch *p, cl_device_id device, size_t n) {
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
    p->program = clCreateProgramWithSource(p->context, 1, &source, NULL, NULL);
    char options[64];
    snprintf(options, sizeof(options), "-cl-std=CL1.2 -DN=%zu", n);
    if (!p->program || clBuildProgram(p->program, 1, &device, options, NULL, NULL)) goto fail;
    p->kernel = clCreateKernel(p->program, "transform", NULL);
    if (!p->kernel || !configure(p, device, n)) goto fail;
    p->global = p->local * rows;
    p->data = clCreateBuffer(p->context, CL_MEM_READ_WRITE, p->bytes, NULL, NULL);
    float table[4096];
    for (size_t k = 0; k < n / 2; k++) {
        double theta = -6.28318530717958647693 * k / n;
        table[2*k] = (float)cos(theta);
        table[2*k+1] = (float)sin(theta);
    }
    p->turns = clCreateBuffer(p->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              n * sizeof(float), table, NULL);
    p->gains = clCreateBuffer(p->context, CL_MEM_READ_ONLY, p->row_bytes, NULL, NULL);
    if (!p->data || !p->turns || !p->gains ||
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
    cl_int status = clSetKernelArg(p->kernel, 2, sizeof(op), &op);
    if (status) return status;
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
