// Standalone f32 C2C forward probe. Compile once per library. All intervals in ns.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(call) do { int rc = (call); if (rc) { \
    fprintf(stderr, "%s failed (%d)\n", #call, rc); exit(1); } } while (0)
static uint64_t now(void) {
    struct timespec t;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static size_t bytes;
static float *host;
#ifdef CUFFT
#include <cuda_runtime_api.h>
#include <cufft.h>
static cufftHandle plan;
static cufftComplex *data;
static cudaStream_t stream;
static cudaEvent_t start, end;
static void setup(unsigned index, int n, int rows, int profile) {
    CHECK(cudaSetDevice(index));
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaMalloc((void **)&data, bytes));
    CHECK(cufftPlan1d(&plan, n, CUFFT_C2C, rows));
    CHECK(cufftSetStream(plan, stream));
    if (profile) {
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&end));
    }
}
static void upload(void) {
    CHECK(cudaMemcpyAsync(data, host, bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaStreamSynchronize(stream));
}
static void launch(void) { CHECK(cufftExecC2C(plan, data, data, CUFFT_FORWARD)); }
static void finish(void) { CHECK(cudaStreamSynchronize(stream)); }
static void download(void) {
    CHECK(cudaMemcpyAsync(host, data, bytes, cudaMemcpyDeviceToHost, stream));
    finish();
}
static double device_time(void) {
    CHECK(cudaEventRecord(start, stream));
    launch();
    CHECK(cudaEventRecord(end, stream));
    CHECK(cudaEventSynchronize(end));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, end));
    return ms * 1e6;
}
static void cleanup(void) {
    if (start) CHECK(cudaEventDestroy(start));
    if (end) CHECK(cudaEventDestroy(end));
    CHECK(cufftDestroy(plan));
    CHECK(cudaFree(data));
    CHECK(cudaStreamDestroy(stream));
}
#else
#include "../../gpu/opencl.c"
static Batch *batch;
static cl_event measured;
#ifdef VKFFT
// VkFFT 1.3.4 submits one OpenCL kernel on the measured shapes. Request
// its event only on the separate profiling run. Reject multi-kernel cases.
static int capture;
static cl_int dispatch(cl_command_queue q, cl_kernel k, cl_uint dims, const size_t *offset,
                       const size_t *global, const size_t *local, cl_uint count,
                       const cl_event *wait, cl_event *event) {
    if (capture && (event || measured)) exit(2);
    return clEnqueueNDRangeKernel(q, k, dims, offset, global, local, count, wait,
                                  capture ? &measured : event);
}
#define clEnqueueNDRangeKernel dispatch
#define VKFFT_BACKEND 3
#include <vkFFT.h>
#undef clEnqueueNDRangeKernel
static VkFFTApplication app;
static VkFFTLaunchParams params;
static cl_device_id device;
static uint64_t buffer_bytes;
#endif

static void setup(unsigned index, int n, int rows, int profile) {
    cl_command_queue_properties flags = profile ? CL_QUEUE_PROFILING_ENABLE : 0;
#ifdef VKFFT
    device = device_at(index);
    batch = calloc(1, sizeof(*batch));
    if (!batch || !device) exit(1);
    batch->bytes = buffer_bytes = bytes;
    cl_int err;
    batch->context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK(err);
    batch->queue = clCreateCommandQueue(batch->context, device, flags, &err);
    CHECK(err);
    batch->data = clCreateBuffer(batch->context, CL_MEM_READ_WRITE, bytes, NULL, &err);
    CHECK(err);
    VkFFTConfiguration cfg = {0};
    cfg.FFTdim = 1;
    cfg.size[0] = n;
    cfg.numberBatches = rows;
    cfg.device = &device;
    cfg.context = &batch->context;
    cfg.buffer = &batch->data;
    cfg.bufferSize = &buffer_bytes;
    cfg.makeForwardPlanOnly = 1;
    CHECK(initializeVkFFT(&app, cfg));
    params.commandQueue = &batch->queue;
#else
    batch = create(device_at(index), n, rows, flags);
    if (!batch) exit(1);
#endif
}
static void upload(void) { CHECK(blood_fft_upload((uintptr_t)batch, host, bytes/sizeof(float))); }
static void download(void) { CHECK(blood_fft_download((uintptr_t)batch, host, bytes/sizeof(float))); }
static void launch(void) {
#ifdef VKFFT
    CHECK(VkFFTAppend(&app, -1, &params));
#else
    CHECK(blood_fft_enqueue((uintptr_t)batch, 0));
#endif
}
static void finish(void) {
#ifdef VKFFT
    CHECK(clFinish(batch->queue));
#else
    CHECK(blood_fft_finish((uintptr_t)batch));
#endif
}
static double device_time(void) {
#ifdef VKFFT
    capture = 1;
    launch();
    capture = 0;
#else
    launch();
    measured = batch->last;
    batch->last = NULL;
#endif
    CHECK(clWaitForEvents(1, &measured));
    cl_ulong begin, end;
    CHECK(clGetEventProfilingInfo(measured, CL_PROFILING_COMMAND_START, sizeof(begin), &begin, NULL));
    CHECK(clGetEventProfilingInfo(measured, CL_PROFILING_COMMAND_END, sizeof(end), &end, NULL));
    CHECK(clReleaseEvent(measured));
    measured = NULL;
    if (end <= begin) exit(3);
    return (double)(end - begin);
}
static void cleanup(void) {
#ifdef VKFFT
    deleteVkFFT(&app);
#endif
    destroy(batch);
}
#endif

int main(int argc, char **argv) {
    if (argc != 5) return 1;
    int index = atoi(argv[1]), n = atoi(argv[2]), rows = atoi(argv[3]), profile = atoi(argv[4]);
    if (index < 0 || n < 2 || n > 4096 || (n & (n - 1)) || rows < 1 || rows > 4096) return 1;
    bytes = 2 * sizeof(float) * n * rows;
    float *input = calloc(1, bytes);
    host = malloc(bytes);
    if (!input || !host) return 1;
    for (int j = 0; j < rows; j++) input[2*(j*n + (j+1)%n)] = 1.0f;
    uint64_t t = now();
    setup(index, n, rows, profile);
    uint64_t planning = now() - t;
    for (int i = -5; i < 31; i++) {
        memcpy(host, input, bytes);
        if (profile) {
            upload();
            double ns = device_time();
            if (i >= 0) printf("%.0f\n", ns);
        } else {
            uint64_t a = now();
            upload();
            uint64_t b = now();
            launch();
            uint64_t c = now();
            finish();
            uint64_t d = now();
            download();
            uint64_t e = now();
            if (i >= 0) printf("%llu %llu %llu %llu %llu %llu %llu\n",
                (unsigned long long)planning, (unsigned long long)(b-a), (unsigned long long)(c-b),
                (unsigned long long)(d-c), (unsigned long long)(d-b), (unsigned long long)(e-d),
                (unsigned long long)(e-a));
        }
    }
    if (profile) download();
    for (int j = 0; j < rows; j++) for (int k = 0; k < n; k++) {
        double angle = -6.283185307179586 * ((j+1)%n) * k / n;
        float *v = host + 2*(j*n+k);
        if (!(hypot(v[0]-cos(angle), v[1]-sin(angle)) < 1e-5)) return 4;
    }
    cleanup();
    free(host);
    free(input);
    return 0;
}
