#include "bfft.h"
#include <math.h>

static int check_transforms(void) {
    if (bfft_abi() != 1 || bfft_version() != 0x000400) return 1;
    double x[] = {0, 1, 0, 0}, bins[6], result[4];
    if (bfft_rfft(x, 4, bins, 6) != 1 || !(fabs(bins[3] + 1) < 1e-12)) return 2;
    if (bfft_irfft(bins, 6, result, 4) != 1 || !(fabs(result[1] - 1) < 1e-12)) return 3;
    bins[1] = 1;
    if (bfft_irfft(bins, 6, result, 4) != -3) return 4;
    if (bfft_rows(2, 0, bins, 6) != -2) return 5;
    if (bfft_rows(0, 0, NULL, 0) != -1) return 6;
    return 0;
}

int main(void) {
    if (bfft_rt_thread_enter() != 0) return 7;
    int status = check_transforms();
    bfft_rt_thread_leave();
    return status;
}
