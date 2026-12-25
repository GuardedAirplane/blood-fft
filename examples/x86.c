// Compile the selector itself for baseline x86-64 with GCC.
// Print the best supported BLOOD_CPU suffix before loading the application.
#include <stdio.h>

int main(void) {
    const char *cpu = "generic";
    if (__builtin_cpu_supports("x86-64-v3"))
        cpu = __builtin_cpu_supports("x86-64-v4") ? "x86-64-v4" : "x86-64-v3";
    return puts(cpu) < 0;
}
