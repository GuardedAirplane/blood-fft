// The spin and hand-off half of fft.team. Blood owns the threads, the region
// that joins them and all parking. This file owns only the shared words, so it
// never creates a thread, sleeps or touches transform data.
//
// One phase:
//   1. The leader stores the job, then releases it through `gate`.
//   2. The job has one part per lane. Each part is claimed exactly once: by its
//      own thread, or by one that has finished and finds it not yet started.
//   3. The leader returns only after every part has finished, so the job, which
//      lives in the leader's stack frame, outlives all its readers.
//
// Blood ends the process when a callback from C traps, in libraries too, so a
// claimed part always finishes as far as this file is concerned.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE  // sched_getcpu and thread affinity
#endif
#include <stdint.h>

#define BUSY 0u
#define DONE 1u
#define STOPPED 0u
#define IDLE 1u

typedef void (*part_fn)(uint64_t request, void *context);

#if defined(__wasm__) || defined(_WIN32)
// No threads in WebAssembly, and no port to Windows threads yet. A refused
// team has one lane, so every transform runs on its caller.
uint64_t blood_fft_team_open(uint64_t lanes) { (void)lanes; return 0; }
void blood_fft_team_close(uint64_t handle) { (void)handle; }
void blood_fft_team_stop(uint64_t handle) { (void)handle; }
uint32_t blood_fft_team_serve(uint64_t handle, uint64_t lane, uint64_t spin) {
    (void)handle; (void)lane; (void)spin;
    return STOPPED;
}
uint32_t blood_fft_team_lead(uint64_t handle, uint64_t lanes, part_fn part, void *context) {
    (void)handle; (void)lanes; (void)part; (void)context;
    return BUSY;
}
#else
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LINE 128        // Two lines on x86 (adjacent prefetch), one on Apple arm64.
#define MAX_LANES 64u   // The gate holds phase * GATE + lanes.
#define GATE 256u
#define STOP UINT64_MAX
#define POLL 64u        // Pauses between looks at the clock.
#define PATIENCE 64u    // Phases that make way for late workers. See lead.
// Added to a lane number to ask for a wake-up. See split in gang.blood.
#define WAKE (UINT64_C(1) << 32)

typedef struct {
    // 2 * phase once its part is claimed, 2 * phase + 1 once finished.
    _Alignas(LINE) _Atomic uint64_t state;
    // One more than the core this lane was last seen on, or zero.
    _Alignas(LINE) _Atomic uint32_t core;
    _Atomic uint32_t asleep;
} lane_t;

typedef struct {
    _Alignas(LINE) _Atomic uint64_t gate;
    part_fn part;
    void *context;
    _Alignas(LINE) _Atomic uint32_t busy;
    uint32_t patience;
    pthread_t owner;
    uint32_t count;
    _Alignas(LINE) _Atomic uint32_t present;
    lane_t lane[];
} team_t;

static team_t *team_of(uint64_t handle) { return (team_t *)(uintptr_t)handle; }

// Only builtins: Blood rejects inline assembly in the C sources of an
// installed package.
#ifndef __has_builtin
#define __has_builtin(name) 0
#endif
static inline void relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif __has_builtin(__builtin_arm_isb)
    __builtin_arm_isb(15);
#endif
}

static uint64_t clock_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

// Workers that should be running but are not: just started, just woken or
// changing cores. One that parked for want of work is not missing.
static int missing(team_t *t) {
    return atomic_load_explicit(&t->present, memory_order_relaxed) + 1 < t->count;
}

#ifdef __linux__
static void sighted(lane_t *lane) {
    int cpu = sched_getcpu();
    if (cpu < 0) return;
    uint32_t core = (uint32_t)cpu + 1;
    if (atomic_load_explicit(&lane->core, memory_order_relaxed) != core)
        atomic_store_explicit(&lane->core, core, memory_order_relaxed);
}

// Linux often wakes a thread on its waker's core. Two spinning threads there
// would take turns for milliseconds, so the later lane asks for a core that no
// other lane is on. Its own affinity is narrowed only to make the move and
// restored at once: nothing stays pinned.
static void spread(team_t *t, uint64_t index) {
    lane_t *mine = &t->lane[index];
    sighted(mine);
    uint32_t here = atomic_load_explicit(&mine->core, memory_order_relaxed);
    if (!here) return;
    uint64_t k = 0;
    while (k < index && atomic_load_explicit(&t->lane[k].core, memory_order_relaxed) != here) k++;
    if (k == index) return;
    cpu_set_t all, rest;
    if (sched_getaffinity(0, sizeof all, &all)) return;
    rest = all;
    for (k = 0; k < t->count; k++) {
        uint32_t core = atomic_load_explicit(&t->lane[k].core, memory_order_relaxed);
        if (core && core <= CPU_SETSIZE) CPU_CLR(core - 1, &rest);
    }
    if (!CPU_COUNT(&rest)) return;
    // It may queue behind a lane that moved there first. Count as missing
    // until it runs again, so that lane makes way.
    atomic_fetch_sub_explicit(&t->present, 1, memory_order_relaxed);
    if (!sched_setaffinity(0, sizeof rest, &rest)) sched_setaffinity(0, sizeof all, &all);
    atomic_fetch_add_explicit(&t->present, 1, memory_order_relaxed);
    sighted(mine);
}
#else
static void sighted(lane_t *lane) { (void)lane; }
static void spread(team_t *t, uint64_t index) { (void)t; (void)index; }
#endif

uint64_t blood_fft_team_open(uint64_t lanes) {
    if (lanes < 2 || lanes > MAX_LANES) return 0;
    void *memory;
    size_t size = sizeof(team_t) + lanes * sizeof(lane_t);
    if (posix_memalign(&memory, LINE, size)) return 0;
    memset(memory, 0, size);
    team_t *t = memory;
    t->owner = pthread_self();
    t->count = (uint32_t)lanes;
    t->patience = PATIENCE;
    sighted(&t->lane[0]);
    return (uint64_t)(uintptr_t)memory;
}

// Blood calls this after joining every worker.
void blood_fft_team_close(uint64_t handle) { free(team_of(handle)); }

void blood_fft_team_stop(uint64_t handle) {
    atomic_store_explicit(&team_of(handle)->gate, STOP, memory_order_release);
}

// Exactly one thread wins a part in each phase. When a phase is complete all
// its parts are taken, so a thread that looks late loses and never reads a job
// whose stack frame has gone. The gate already ordered the job, so the claim
// itself can be relaxed.
static int claim(lane_t *lane, uint64_t phase) {
    uint64_t old = atomic_load_explicit(&lane->state, memory_order_relaxed);
    return old < 2 * phase &&
           atomic_compare_exchange_strong_explicit(&lane->state, &old, 2 * phase,
                                                   memory_order_relaxed, memory_order_relaxed);
}

// Run this lane's part, then any that a late thread has not started. That
// thread may be parked, waiting for a core, or never have been given one.
static void work(team_t *t, uint64_t index, uint64_t phase, uint64_t lanes) {
    for (uint64_t n = 0; n < lanes; n++) {
        uint64_t k = index + n < lanes ? index + n : index + n - lanes;
        if (!claim(&t->lane[k], phase)) continue;
        t->part(k, t->context);
        // Pairs with the acquire in lead: publishes this part's output.
        atomic_store_explicit(&t->lane[k].state, 2 * phase + 1, memory_order_release);
    }
}

static uint32_t leave(team_t *t, uint64_t index, uint32_t why) {
    atomic_store_explicit(&t->lane[index].core, 0, memory_order_relaxed);
    return why;
}

// Work on every phase that has this many lanes. Returns IDLE after `spin`
// nanoseconds without a new phase, when the caller should park until woken.
uint32_t blood_fft_team_serve(uint64_t handle, uint64_t index, uint64_t spin) {
    team_t *t = team_of(handle);
    // The pool runs a fork on its producer if it cannot start a thread.
    // Leave those lanes to the leader instead of waiting for ourselves.
    if (pthread_equal(t->owner, pthread_self())) return STOPPED;
    atomic_fetch_add_explicit(&t->present, 1, memory_order_relaxed);
    spread(t, index);
    lane_t *mine = &t->lane[index];
    uint64_t seen = 0, since = 0;
    for (uint32_t n = 1;; n++) {
        // Pairs with the release in lead: the job and the results of every
        // earlier phase are visible once this phase is.
        uint64_t gate = atomic_load_explicit(&t->gate, memory_order_acquire);
        if (gate == STOP) return leave(t, index, STOPPED);
        if (gate != seen) {
            seen = gate;
            if (index < gate % GATE) work(t, index, gate / GATE, gate % GATE);
            since = 0;
            n = 0;
            continue;
        }
        relax();
        if (n % POLL) continue;
        spread(t, index);
        // A late teammate may be queued on this core. This thread is idle.
        if (missing(t)) sched_yield();
        uint64_t now = clock_ns();
        if (!since) since = now;
        if (now - since < spin) continue;
        // Announce the sleep, then look again. The leader publishes, then
        // looks for sleepers. Both sides are sequentially consistent, so at
        // least one of them sees the other.
        atomic_store_explicit(&mine->asleep, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&t->gate, memory_order_seq_cst) == gate) return leave(t, index, IDLE);
        // If the leader saw it first, a wake-up is on its way: go and take it.
        if (!atomic_exchange_explicit(&mine->asleep, 0, memory_order_relaxed)) return leave(t, index, IDLE);
        since = 0;
    }
}

// Run parts 0..lanes on this thread and up to lanes - 1 workers. BUSY means
// another phase is open, from a second caller or an enclosing part, or the
// team has stopped. Nothing has run then.
uint32_t blood_fft_team_lead(uint64_t handle, uint64_t lanes, part_fn part, void *context) {
    team_t *t = team_of(handle);
    if (atomic_load_explicit(&t->busy, memory_order_relaxed) ||
        atomic_exchange_explicit(&t->busy, 1, memory_order_acquire)) return BUSY;
    uint64_t gate = atomic_load_explicit(&t->gate, memory_order_relaxed);
    if (gate == STOP) {
        atomic_store_explicit(&t->busy, 0, memory_order_release);
        return BUSY;
    }
    uint64_t phase = gate / GATE + 1;
    sighted(&t->lane[0]);
    t->part = part;
    t->context = context;
    atomic_store_explicit(&t->gate, phase * GATE + lanes, memory_order_seq_cst);
    for (uint64_t k = 1; k < lanes; k++)
        if (atomic_load_explicit(&t->lane[k].asleep, memory_order_seq_cst) &&
            atomic_exchange_explicit(&t->lane[k].asleep, 0, memory_order_relaxed)) {
            t->patience = PATIENCE;
            // Missing until it enters serve again.
            atomic_fetch_sub_explicit(&t->present, 1, memory_order_relaxed);
            part(WAKE + k, context);
        }
    // A worker that was just woken may be queued on this core. Let it run for
    // long enough to move away, but not forever: it may never get a thread.
    if (t->patience && missing(t)) {
        t->patience--;
        sched_yield();
    }
    work(t, 0, phase, lanes);
    // Every lane, this one too: a worker may have taken part 0 meanwhile.
    for (uint64_t k = 0; k < lanes; k++)
        for (uint32_t n = 1; atomic_load_explicit(&t->lane[k].state, memory_order_acquire) != 2 * phase + 1; n++) {
            relax();
            // Whoever holds the part may be queued on this core.
            if (n % (16 * POLL) == 0) sched_yield();
        }
    atomic_store_explicit(&t->busy, 0, memory_order_release);
    return DONE;
}
#endif
