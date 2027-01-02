#include <alloca.h>
#include <stddef.h>
#include <stdint.h>
typedef uint32_t (*trial)(uint64_t,uint64_t,uint64_t,const void*,uint64_t,void*,uint64_t,void*,uint64_t);
/* Run one trial with `depth` more bytes of stack in use. */
__attribute__((noinline)) uint32_t deeper(trial f,size_t depth,uint64_t k,uint64_t n,uint64_t c,const void*x,uint64_t xl,void*t,uint64_t tl,void*o,uint64_t ol){
    volatile char*p=alloca(depth+16); p[0]=1; uint32_t r=f(k,n,c,x,xl,t,tl,o,ol); return r+(p[0]-1);
}
