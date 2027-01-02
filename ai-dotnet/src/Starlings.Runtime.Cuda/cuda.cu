// NVRTC prelude. No host toolkit headers. Keep the 16-bit layout and
// round-to-nearest-even conversions at the same points as the HIP kernels.
struct alignas(2) _Float16 {
    unsigned short bits;
    _Float16() = default;
    __device__ _Float16(float f) { asm("cvt.rn.f16.f32 %0,%1;" : "=h"(bits) : "f"(f)); }
    __device__ operator float() const {
        float f;
        asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(bits));
        return f;
    }
};
static_assert(sizeof(_Float16) == 2);

template<typename T, int N>
struct alignas(sizeof(T)*N) VectorPack {
    T values[N];
    __device__ T& operator[](int i) { return values[i]; }
    __device__ const T& operator[](int i) const { return values[i]; }
};

__device__ inline float reinterpret_bits(unsigned v) { return __uint_as_float(v); }
__device__ inline unsigned reinterpret_bits(float v) { return __float_as_uint(v); }
#define __builtin_bit_cast(T, value) reinterpret_bits(value)
#define __builtin_inff() __int_as_float(0x7f800000)
#define __builtin_isfinite(x) isfinite(x)
#define __builtin_nontemporal_load(p) (*(p))
#define __builtin_ctz(m) (__ffs(m)-1)
#define __builtin_ctzll(m) (__ffsll(m)-1)
#define __builtin_popcount(m) __popc(m)
#define __builtin_popcountll(m) __popcll(m)
#define __shfl(v,i,n) __shfl_sync(__activemask(),v,i,n)
#define __shfl_down(v,i,n) __shfl_down_sync(__activemask(),v,i,n)
#define __shfl_xor(v,i,n) __shfl_xor_sync(__activemask(),v,i,n)
#define __ballot(p) __ballot_sync(__activemask(),p)
