// Prompt attention uses two tiled products, Q K^T then softmax(scores) V.
// Transpose only the visible history. The reference path uses a separate
// float cache and never dispatches these binary16 matrix kernels.
struct GemmaPrompt {
    float *q;
    _Float16 *key, *value;
    float *output, *scores;
    _Float16 *a, *b, *v, *weights;
    unsigned rows, position, capacity, dim, kv, first, length, image;
};
static_assert(sizeof(GemmaPrompt)==104);

// The hardware primitives use different per-lane arrangements inside
// a 16x16 tile. Leading dimensions and head grouping are common.
__device__ inline unsigned gemma_index(unsigned row,unsigned col,unsigned width) {
    unsigned base=(row/16*width+(col/16)*16)*16;
#ifdef __CUDACC__
    return base+(col%16)/8*128+row%16*8+col%8;
#else
    return base+row%16*16+col%16;
#endif
}
extern "C" __global__ void gemma_prompt_cache(GemmaPrompt p) {
    unsigned h=blockIdx.y;
    unsigned j=ix()/p.dim, d=ix()%p.dim;
    unsigned pos=p.first+j;
    unsigned address=(pos%p.capacity*p.kv+h)*p.dim+d;
    bool valid=pos<p.position+p.rows;
    unsigned start=h*p.dim*p.length;
    p.b[start+gemma_index(j,d,p.dim)]=valid ? p.key[address] : _Float16(0.f);
    p.v[start+gemma_index(d,j,p.length)]=valid ? p.value[address] : _Float16(0.f);
}
extern "C" __global__ void gemma_prompt_queries(GemmaPrompt p) {
    unsigned i=ix()/p.dim, d=ix()%p.dim, h=blockIdx.y;
    unsigned rows=(p.rows+63)/64*64;
    p.a[h*rows*p.dim+gemma_index(i,d,p.dim)]=_Float16(i<p.rows ? p.q[(i*16+h)*p.dim+d] : 0.f);
}
extern "C" __global__ void gemma_prompt_softmax(GemmaPrompt p) {
    __shared__ float peaks[8], sums[8];
    unsigned h=blockIdx.y,i=blockIdx.x,tid=threadIdx.x;
    unsigned rows=(p.rows+63)/64*64;
    if(i>=p.rows) {
        for(unsigned j=tid;j<p.length;j+=256) p.weights[h*rows*p.length+gemma_index(i,j,p.length)]=_Float16(0.f);
        return;
    }
    const float* score=p.scores+(h*rows+i)*p.length;
    unsigned pos=p.position+i;
    unsigned first=(p.dim==256 && pos>=1024) ? pos-1023 : 0;
    unsigned last=(p.dim==256 && p.image) ? p.position+p.rows : pos+1;
    float peak=-__builtin_inff();
    for(unsigned j=first-p.first+tid;j<last-p.first;j+=256) peak=fmaxf(peak,score[j]);
    #pragma unroll
    for(int delta=16;delta;delta>>=1) peak=fmaxf(peak,__shfl_down(peak,delta,32));
    if(tid%32==0) peaks[tid/32]=peak;
    __syncthreads();
    peak=peaks[0];
    #pragma unroll
    for(unsigned j=1;j<8;j++) peak=fmaxf(peak,peaks[j]);
    float sum=0.f;
    for(unsigned j=first-p.first+tid;j<last-p.first;j+=256) sum+=expf(score[j]-peak);
    float inv=1.f/block_sum(sum,sums);
    for(unsigned j=tid;j<p.length;j+=256) {
        float v=(j+p.first>=first && j+p.first<last) ? expf(score[j]-peak)*inv : 0.f;
        p.weights[h*rows*p.length+gemma_index(i,j,p.length)]=_Float16(v);
    }
}

template<bool Values>
__device__ inline void gemma_product(GemmaPrompt p) {
    unsigned lane=threadIdx.x%32, warp=threadIdx.x/32, h=blockIdx.z;
    unsigned rows=(p.rows+63)/64*64;
    unsigned row=blockIdx.y*64+warp/2*32,col=blockIdx.x*64+warp%2*32;
    if (row>=p.rows) return;
    // Whole warps outside this tile's causal or sliding span do no work.
    // The softmax pass still applies the exact mask for each query row.
    unsigned lo=p.position+row;
    unsigned hi=p.position+((p.dim==256 && p.image) || row+32>p.rows ? p.rows : row+32);
    unsigned first=(p.dim==256 && lo>=1024 ? lo-1023 : 0)-p.first;
    unsigned last=hi-p.first;
    if (!Values && (col+32<=first || col>=last)) return;
    unsigned width=Values ? p.length : p.dim;
    unsigned begin=Values ? first/16*16 : 0;
    unsigned end=Values ? (last+15)/16*16 : width;
    unsigned cols=Values ? p.dim : p.length;
    const _Float16* x=(Values ? p.weights : p.a)+(h*rows+row)*width;
    const _Float16* y=(Values ? p.v : p.b)+((h/(16/p.kv))*cols+col)*width;
#ifdef __CUDACC__
    float acc[2][4][4]={};
    for(unsigned k=begin;k<end;k+=16) {
        unsigned a[2][4], b[4][2];
        #pragma unroll
        for(unsigned i=0;i<2;i++) {
            const unsigned* tile=reinterpret_cast<const unsigned*>(x+i*16*width+k*16)+lane;
            #pragma unroll
            for(unsigned t=0;t<4;t++) a[i][t]=tile[32*t];
        }
        #pragma unroll
        for(unsigned j=0;j<4;j++) {
            const unsigned* tile=reinterpret_cast<const unsigned*>(y+(j/2)*16*width+k*16)+lane+(j%2)*32;
            b[j][0]=tile[0]; b[j][1]=tile[64];
        }
        #pragma unroll
        for(unsigned i=0;i<2;i++) {
            #pragma unroll
            for(unsigned j=0;j<4;j++)
                gemma_mma(acc[i][j],a[i][0],a[i][1],a[i][2],a[i][3],b[j][0],b[j][1]);
        }
    }
    #pragma unroll
    for(unsigned i=0;i<2;i++) {
        #pragma unroll
        for(unsigned j=0;j<4;j++) {
            #pragma unroll
            for(unsigned t=0;t<2;t++) {
                unsigned r=row+16*i+lane/4+t*8,c=col+j*8+lane%4*2;
                if(r<p.rows) {
                    float* out=Values ? p.output+(r*16+h)*p.dim : p.scores+(h*rows+r)*cols;
                    reinterpret_cast<float2*>(out)[c/2]=make_float2(acc[i][j][2*t],acc[i][j][2*t+1]);
                }
            }
        }
    }
#else
    Acc8 acc[2][2]={};
    for(unsigned k=begin;k<end;k+=16) {
        Frag16 a[2],b[2];
        #pragma unroll
        for(unsigned i=0;i<2;i++) {
            a[i]=reinterpret_cast<const Frag16*>(x+i*16*width+k*16)[lane%16];
            b[i]=reinterpret_cast<const Frag16*>(y+i*16*width+k*16)[lane%16];
        }
        #pragma unroll
        for(unsigned i=0;i<2;i++) {
            #pragma unroll
            for(unsigned j=0;j<2;j++)
                acc[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i],b[j],acc[i][j]);
        }
    }
    #pragma unroll
    for(unsigned i=0;i<2;i++) {
        #pragma unroll
        for(unsigned j=0;j<2;j++) {
            #pragma unroll
            for(unsigned t=0;t<8;t++) {
                unsigned r=row+16*i+lane/16+t*2,c=col+j*16+lane%16;
                if(r<p.rows) {
                    float* out=Values ? p.output+(r*16+h)*p.dim : p.scores+(h*rows+r)*cols;
                    out[c]=acc[i][j][t];
                }
            }
        }
    }
#endif
}
extern "C" __global__ void gemma_prompt_scores(GemmaPrompt p) { gemma_product<false>(p); }
extern "C" __global__ void gemma_prompt_values(GemmaPrompt p) { gemma_product<true>(p); }
