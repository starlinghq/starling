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
#ifdef __CUDACC__
    // Stage a 16-row stripe. Read K and V in 16-byte vectors. Transpose
    // V in shared memory to avoid strided writes to every output column.
    __shared__ unsigned short value[16][132];
    unsigned tid=threadIdx.x, row=tid/16, group=tid%16;
    unsigned h=blockIdx.y;
    unsigned chunk=blockIdx.x/(p.dim/128)*16, col=blockIdx.x%(p.dim/128)*128;
    unsigned pos=p.first+chunk+row;
    unsigned addr=((pos%p.capacity)*p.kv+h)*p.dim+col+group*8;
    unsigned start=h*p.dim*p.length;
    bool valid=pos<p.position+p.rows;
    auto k=valid ? reinterpret_cast<const uint4*>(p.key)[addr/8] : make_uint4(0,0,0,0);
    auto v=valid ? reinterpret_cast<const uint4*>(p.value)[addr/8] : make_uint4(0,0,0,0);
    unsigned dst=start+gemma_index(chunk+row,col+8*group,p.dim);
    reinterpret_cast<uint4*>(p.b)[dst/8]=k;
    unsigned words[]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(unsigned j=0;j<8;j++) value[row][group*8+j]=words[j/2]>>((j%2)*16);
    __syncthreads();
    unsigned d=tid%128, first=tid/128*8;
    unsigned out[4];
    #pragma unroll
    for(unsigned j=0;j<4;j++)
        out[j]=unsigned(value[first+j*2][d])|(unsigned(value[first+j*2+1][d])<<16);
    dst=start+gemma_index(col+d,chunk+first,p.length);
    reinterpret_cast<uint4*>(p.v)[dst/8]=make_uint4(out[0],out[1],out[2],out[3]);
#else
    unsigned h=blockIdx.y;
    unsigned j=ix()/p.dim, d=ix()%p.dim;
    unsigned pos=p.first+j;
    unsigned address=(pos%p.capacity*p.kv+h)*p.dim+d;
    bool valid=pos<p.position+p.rows;
    unsigned start=h*p.dim*p.length;
    p.b[start+gemma_index(j,d,p.dim)]=valid ? p.key[address] : _Float16(0.f);
    p.v[start+gemma_index(d,j,p.length)]=valid ? p.value[address] : _Float16(0.f);
#endif
}
extern "C" __global__ void gemma_prompt_queries(GemmaPrompt p) {
    unsigned i=ix()/p.dim, d=ix()%p.dim, h=blockIdx.y;
    unsigned rows=(p.rows+63)/64*64;
    p.a[h*rows*p.dim+gemma_index(i,d,p.dim)]=_Float16(i<p.rows ? p.q[(i*16+h)*p.dim+d] : 0.f);
}
#ifdef __CUDACC__
// Cache scores and exponentials in registers. Most local windows fit
// six values per lane. Preserve the same lane assignment and reduction
// order as the general softmax below.
template<int Values>
__device__ void gemma_prompt_weights(GemmaPrompt p) {
    __shared__ float peaks[8],sums[8];
    unsigned i=blockIdx.x, tid=threadIdx.x;
    unsigned rows=(p.rows+63)/64*64;
    unsigned h=blockIdx.y;
    unsigned pos=p.position+i;
    unsigned first=(p.dim==256 && pos>=1024) ? pos-1023 : 0;
    unsigned last=gemma_limit(p.dim,p.position,i,p.image);
    const float* score=p.scores+(h*rows+i)*p.length;
    unsigned start=first-p.first;
    unsigned count=last-first;
    float peak=-__builtin_inff(),x[Values];
    #pragma unroll
    for(unsigned t=0;t<Values;t++) {
        unsigned offset=tid+t*256;
        x[t]=offset<count ? score[start+offset] : -__builtin_inff();
        peak=fmaxf(peak,x[t]);
    }
    #pragma unroll
    for(int delta=16;delta;delta>>=1) peak=fmaxf(peak,__shfl_down(peak,delta,32));
    if(tid%32==0) peaks[tid/32]=peak;
    __syncthreads();
    peak=peaks[0];
    #pragma unroll
    for(unsigned j=1;j<8;j++) peak=fmaxf(peak,peaks[j]);
    float sum=0.f;
    #pragma unroll
    for(unsigned t=0;t<Values;t++) {
        x[t]=expf(x[t]-peak);
        sum+=x[t];
    }
    float inv=1.f/gemma_norm_sum(sum,sums);
    _Float16* dest=p.weights+h*rows*p.length;
    // The local mask can start in the middle of a 256-column group.
    // Products only read the aligned interval covering the visible span.
    unsigned col=start+tid;
    for(unsigned j=tid;j<start;j+=256) dest[gemma_index(i,j,p.length)]=_Float16(0.f);
    #pragma unroll
    for(unsigned t=0;t<Values;t++,col+=256) {
        if(col<p.length) dest[gemma_index(i,col,p.length)]=_Float16(x[t]*inv);
    }
}
#endif

extern "C" __global__ void gemma_prompt_softmax(GemmaPrompt p) {
#ifdef __CUDACC__
    if (blockIdx.x<p.rows) {
        if(p.length<=1536) { gemma_prompt_weights<6>(p); return; }
        if(p.length<=4096) { gemma_prompt_weights<16>(p); return; }
    }
#endif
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
    unsigned last=gemma_limit(p.dim,p.position,i,p.image);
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
                if constexpr(!Values) {
                    if (r<p.rows) {
                        auto out=p.scores+(h*rows+r)*cols;
                        reinterpret_cast<float2*>(out)[c/2]=make_float2(acc[i][j][2*t],acc[i][j][2*t+1]);
                    }
                } else if (j==0) {
                    // Query scratch is dead after the score pass. Reuse it for
                    // the next projection's packed 16 x 32 activation tiles.
                    unsigned words[4];
                    #pragma unroll
                    for(unsigned l=0;l<4;l++)
                        words[l]=r<p.rows ? gemma_pair(acc[i][l][2*t],acc[i][l][2*t+1]) : 0u;
                    unsigned tile=(r/16*16+h)*(p.dim/32)+c/32;
                    unsigned offset=tile*64+r%16*4+lane%4;
                    reinterpret_cast<uint4*>(p.a)[offset]=make_uint4(words[0],words[1],words[2],words[3]);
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

#ifdef __CUDACC__
// On SM89 the sliding attention score matrix is expensive to spill.
// Each of 14 warps covers 80 keys for the same 16 queries. Retain the
// scores in registers until the block has both softmax statistics.
// Both halves of the following 32-row value product must see explicit
// zero weights outside their individual masks, even at the ring seam.
extern "C" __global__ void gemma_prompt_window(GemmaPrompt p) {
    constexpr int N=10,W=14;
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32,h=blockIdx.y;
    unsigned row=blockIdx.x*16;
    unsigned pos=p.position+row/32*32;
    unsigned first=(pos>=1024 ? pos-1023 : 0)-p.first;
    unsigned last=pos+32-p.first;
    // A 32-row tile spans at most 1,055 keys. Rounding both ends to
    // 16-key boundaries fits the 1,120 keys covered by this block.
    unsigned col=first/16*16+warp*N*8;
    float acc[N][4]={};
    if(col<last){
        const unsigned* a=reinterpret_cast<const unsigned*>(p.a+(h*p.rows+row)*256)+lane;
        const unsigned* b=reinterpret_cast<const unsigned*>(p.b+(h/2*p.length+col)*256)+lane;
        #pragma unroll 2
        for(unsigned k=0;k<16;k++){
            unsigned x=a[k*128],y=a[k*128+32],z=a[k*128+64],v=a[k*128+96];
            #pragma unroll
            for(unsigned j=0;j<N;j++){
                if(col+j*8<p.length) {
                    const unsigned* tile=b+(j/2)*2048+k*128+(j%2)*32;
                    gemma_mma(acc[j],x,y,z,v,tile[0],tile[64]);
                }
            }
        }
    }
    __shared__ float peaks[W][16],sums[W][16];
    // The four adjacent lanes of each MMA row reduce first, then
    // contribute a single partial maximum and sum per warp.
    float top[2]={-__builtin_inff(),-__builtin_inff()};
    #pragma unroll
    for(int t=0;t<2;t++) {
        unsigned r=row+lane/4+t*8;
        unsigned limit=p.position+r+1;
        #pragma unroll
        for(unsigned j=0;j<N;j++){
            #pragma unroll
            for(unsigned l=0;l<2;l++){
                unsigned c=p.first+col+j*8+lane%4*2+l;
                float val=c<limit && c+1024>=limit ? acc[j][t*2+l] : -__builtin_inff();
                acc[j][t*2+l]=val;
                top[t]=fmaxf(top[t],val);
            }
        }
        top[t]=fmaxf(top[t],__shfl_xor(top[t],1,32));
        top[t]=fmaxf(top[t],__shfl_xor(top[t],2,32));
        if(lane%4==0)peaks[warp][r%16]=top[t];
    }
    __syncthreads();
    #pragma unroll
    for(int t=0;t<2;t++) {
        unsigned r=lane/4+t*8;
        float sum=0.f;
        #pragma unroll
        for(unsigned j=0;j<W;j++)top[t]=fmaxf(top[t],peaks[j][r]);
        #pragma unroll
        for(unsigned j=0;j<N;j++){
            #pragma unroll
            for(unsigned l=0;l<2;l++){
                float weight=expf(acc[j][t*2+l]-top[t]);
                acc[j][t*2+l]=weight;
                sum+=weight;
            }
        }
        sum+=__shfl_xor(sum,1,32);
        sum+=__shfl_xor(sum,2,32);
        if(lane%4==0)sums[warp][r]=sum;
    }
    __syncthreads();
    unsigned end=(last+15)/16*16;
    if(col>=end)return;
    unsigned* dest=reinterpret_cast<unsigned*>(p.weights+(h*p.rows+row)*p.length)+col*8+lane;
    #pragma unroll
    for(int t=0;t<2;t++){
        float total=0.f;
        #pragma unroll
        for(int w=0;w<W;w++)total+=sums[w][lane/4+t*8];
        float inv=1.f/total;
        #pragma unroll
        for(unsigned j=0;j<N;j++){
            if(col+j*8<end)
                dest[j*64+t*32]=gemma_pair(acc[j][t*2]*inv,acc[j][t*2+1]*inv);
        }
    }
}
#endif
