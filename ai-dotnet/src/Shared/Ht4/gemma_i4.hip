// Group-32 checkpoint layout -> [output/16, input/32, 16, 4 words].
// Grouping by output tiles makes a row of weights contiguous for a wave.
// Within a word the high half stores the second element of each half2 pair.
extern "C" __global__ void gemma_pack(GemmaStep p) {
    unsigned src=ix(), groups=p.width/32;
    unsigned row=src/groups, k=src%groups;
    unsigned dst=((row/16)*groups+k)*16+row%16;
    auto input=reinterpret_cast<const uint4*>(p.a)[src];
    unsigned v[]={input.x,input.y,input.z,input.w};
    unsigned w[4]={};
    #pragma unroll
    for (unsigned j=0;j<4;j++) {
        #pragma unroll
        for (unsigned i=0;i<4;i++) {
#ifdef __CUDACC__
            unsigned pair=v[i]>>(8*j);
#else
            unsigned pair=v[j]>>(8*i);
#endif
            w[j]|=((pair&15)|((pair&240)<<12))<<(4*i);
        }
    }
    reinterpret_cast<uint4*>(p.b)[dst]=make_uint4(w[0],w[1],w[2],w[3]);
    reinterpret_cast<unsigned short*>(p.d)[dst]=reinterpret_cast<unsigned short*>(p.c)[src];
}

#ifdef __CUDACC__
__device__ inline unsigned gemma_weight(unsigned bits,unsigned scale) {
    // At 1024 the spacing between successive binary16 numbers is one.
    unsigned pair=(bits&0x000f000fu)|0x64006400u;
    asm("sub.f16x2 %0,%0,%1;" : "+r"(pair) : "r"(0x64086408u));
    asm("mul.f16x2 %0,%0,%1;" : "+r"(pair) : "r"(scale));
    return pair;
}
#endif

// Half a wave processes 16 distinct outputs for one scale group. All
// activation values and accumulators stay in float. Independent dot
// products hide the latency of unpacking the next set of nibbles.
template<int Rows> __device__ void gemma_i4(GemmaStep p) {
    __shared__ float totals[Rows][128];
    unsigned tid=threadIdx.x, n=tid%16, first=blockIdx.y*Rows;
    unsigned groups=p.width/32, offset=blockIdx.x*groups*16;
    float sum[Rows]={};
    for (unsigned k=tid/16;k<groups;k+=16) {
        unsigned idx=offset+k*16+n;
        auto v=reinterpret_cast<const uint4*>(p.b)[idx];
        unsigned words[]={v.x,v.y,v.z,v.w};
        float scale=load_value<2>(p.c,idx);
        float dot[Rows][4]={};
        #pragma unroll
        for (unsigned i=0;i<4;i++) {
            #pragma unroll
            for(int r=0;r<Rows;r++) {
                unsigned row=first+r<p.rows ? first+r : first;
                auto input=reinterpret_cast<const float4*>(p.a+row*p.width+32*k);
                auto a=input[2*i],b=input[2*i+1];
                float vals[]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
                #pragma unroll
                for (unsigned j=0;j<4;j++) {
#ifdef __CUDACC__
                    unsigned bits=gemma_weight(words[j]>>(4*i),0x3c003c00u);
                    _Float16 lo,hi;
                    lo.bits=bits; hi.bits=bits>>16;
                    float x=lo, y=hi;
#else
                    unsigned pair=words[i]>>(4*j);
                    float x=float(int(pair&15)-8), y=float(int((pair>>16)&15)-8);
#endif
                    dot[r][j]=fmaf(x,vals[j*2],dot[r][j]);
                    dot[r][j]=fmaf(y,vals[j*2+1],dot[r][j]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<Rows;r++)
            sum[r]=fmaf(scale,(dot[r][0]+dot[r][1])+(dot[r][2]+dot[r][3]),sum[r]);
    }
    #pragma unroll
    for(int r=0;r<Rows;r++) {
        float total=sum[r]+__shfl_xor(sum[r],16,32);
        if(tid%32<16) totals[r][tid/32*16+n]=total;
    }
    __syncthreads();
    if (tid<16) {
        #pragma unroll
        for(int r=0;r<Rows;r++) {
            float result=0.f;
            #pragma unroll
            for(unsigned i=0;i<8;i++) result+=totals[r][tid+i*16];
            if (first+r<p.rows) p.d[(first+r)*p.outputs+blockIdx.x*16+n]=result;
        }
    }
}
extern "C" __global__ void gemma_q4(GemmaStep p) { gemma_i4<1>(p); }
extern "C" __global__ void gemma_q4_four(GemmaStep p) { gemma_i4<4>(p); }
extern "C" __global__ void gemma_q4_batch(GemmaStep p) { gemma_i4<2>(p); }

#ifdef __CUDACC__
// MMA m16n8k16 wants adjacent pairs with a stride of 8 along K.
// Each lane holds a 2x2 submatrix from both 8-row halves of the tile.
__device__ inline unsigned gemma_pair(float lo,float hi) {
    unsigned pair;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(hi),"f"(lo));
    return pair;
}
__device__ inline void gemma_mma(float (&d)[4],unsigned a,unsigned b,unsigned c,unsigned e,
                                 unsigned f,unsigned g) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a),"r"(b),"r"(c),"r"(e),"r"(f),"r"(g));
}
#endif

// Pack once per activation matrix, including zero padding on the last tile.
extern "C" __global__ void gemma_pack_x(GemmaStep p) {
#ifdef __CUDACC__
    // Transpose 16x128 in shared memory. Coalesce both the incoming
    // activation rows and the outgoing matrix-instruction fragments.
    __shared__ unsigned tile[16][68];
    unsigned tid=threadIdx.x, m=tid/16, k=tid%16;
    unsigned row=blockIdx.y*16+m;
    unsigned start=blockIdx.x*128;
    const float* x=p.a+(row<p.rows ? row*p.width : 0)+start;
    #pragma unroll
    for(unsigned t=0;t<4;t++) {
        unsigned j=k+16*t;
        tile[m][j]=row<p.rows ? gemma_pair(x[2*j],x[2*j+1]) : 0;
    }
    __syncthreads();
    unsigned group=tid/64*16+tid%4;
    unsigned r=tid%64/4;
    unsigned dst=(blockIdx.y*(p.width/128)+blockIdx.x)*256+tid;
    reinterpret_cast<uint4*>(p.e)[dst]=make_uint4(tile[r][group],tile[r][group+4],
                                                  tile[r][group+8],tile[r][group+12]);
#else
    unsigned i=ix(), tiles=p.width/32;
    unsigned row=i/tiles, k=i%tiles;
    if (row>=((p.rows+15)/16)*16) return;
    unsigned dst=((row/16)*tiles+k)*16+row%16;
    const float* input=p.a+(row<p.rows ? row*p.width : 0)+32*k;
    #pragma unroll
    for(unsigned h=0;h<2;h++) {
        Frag16 v={};
        #pragma unroll
        for(unsigned j=0;j<16;j++) v[j]=row<p.rows ? _Float16(input[h*16+j]) : _Float16(0.f);
        reinterpret_cast<Frag16*>(p.e)[(dst/16)*32+h*16+row%16]=v;
    }
#endif
}

#ifdef __CUDACC__
template<unsigned M,unsigned N>
__device__ inline void gemma_tiles(GemmaStep p) {
    unsigned lane=threadIdx.x%32, groups=p.width/32;
    unsigned col=blockIdx.x*(N*8)*4+(threadIdx.x/32)*(N*8);
    unsigned row=blockIdx.y*(M*16);
    float acc[M][N][4]={};
    for (unsigned k=blockIdx.z;k<groups;k+=gridDim.z) {
        uint4 x[M][2];
        #pragma unroll
        for(unsigned m=0;m<M;m++) {
            unsigned base=((row/16+m)*groups+k)*64+lane;
            #pragma unroll
            for(unsigned r=0;r<2;r++)
                x[m][r]=row+m*16<p.rows ? reinterpret_cast<const uint4*>(p.e)[base+32*r] : make_uint4(0,0,0,0);
        }
        #pragma unroll
        for(unsigned n=0;n<N;n++) {
            unsigned off=((col/16+n/2)*groups+k)*64+(n%2)*32+lane;
            unsigned word=reinterpret_cast<const unsigned*>(p.b)[off];
            unsigned scale=reinterpret_cast<const unsigned short*>(p.c)[off/4]*65537u;
            unsigned w0=gemma_weight(word,scale), w1=gemma_weight(word>>4,scale);
            unsigned w2=gemma_weight(word>>8,scale), w3=gemma_weight(word>>12,scale);
            #pragma unroll
            for(unsigned m=0;m<M;m++) {
                auto a=x[m][0],b=x[m][1];
                gemma_mma(acc[m][n],a.x,b.x,a.y,b.y,w0,w1);
                gemma_mma(acc[m][n],a.z,b.z,a.w,b.w,w2,w3);
            }
        }
    }
    #pragma unroll
    for(unsigned m=0;m<M;m++) {
        #pragma unroll
        for(unsigned n=0;n<N;n++) {
            #pragma unroll
            for(unsigned r=0;r<2;r++) {
                unsigned i=row+m*16+lane/4+8*r;
                unsigned j=col+8*n+(lane%4)*2;
                if(i<p.rows) {
                    p.d[i*p.outputs+j]=acc[m][n][2*r];
                    p.d[i*p.outputs+j+1]=acc[m][n][2*r+1];
                }
            }
        }
    }
}
#else
using GemmaHalfPair = _Float16 __attribute__((ext_vector_type(2)));
__device__ inline Frag16 gemma_fragment(unsigned x,unsigned y,_Float16 s) {
    Frag16 w;
    #pragma unroll
    for(unsigned j=0;j<8;j++) {
        unsigned bits=(((j<4 ? x : y)>>(4*(j%4)))&0x000f000fu)|0x64006400u;
        auto pair=(__builtin_bit_cast(GemmaHalfPair,bits)-_Float16(1032.f))*s;
        w[2*j]=pair[0]; w[2*j+1]=pair[1];
    }
    return w;
}
template<unsigned M,unsigned N>
__device__ inline void gemma_tiles(GemmaStep p) {
    unsigned lane=threadIdx.x%32, groups=p.width/32;
    unsigned col=blockIdx.x*(N*16)*4+(threadIdx.x/32)*(N*16);
    unsigned row=blockIdx.y*(M*16);
    Acc8 acc[M][N]={};
    for (unsigned k=blockIdx.z;k<groups;k+=gridDim.z) {
        Frag16 x[M][2];
        #pragma unroll
        for(unsigned m=0;m<M;m++) {
            unsigned base=((row/16+m)*groups+k)*32+lane%16;
            #pragma unroll
            for(unsigned r=0;r<2;r++)
                x[m][r]=row+m*16<p.rows ? reinterpret_cast<const Frag16*>(p.e)[base+16*r] : Frag16{};
        }
        #pragma unroll
        for(unsigned n=0;n<N;n++) {
            unsigned off=((col/16+n)*groups+k)*16+lane%16;
            auto bits=reinterpret_cast<const uint4*>(p.b)[off];
            _Float16 scale=reinterpret_cast<const _Float16*>(p.c)[off];
            Frag16 w0=gemma_fragment(bits.x,bits.y,scale),w1=gemma_fragment(bits.z,bits.w,scale);
            #pragma unroll
            for(unsigned m=0;m<M;m++) {
                acc[m][n]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[m][0],w0,acc[m][n]);
                acc[m][n]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[m][1],w1,acc[m][n]);
            }
        }
    }
    #pragma unroll
    for(unsigned m=0;m<M;m++) {
        #pragma unroll
        for(unsigned n=0;n<N;n++) {
            #pragma unroll
            for(unsigned r=0;r<8;r++) {
                unsigned i=row+m*16+lane/16+2*r;
                if(i<p.rows) p.d[i*p.outputs+col+16*n+lane%16]=acc[m][n][r];
            }
        }
    }
}
#endif

extern "C" __global__ void gemma_q4_tiles(GemmaStep p) {
    if(gridDim.z>1) p.d=p.f+blockIdx.z*p.rows*p.outputs;
#ifdef __CUDACC__
    if (p.rows>128 && p.outputs%192==0) gemma_tiles<4,6>(p);
    else if (p.rows>128) gemma_tiles<4,4>(p);
    else gemma_tiles<2,4>(p);
#else
    gemma_tiles<2,2>(p);
#endif
}

// Deterministic reduction of K slices. No contended atomics or
// zero-initialization pass on short prompts.
extern "C" __global__ void gemma_q4_finish(GemmaStep p) {
    unsigned i=ix(), size=p.rows*p.outputs;
    if(i>=size) return;
    float sum=0.f;
    for(unsigned j=0;j<p.dim;j++) sum+=p.f[j*size+i];
    p.d[i]=sum;
}

// Each wave reads a 16-output tile for one group of 32 inputs. Tensor
// instructions compute independent products for all live sequences.
// Reduce the K partition in a fixed order, including for a single row.
template<unsigned Waves>
__device__ void gemma_decode_tile(GemmaStep p, unsigned block) {
    unsigned lane=threadIdx.x%32, wave=threadIdx.x/32;
    unsigned groups=p.width/32, n=block*16;
    __shared__ float parts[Waves][64];
#ifdef __CUDACC__
    unsigned r=lane/4<p.rows ? lane/4 : 0;
    float acc[4]={};
    #pragma unroll 2
    for(unsigned k=wave;k<groups;k+=Waves) {
        unsigned offset=(block*groups+k)*64+lane;
        auto words=reinterpret_cast<const unsigned*>(p.b)+offset;
        auto scales=reinterpret_cast<const unsigned short*>(p.c)+offset/4;
        unsigned a=words[0], b=words[32];
        unsigned u=scales[0]*65537u,v=scales[8]*65537u;
        auto x=reinterpret_cast<const uint4*>(p.a)[(r*groups+k)*4+lane%4];
        gemma_mma(acc,gemma_weight(a,u),gemma_weight(b,v),gemma_weight(a>>4,u),gemma_weight(b>>4,v),x.x,x.y);
        gemma_mma(acc,gemma_weight(a>>8,u),gemma_weight(b>>8,v),gemma_weight(a>>12,u),gemma_weight(b>>12,v),x.z,x.w);
    }
    if(lane%4<2) {
        unsigned i=(lane%4)*32+lane/4;
        parts[wave][i]=acc[0];
        parts[wave][i+16]=acc[1];
        parts[wave][i+8]=acc[2];
        parts[wave][i+24]=acc[3];
    }
#else
    unsigned r=lane%16<p.rows ? lane%16 : 0;
    Acc8 acc={};
    for(unsigned k=wave;k<groups;k+=Waves) {
        unsigned idx=(block*groups+k)*16+lane%16;
        auto bits=reinterpret_cast<const uint4*>(p.b)[idx];
        auto scale=reinterpret_cast<const _Float16*>(p.c)[idx];
        const float* x=p.a+r*p.width+k*32;
        Frag16 a,b;
        #pragma unroll
        for(unsigned j=0;j<16;j++) { a[j]=_Float16(x[j]); b[j]=_Float16(x[j+16]); }
        acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a,gemma_fragment(bits.x,bits.y,scale),acc);
        acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b,gemma_fragment(bits.z,bits.w,scale),acc);
    }
    parts[wave][lane]=acc[0];
    parts[wave][lane+32]=acc[1];
#endif
    __syncthreads();
    if(threadIdx.x<p.rows*16) {
        float total=0.f;
        #pragma unroll
        for(unsigned w=0;w<Waves;w++) total+=parts[w][threadIdx.x];
        p.d[threadIdx.x/16*p.outputs+n+threadIdx.x%16]=total;
    }
}
extern "C" __global__ void gemma_q4_decode(GemmaStep p) { gemma_decode_tile<8>(p,blockIdx.x); }

// Independent projections with a common input share one launch. Each CTA
// selects a single matrix, so its loads and writes stay contiguous.
struct GemmaGroup {
    GemmaStep first;
    float *second, *scale2, *out2, *third, *scale3, *out3;
    unsigned width2;
};
static_assert(sizeof(GemmaGroup)==152);
extern "C" __global__ void gemma_q4_group(GemmaGroup g) {
    auto p=g.first;
    unsigned block=blockIdx.x;
    if (block>=p.outputs/16) {
        block-=p.outputs/16;
        p.outputs=g.width2;
        if(block<p.outputs/16) {
            p.b=g.second; p.c=g.scale2; p.d=g.out2;
        } else {
            block-=p.outputs/16;
            p.b=g.third; p.c=g.scale3; p.d=g.out3;
        }
    }
    gemma_decode_tile<8>(p,block);
}

// Some QAT checkpoints store their tied embedding in floating point even
// though each group of 32 contains at most eight nonzero magnitudes. Build
// a signed four-bit index and a table of exact binary16 values. This is
// lossless or disabled for the entire table, including signed zeros.
extern "C" __global__ void gemma_table(GemmaStep p) {
    unsigned lane=threadIdx.x%32, group=threadIdx.x/32;
    unsigned raw=reinterpret_cast<const unsigned short*>(p.a)[ix()];
    unsigned magnitude=raw&32767u;
    unsigned remaining=magnitude ? magnitude : 65535u;
    unsigned code=0, entry=0;
    #pragma unroll
    for(unsigned j=1;j<=8;j++) {
        unsigned next=remaining;
        #pragma unroll
        for(unsigned b=16;b>0;b/=2) {
            unsigned other=__shfl_xor(next,b,32);
            next=next<other ? next : other;
        }
        if(lane==(j%8)) entry=next;
        if(magnitude==next) {
            code=(j%8)|((raw>>12)&8);
            remaining=65535u;
        }
    }
    unsigned recovered=__shfl(entry,code%8,32);
    if ((code==0 ? 0u : (recovered|((code&8)<<12)))!=raw) atomicExch(reinterpret_cast<unsigned*>(p.c),1u);
    __shared__ unsigned words[8][32];
    words[group][lane]=code<<(4*group);
    unsigned* dest=reinterpret_cast<unsigned*>(p.b)+blockIdx.x*64;
    unsigned high=__shfl_xor(entry,1,32);
    if(lane<8 && !(lane&1)) dest[32+group*4+lane/2]=entry|(high<<16);
    __syncthreads();
    if(group==0) {
        unsigned word=0;
        #pragma unroll
        for(unsigned j=0;j<8;j++) word|=words[j][lane];
        dest[lane]=word;
    }
}

// The same compressed table is used for lookup and for the tied output.
// One wave expands one group of 32 values in the requested token row.
extern "C" __global__ void gemma_table_embed(GemmaStep p) {
    unsigned lane=threadIdx.x%32, group=threadIdx.x/32;
    unsigned token=reinterpret_cast<unsigned*>(p.b)[blockIdx.y];
    const unsigned* tile=reinterpret_cast<const unsigned*>(p.a)+(token*15+blockIdx.x)*64;
    unsigned code=(tile[lane]>>(4*group))&15;
    unsigned pair=tile[32+group*4+(code%8)/2];
    unsigned raw=(code==0) ? 0u : ((pair>>(16*(code%2)))&32767u)|((code&8)<<12);
#ifdef __CUDACC__
    _Float16 x; x.bits=raw;
#else
    _Float16 x=__builtin_bit_cast(_Float16,(unsigned short)raw);
#endif
    p.c[blockIdx.y*p.width+ix()]=sqrtf(float(p.width))*float(x);
}

// 8 rows of 32 packed indices and their per-row tables form one tile.
// The lookup stays within a warp. Lane i consumes the same columns,
// in the same order, as the original float dot product.
template<unsigned R, unsigned Unroll>
__device__ void gemma_palette(GemmaStep p) {
    unsigned lane=threadIdx.x%32, n=ix()/32;
    const unsigned* block=reinterpret_cast<const unsigned*>(p.b)+n*960+lane;
    float sum[R]={};
    #pragma unroll Unroll
    for(unsigned t=0;t<15;t++) {
        unsigned codes=block[t*64], table=block[t*64+32];
        #pragma unroll
        for(unsigned j=0;j<8;j++) {
            unsigned index=(codes>>(4*j))&15;
            unsigned pair=__shfl(table,4*j+((index&7)/2),32);
            unsigned mag=pair>>(16*(index&1));
            unsigned bits=index==0 ? 0u : (mag&32767u)|(index<<12&32768u);
#ifdef __CUDACC__
            _Float16 x; x.bits=bits;
#else
            _Float16 x=__builtin_bit_cast(_Float16,(unsigned short)bits);
#endif
            float w=x;
            #pragma unroll
            for(unsigned r=0;r<R;r++) {
                unsigned row=R==1 ? p.rows-1 : (r<p.rows ? r : 0);
                sum[r]=fmaf(p.a[row*3840+t*256+j*32+lane],w,sum[r]);
            }
        }
    }
    #pragma unroll
    for(unsigned r=0;r<R;r++) {
        float v=wave_sum(sum[r]);
        if(!lane && r<p.rows) p.c[r*262144+n]=30.f*tanhf(v/30.f);
    }
}

extern "C" __global__ void gemma_palette_single(GemmaStep p) { gemma_palette<1,3>(p); }
extern "C" __global__ void gemma_palette_batch(GemmaStep p) { gemma_palette<4,1>(p); }

#ifdef __CUDACC__
// Full prompt tiles on SM80+. Pipeline the next group into shared
// memory while multiplying the current one. Accumulate in float.
__device__ inline void gemma_stage(uint4* dest,const uint4* src){
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dest));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src));
}
template<int M,int N,int Y,int S,bool Gate>
__device__ inline void gemma_pipeline(GemmaStep p) {
    constexpr int W=4, X=W/Y, H=M*Y, B=X*N/2;
    static_assert(!Gate || N==8);
    constexpr int ASize=H*64,BSize=B*16,Scale=B*2,Size=ASize+BSize+Scale;
    __shared__ uint4 buf[S][Size];
    unsigned lane=threadIdx.x%32, warp=threadIdx.x/32, groups=p.width/32;
    unsigned col=blockIdx.x*(Gate ? B/2 : B);
    unsigned row=blockIdx.y*H;
    // A tile has 16 rows and 32 inputs. We stage its 64 activation
    // vectors, 16 weight vectors and two scale vectors cooperatively.
    // In a paired projection the second half of B comes from Up.
    auto push=[&](unsigned l, unsigned k){
        #pragma unroll
        for(unsigned j=0;j<H/2;j++){
            unsigned t=threadIdx.x+128*j;
            unsigned src=((row+t/64)*groups+k)*64+t%64;
            gemma_stage(&buf[l][t],reinterpret_cast<const uint4*>(p.e)+src);
        }
        #pragma unroll
        for(unsigned j=0;j<(B+7)/8;j++){
            unsigned t=threadIdx.x+128*j;
            if(t<BSize){
                bool up=Gate && t>=BSize/2;
                unsigned src=((col+t/16-(up ? B/2 : 0))*groups+k)*16+t%16;
                gemma_stage(&buf[l][ASize+t],reinterpret_cast<const uint4*>(up ? p.a : p.b)+src);
            }
        }
        if(threadIdx.x<Scale){
            unsigned t=threadIdx.x;
            bool up=Gate && t>=Scale/2;
            unsigned src=((col+t/2-(up ? B/2 : 0))*groups+k)*2+t%2;
            gemma_stage(&buf[l][ASize+BSize+t],reinterpret_cast<const uint4*>(up ? p.f : p.c)+src);
        }
    };
    float acc[M][N][4]={};
    #pragma unroll
    for(int j=0;j<S-1;j++){
        push(j,j);
        asm volatile("cp.async.commit_group;");
    }
    #pragma unroll 1
    for(unsigned k=0;k<groups;k++){
        if(k+S-1<groups)push((k+S-1)%S,k+S-1);
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group %0;"::"n"(S-1));
        __syncthreads();
        auto tile=buf[k%S];
        uint4 x[M][2];
        #pragma unroll
        for(unsigned m=0;m<M;m++){
            unsigned base=(warp/X*M+m)*64+lane;
            x[m][0]=tile[base];
            x[m][1]=tile[base+32];
        }
        #pragma unroll
        for(unsigned n=0;n<N;n++) {
            unsigned off=Gate ? warp%X*4+n%4+(n/4)*4*X : warp%X*N+n;
            unsigned word=reinterpret_cast<unsigned*>(tile+ASize)[off*32+lane];
            unsigned scale=reinterpret_cast<unsigned short*>(tile+ASize+BSize)[off*8+lane/4]*65537u;
            unsigned w0=gemma_weight(word,scale), w1=gemma_weight(word>>4,scale);
            unsigned w2=gemma_weight(word>>8,scale), w3=gemma_weight(word>>12,scale);
            #pragma unroll
            for(unsigned m=0;m<M;m++) {
                auto a=x[m][0],b=x[m][1];
                gemma_mma(acc[m][n],a.x,b.x,a.y,b.y,w0,w1);
                gemma_mma(acc[m][n],a.z,b.z,a.w,b.w,w2,w3);
            }
        }
        __syncthreads();
    }
    // Emit packed activation fragments in the same order as gemma_pack_x.
    // No float gate or up matrix needs to make a round trip through DRAM.
    if constexpr(Gate) {
        #pragma unroll
        for(unsigned m=0;m<M;m++) {
            #pragma unroll
            for(unsigned r=0;r<2;r++) {
                unsigned i=(row+warp/X*M+m)*16+lane/4+8*r;
                unsigned j=col/2+warp%X;
                unsigned packed[4];
                #pragma unroll
                for(unsigned n=0;n<4;n++){
                    float v[2];
                    #pragma unroll
                    for(unsigned t=0;t<2;t++) {
                        float x=acc[m][n][2*r+t];
                        v[t]=0.5f*x*(1.f+tanhf(0.7978845608028654f*x*(1.f+0.044715f*x*x)))*acc[m][n+4][2*r+t];
                    }
                    packed[n]=gemma_pair(v[0],v[1]);
                }
                unsigned dst=((i/16)*(p.outputs/32)+j)*64+i%16*4+lane%4;
                reinterpret_cast<uint4*>(p.d)[dst]=make_uint4(packed[0],packed[1],packed[2],packed[3]);
            }
        }
        return;
    }
    #pragma unroll
    for(unsigned m=0;m<M;m++) {
        #pragma unroll
        for(unsigned n=0;n<N;n++) {
            #pragma unroll
            for(unsigned r=0;r<2;r++) {
                unsigned i=(row+warp/X*M+m)*16+lane/4+8*r;
                unsigned j=(col*2+warp%X*N+n)*8+(lane%4)*2;
                if(i<p.rows)
                    reinterpret_cast<float2*>(p.d)[(i*p.outputs+j)/2]=make_float2(acc[m][n][2*r],acc[m][n][2*r+1]);
            }
        }
    }
}

extern "C" __global__ void gemma_gate_prompt(GemmaStep p) {
    gemma_pipeline<4,8,2,2,true>(p);
}
extern "C" __global__ void gemma_gate_short(GemmaStep p) {
    gemma_pipeline<4,8,1,2,true>(p);
}
extern "C" __global__ void gemma_down_prompt(GemmaStep p) {
    gemma_pipeline<4,6,2,2,false>(p);
}

// Full 64-row prompt blocks for Q, K, V and the attention output.
// No K slices or intermediate reduction buffer are required.
extern "C" __global__ void gemma_qkv_prompt(GemmaStep p) {
    gemma_pipeline<4,4,1,2,false>(p);
}
extern "C" __global__ void gemma_output_prompt(GemmaStep p) {
    gemma_pipeline<4,6,1,2,false>(p);
}
#endif
