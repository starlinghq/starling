// Gemma 4 Unified. Each token keeps its absolute position even when a local
// layer wraps its KV storage. Only local layers can look ahead within an image.
struct GemmaStep {
    float *a, *b, *c, *d, *e, *f;
    const unsigned* sequences;
    unsigned width, outputs, rows, position, capacity, dim, kv, image, compact;
};
static_assert(sizeof(GemmaStep)==96);

// In one- to four-row CUDA projections a lane reads eight activation
// values spaced along K. Let the producer store the four half pairs
// together so every output tile can fetch them with one vector load.
__device__ inline void gemma_store(float* dst,unsigned i,float x,unsigned compact) {
#ifdef __CUDACC__
    if (compact) {
        unsigned offset=(i&~31u)|((i&6u)<<2)|((i&24u)>>2)|(i&1u);
        reinterpret_cast<_Float16*>(dst)[offset]=_Float16(x);
        return;
    }
#endif
    dst[i]=x;
}

extern "C" __global__ void gemma_embed(GemmaStep p) {
    unsigned i=ix(), tok=reinterpret_cast<unsigned*>(p.b)[blockIdx.y];
    if (i<p.width)
        p.c[blockIdx.y*p.width+i]=sqrtf(float(p.width))*load_value<2>(p.a,Index(tok)*p.width+i);
}

// The input to each residual add is normalized separately. A single block
// both updates the residual stream and prepares the next matrix input.
extern "C" __global__ void gemma_norm(GemmaStep p) {
    __shared__ float sums[8];
    unsigned base=blockIdx.x*p.width, tid=threadIdx.x;
    float* state=p.a+base;
    float x[15];
    float sum=0.f;
    if (p.d) {
        const float* branch=p.d+base;
        #pragma unroll
        for(unsigned j=0;j<15;j++) {
            x[j]=branch[j*256+tid];
            sum=fmaf(x[j],x[j],sum);
        }
        float scalar=p.f ? *p.f : 1.f;
        float inv=rsqrtf(block_sum(sum,sums)/3840.f+1e-6f);
        #pragma unroll
        for(unsigned j=0;j<15;j++) {
            unsigned k=j*256+tid;
            x[j]=scalar*fmaf(x[j]*inv,load_value<2>(p.e,k),state[k]);
            state[k]=x[j];
        }
    } else {
        #pragma unroll
        for(unsigned j=0;j<15;j++) x[j]=state[j*256+tid];
    }
    sum=0.f;
    #pragma unroll
    for(unsigned j=0;j<15;j++) sum=fmaf(x[j],x[j],sum);
    float inv=rsqrtf(block_sum(sum,sums)/3840.f+1e-6f);
    #pragma unroll
    for(unsigned j=0;j<15;j++) {
        unsigned k=j*256+tid;
        gemma_store(p.c,base+k,x[j]*inv*load_value<2>(p.b,k),p.compact);
    }
}

// Preserve the two-stage warp reduction order. Each warp can finish
// the last eight terms independently, with distinct scratch for each sum.
__device__ inline float gemma_norm_sum(float x, float* s) {
    float v=wave_sum(x);
    if(!(threadIdx.x%32))s[threadIdx.x/32]=v;
    __syncthreads();
    return ((s[0]+s[4])+(s[2]+s[6]))+((s[1]+s[5])+(s[3]+s[7]));
}

// In decode only a few blocks run. Issue the four independent reads
// together and keep them live until the normalization factors are ready.
extern "C" __global__ void gemma_norm_decode(GemmaStep p){
    __shared__ float s[16];
    unsigned base=blockIdx.x*3840, tid=threadIdx.x;
    float x[15], residual[15], weight[15], before[15];
    float sum=0.f;
    float scalar=p.f ? *p.f : 1.f;
    #pragma unroll
    for(unsigned j=0;j<15;j++){
        unsigned k=j*256+tid;
        residual[j]=p.a[base+k];
        weight[j]=load_value<2>(p.e,k);
        before[j]=load_value<2>(p.b,k);
        x[j]=p.d[base+k];
    }
    #pragma unroll
    for(unsigned j=0;j<15;j++)sum=fmaf(x[j],x[j],sum);
    float inv=rsqrtf(gemma_norm_sum(sum,s)/3840.f+1e-6f);
    sum=0.f;
    #pragma unroll
    for(unsigned j=0;j<15;j++){
        unsigned k=j*256+tid;
        x[j]=scalar*fmaf(x[j]*inv,weight[j],residual[j]);
        p.a[base+k]=x[j];
        sum=fmaf(x[j],x[j],sum);
    }
    inv=rsqrtf(gemma_norm_sum(sum,s+8)/3840.f+1e-6f);
    #pragma unroll
    for(unsigned j=0;j<15;j++){
        unsigned k=j*256+tid;
        gemma_store(p.c,base+k,x[j]*inv*before[j],p.compact);
    }
}

// Work on split-half pairs. On global layers K and V share the raw
// projection. Values have neither a learned RMS weight nor position rotation.
struct GemmaHeads {
    GemmaStep query;
    float *key, *value, *keyNorm, *keys, *values;
};
static_assert(sizeof(GemmaHeads)==136);
extern "C" __global__ void gemma_heads(GemmaHeads args) {
    GemmaStep p=args.query;
    __shared__ float sums[8];
    unsigned h=blockIdx.x, row=blockIdx.y;
    unsigned heads=16;
    if (h>=16) {
        h-=16;
        heads=p.kv;
        if(h<heads) {
            p.a=args.key; p.b=args.keyNorm; p.d=args.keys;
        } else {
            h-=heads;
            p.a=args.value; p.b=nullptr; p.d=args.values;
        }
    }
    unsigned pos=p.sequences ? p.sequences[2*row] : p.position+row;
    unsigned slot=p.sequences ? p.sequences[2*row+1] : 0;
    unsigned i=threadIdx.x, halfDim=p.dim/2;
    unsigned offset=(row*heads+h)*p.dim+i;
    float x=i<halfDim ? p.a[offset] : 0.f;
    float y=i<halfDim ? p.a[offset+halfDim] : 0.f;
    float inv=rsqrtf(block_sum(x*x+y*y,sums)/p.dim+1e-6f);
    if(i>=halfDim) return;
    x*=inv; y*=inv;
    if(p.b) {
        x*=load_value<2>(p.b,i);
        y*=load_value<2>(p.b,i+halfDim);
        float angle=pos*p.c[i], s=sinf(angle), c=cosf(angle);
        float first=c*x-s*y;
        y=c*y+s*x; x=first;
    }
    unsigned dst=p.d ? ((slot*p.capacity+pos%p.capacity)*p.kv+h)*p.dim+i : offset;
    // Width is the cache element size for attention operations. Queries
    // are always float and never stored in the KV cache.
    if (p.d && p.width==2) {
        auto out=reinterpret_cast<_Float16*>(p.d);
        out[dst]=_Float16(x); out[dst+halfDim]=_Float16(y);
    } else {
        float* out=p.d ? p.d : p.a;
        out[dst]=x; out[dst+halfDim]=y;
    }
}

// Only patches of the same image see each other in local layers.
// Text and audio queries, and every query in a global layer, stay causal.
__device__ inline unsigned gemma_limit(unsigned dim,unsigned position,unsigned row,unsigned image) {
    unsigned end=image>>16;
    return position+((dim==256 && row>=(image&65535u) && row<end) ? end : row+1);
}

template<unsigned Dim,unsigned Cache> __device__ void gemma_attend(GemmaStep p, float* sums, float* peaks) {
    unsigned h=blockIdx.x, row=blockIdx.y, tid=threadIdx.x, lane=tid&31;
    unsigned pos=p.sequences ? p.sequences[2*row] : p.position+row;
    unsigned slot=p.sequences ? p.sequences[2*row+1] : 0;
    unsigned first=(Dim==256 && pos>=1024) ? pos-1023 : 0;
    unsigned last=p.sequences ? pos+1 : gemma_limit(Dim,p.position,row,p.image);
    unsigned width=p.kv*Dim, off=slot*p.capacity*width+(h/(16/p.kv))*Dim;
    unsigned query=(row*16+h)*Dim;
    float* score=p.e+(row*16+h)*p.capacity;
    float top=-__builtin_inff();
    #pragma unroll 4
    for(unsigned j=first+tid/32;j<last;j+=8) {
        unsigned addr=(j%p.capacity)*width+off;
        float dot=0.f;
        #pragma unroll
        for(unsigned d=lane;d<Dim;d+=32)
            dot=fmaf(p.a[query+d],load_value<Cache>(p.b,addr+d),dot);
        dot=wave_sum(dot);
        if(!lane) {
            score[j-first]=dot;
            top=fmaxf(top,dot);
        }
    }
    if(!lane) peaks[tid/32]=top;
    __syncthreads();
    top=peaks[0];
    for(unsigned i=1;i<8;i++) top=fmaxf(top,peaks[i]);
    float total=0.f;
    for(unsigned j=tid;j<last-first;j+=256) {
        float v=expf(score[j]-top);
        score[j]=v;
        total+=v;
    }
    float inv=1.f/block_sum(total,sums);
    float x=0.f,y=0.f;
    unsigned addr=(first%p.capacity)*width+off+tid;
    #pragma unroll 8
    for(unsigned j=first;j<last;++j) {
        float s=score[j-first];
        x=fmaf(s,load_value<Cache>(p.c,addr),x);
        if constexpr(Dim==512) y=fmaf(s,load_value<Cache>(p.c,addr+256),y);
        addr+=width;
        if(addr>=(slot+1)*p.capacity*width) addr-=p.capacity*width;
    }
    gemma_store(p.d,query+tid,x*inv,p.compact);
    if constexpr(Dim==512) gemma_store(p.d,query+tid+256,y*inv,p.compact);
}
extern "C" __global__ void gemma_attention(GemmaStep p) {
    __shared__ float sums[8], peaks[8];
    if (p.width==2) {
        if(p.dim==256) gemma_attend<256,2>(p,sums,peaks);
        else gemma_attend<512,2>(p,sums,peaks);
    } else {
        if(p.dim==256) gemma_attend<256,1>(p,sums,peaks);
        else gemma_attend<512,1>(p,sums,peaks);
    }
}

// Only the last row of each packed prompt is needed for generation.
extern "C" __global__ void gemma_gather(GemmaStep p) {
    unsigned row=blockIdx.y;
    p.d[row*3840+ix()]=p.a[p.sequences[row]*3840+ix()];
}

extern "C" __global__ void gemma_geglu(GemmaStep p) {
    unsigned i=ix();
    float x=p.a[i];
    float v=0.5f*x*(1.f+tanhf(0.7978845608028654f*x*(1.f+0.044715f*x*x)))*p.b[i];
    gemma_store(p.compact ? p.c : p.a,i,v,p.compact);
}

extern "C" __global__ void gemma_logits(GemmaStep p) {
    unsigned n=ix()/32, lane=threadIdx.x&31;
    float sum=0.f;
    const float* input=p.a+(p.rows-1)*p.width;
    #pragma unroll 8
    for(unsigned j=lane;j<3840;j+=32)
        sum=fmaf(input[j],load_value<2>(p.b,Index(n)*3840+j),sum);
    sum=wave_sum(sum);
    if(!lane) p.c[n]=30.f*tanhf(sum/30.f);
}

// At decode there are only 16 queries. Distribute their history across
// blocks, preserving the local mask and absolute positions. Each block
// saves its unnormalized weighted sum, softmax maximum and denominator.
// Stage each query once. A segment wraps at most once around the local cache.
template<unsigned Dim,unsigned Cache,unsigned Len>
__device__ void gemma_segment(GemmaStep p) {
    unsigned lane=threadIdx.x%32, wave=threadIdx.x/32,h=blockIdx.x;
    unsigned row=blockIdx.z;
    unsigned pos=p.sequences ? p.sequences[2*row] : p.position;
    unsigned slot=p.sequences ? p.sequences[2*row+1] : 0;
    unsigned start=(Dim==256 && pos>=1024) ? pos-1023 : 0;
    unsigned begin=start+Len*blockIdx.y;
    unsigned count=begin<=pos ? pos+1-begin : 0;
    count=count<Len ? count : Len;
    unsigned stride=p.kv*Dim, off=slot*p.capacity*stride+(h/(16/p.kv))*Dim;
    float* dest=p.f+((16*row+h)*gridDim.y+blockIdx.y)*(Dim+2);
    __shared__ float scores[Len],peak[8],sums[8];
    float q[Dim/32];
    #pragma unroll
    for(unsigned j=0;j<Dim/32;j++) q[j]=p.a[(16*row+h)*Dim+lane+32*j];
    float top=-__builtin_inff();
    unsigned base=begin%p.capacity;
    #pragma unroll 4
    for(unsigned k=wave;k<count;k+=8) {
        unsigned ix=base+k;
        ix=ix>=p.capacity ? ix-p.capacity : ix;
        float dot=0.f;
        #pragma unroll
        for(unsigned j=0;j<Dim/32;j++)
            dot=fmaf(q[j],load_value<Cache>(p.b,ix*stride+off+j*32+lane),dot);
        dot=wave_sum(dot);
        if(!lane) {
            scores[k]=dot; top=fmaxf(top,dot);
        }
    }
    if(!lane) peak[wave]=top;
    __syncthreads();
    top=peak[0];
    #pragma unroll
    for(unsigned j=1;j<8;j++) top=fmaxf(top,peak[j]);
    unsigned tid=threadIdx.x;
    float weight=tid<count ? expf(scores[tid]-top) : 0.f;
    if(tid<Len)scores[tid]=weight;
    float denominator=block_sum(weight,sums);
    float x=0.f,y=0.f;
    #pragma unroll 16
    for(unsigned k=0;k<count;k++) {
        unsigned ix=base+k;
        ix=ix>=p.capacity ? ix-p.capacity : ix;
        unsigned address=ix*stride+off+tid;
        x=fmaf(scores[k],load_value<Cache>(p.c,address),x);
        if constexpr(Dim==512) y=fmaf(scores[k],load_value<Cache>(p.c,address+256),y);
    }
    if (gridDim.y==1) {
        unsigned idx=(16*row+h)*Dim;
        gemma_store(p.d,idx+tid,x/denominator,p.compact);
        if constexpr(Dim==512) gemma_store(p.d,idx+tid+256,y/denominator,p.compact);
        return;
    }
    dest[tid]=x;
    if constexpr(Dim==512) dest[tid+256]=y;
    if(!tid) { dest[Dim]=top; dest[Dim+1]=denominator; }
}

extern "C" __global__ void gemma_segment_attention(GemmaStep p) {
    if (p.width==2) {
#ifdef __CUDACC__
        if(p.position<128) {
            if(p.dim==256) gemma_segment<256,2,32>(p);
            else gemma_segment<512,2,32>(p);
            return;
        }
#endif
        if(p.dim==256) gemma_segment<256,2,128>(p);
        else gemma_segment<512,2,128>(p);
    } else {
        if(p.dim==256) gemma_segment<256,1,128>(p);
        else gemma_segment<512,1,128>(p);
    }
}

extern "C" __global__ void gemma_finish_attention(GemmaStep p) {
    unsigned n=p.outputs, stride=p.dim+2;
    const float* parts=p.f+(blockIdx.z*16+blockIdx.x)*n*stride;
    float peak=parts[p.dim];
    #pragma unroll 4
    for(unsigned i=1;i<n;i++) peak=fmaxf(peak,parts[i*stride+p.dim]);
    float x=0.f,y=0.f,total=0.f;
    unsigned tid=threadIdx.x;
    #pragma unroll 4
    for(unsigned i=0;i<n;i++) {
        const float* a=parts+i*stride;
        float w=expf(a[p.dim]-peak);
        x=fmaf(w,a[tid],x);
        if(p.dim==512) y=fmaf(w,a[tid+256],y);
        total=fmaf(w,a[p.dim+1],total);
    }
    unsigned offset=(blockIdx.z*16+blockIdx.x)*p.dim+tid;
    gemma_store(p.d,offset,x/total,p.compact);
    if(p.dim==512) gemma_store(p.d,offset+256,y/total,p.compact);
}

// Gemma Unified projects waveform frames and RGB patches directly into
// the language model. Affine layer norms use eps=1e-5, RMS uses 1e-6.
extern "C" __global__ void gemma_media_norm(GemmaStep p) {
    __shared__ float sums[8];
    unsigned row=blockIdx.x, tid=threadIdx.x;
    float* data=p.a+row*p.width;
    float mean=0.f;
    if(p.b) {
        for(unsigned j=tid;j<p.width;j+=256) mean+=data[j];
        mean=block_sum(mean,sums)/p.width;
    }
    float total=0.f;
    for(unsigned j=tid;j<p.width;j+=256) {
        float v=data[j]-mean;
        total=fmaf(v,v,total);
    }
    float inv=rsqrtf(block_sum(total,sums)/p.width+(p.b ? 1e-5f : 1e-6f));
    for(unsigned j=tid;j<p.width;j+=256) {
        float x=(data[j]-mean)*inv;
        if(p.b) x=fmaf(x,load_value<2>(p.b,j),load_value<2>(p.c,j));
        if(p.d) {
            unsigned column=row%p.outputs, line=row/p.outputs;
            x+=load_value<2>(p.d,2*column*p.width+j)+load_value<2>(p.d,(2*line+1)*p.width+j);
        }
        data[j]=x;
    }
}
extern "C" __global__ void gemma_media_linear(GemmaStep p) {
    unsigned lane=threadIdx.x%32, col=ix()/32;
    unsigned start=blockIdx.y*8;
    float sum[8]={};
    for(unsigned k=lane;k<p.width;k+=32) {
        float w=load_value<2>(p.b,col*p.width+k);
        #pragma unroll
        for(unsigned i=0;i<8;i++) {
            unsigned row=start+i<p.rows ? start+i : start;
            sum[i]=fmaf(w,p.a[row*p.width+k],sum[i]);
        }
    }
    #pragma unroll
    for(unsigned i=0;i<8;i++) {
        float result=wave_sum(sum[i]);
        if(!lane && start+i<p.rows)
            p.c[(start+i)*3840+col]=result+(p.d ? load_value<2>(p.d,col) : 0.f);
    }
}

// Greedy decoding: reduce 262144 logits to 256 candidates, then to
// one id. Prefer the lowest id on ties and propagate non-finite rows.
__device__ inline bool gemma_better(float x,int i,float best,int id) {
    return i<0 || (id>=0 && (x>best || (x==best && i<id)));
}
extern "C" __global__ void gemma_argmax(GemmaStep p) {
    __shared__ float score[256];
    __shared__ int token[256];
    unsigned row=blockIdx.y;
    p.a+=row*262144;
    p.c+=row*256;
    auto ids=reinterpret_cast<int*>(p.b)+row*256;
    unsigned tid=threadIdx.x;
    float best=-__builtin_inff();
    int winner=262144;
    for(unsigned j=blockIdx.x*1024+tid;j<p.width && j<(blockIdx.x+1)*1024;j+=256) {
        float x=p.width==256 ? p.c[j] : p.a[j];
        int i=p.width==256 ? ids[j] : int(j);
        if(!__builtin_isfinite(x)) i=-1;
        if(gemma_better(x,i,best,winner)) { best=x; winner=i; }
    }
    score[tid]=best;
    token[tid]=winner;
    __syncthreads();
    #pragma unroll
    for(unsigned step=128;step;step/=2) {
        if(tid<step && gemma_better(score[tid+step],token[tid+step],score[tid],token[tid])) {
            score[tid]=score[tid+step];
            token[tid]=token[tid+step];
        }
        __syncthreads();
    }
    if(!tid) {
        if(p.width==256) reinterpret_cast<int*>(p.d)[row]=token[0];
        else {
            ids[blockIdx.x]=token[0];
            p.c[blockIdx.x]=score[0];
        }
    }
}

// Read the tied embedding table once for up to four independent requests.
#ifdef __CUDACC__
// Fetch eight weights at a time and reuse them across all four dot products.
template<unsigned R, unsigned V>
__device__ void gemma_output(GemmaStep p){
    unsigned n=ix()/32, lane=threadIdx.x&31;
    float sum[R]={};
    for(unsigned j=lane*V;j<3840;j+=32*V) {
        static_assert(V==8);
        uint4 v=reinterpret_cast<const uint4*>(p.b)[(n*3840+j)/8];
        unsigned words[]={v.x,v.y,v.z,v.w};
        float w[V];
        #pragma unroll
        for(unsigned l=0;l<V;l++) {
            _Float16 x; x.bits=words[l/2]>>((l%2)*16); w[l]=x;
        }
        #pragma unroll
        for(unsigned r=0;r<R;r++){
            unsigned row=r<p.rows ? r : 0;
            #pragma unroll
            for(unsigned l=0;l<V;l+=4) {
                auto x=reinterpret_cast<const float4*>(p.a+row*3840+j)[l/4];
                sum[r]=fmaf(x.x,w[l],sum[r]);
                sum[r]=fmaf(x.y,w[l+1],sum[r]);
                sum[r]=fmaf(x.z,w[l+2],sum[r]);
                sum[r]=fmaf(x.w,w[l+3],sum[r]);
            }
        }
    }
    #pragma unroll
    for(unsigned r=0;r<R;r++) {
        float v=wave_sum(sum[r]);
        if(!lane && r<p.rows) p.c[r*262144+n]=30.f*tanhf(v/30.f);
    }
}
#else
// Keep the lane's sequence of 120 multiply-adds in the same order as the
// scalar output projection. Issue eight independent loads at a time.
template<unsigned R, unsigned V>
__device__ void gemma_output(GemmaStep p){
    unsigned n=ix()/32, lane=threadIdx.x&31;
    float sum[R]={};
    for(unsigned j=0;j<3840;j+=32*V) {
        float w[V];
        #pragma unroll
        for(unsigned l=0;l<V;l++)
            w[l]=load_value<2>(p.b,Index(n)*3840+j+lane+l*32);
        #pragma unroll
        for(unsigned r=0;r<R;r++){
            unsigned row=r<p.rows ? r : 0;
            #pragma unroll
            for(unsigned l=0;l<V;l++)
                sum[r]=fmaf(p.a[row*3840+j+lane+l*32],w[l],sum[r]);
        }
    }
    #pragma unroll
    for(unsigned r=0;r<R;r++) {
        float v=wave_sum(sum[r]);
        if(!lane && r<p.rows) p.c[r*262144+n]=30.f*tanhf(v/30.f);
    }
}
#endif
extern "C" __global__ void gemma_batch_logits(GemmaStep p) {
    gemma_output<4,8>(p);
}
