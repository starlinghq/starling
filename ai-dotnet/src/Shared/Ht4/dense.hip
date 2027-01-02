// Dense decoder. Padded activations feed the existing pk16 kernels, while
// cache rows, embedding rows and normalization use logical widths.
struct DenseStep {
    float *a, *b, *c, *d, *e, *f;
    unsigned hidden, heads, kv, dim, position, capacity, rows, vocabulary;
    float epsilon;
};
static_assert(sizeof(DenseStep) == 88);
__device__ inline unsigned dense_pad(unsigned n) { return (n + 127u) & ~127u; }

extern "C" __global__ void dense_embed(DenseStep p) {
    unsigned i = ix(), row = blockIdx.y;
    unsigned token = reinterpret_cast<const unsigned*>(p.b)[row];
    if (i < dense_pad(p.hidden))
        p.c[row*dense_pad(p.hidden)+i] = i < p.hidden ? load_value<2>(p.a, Index(token)*p.hidden+i) : 0.f;
}

// Optionally add a residual projection before normalizing the next sublayer.
extern "C" __global__ void dense_norm(DenseStep p) {
    __shared__ float sums[8];
    unsigned offset = blockIdx.x * dense_pad(p.hidden);
    float acc = 0;
    for (unsigned i=threadIdx.x; i<p.hidden; i+=256) {
        float v = p.a[offset+i];
        if (p.d) { v += p.d[offset+i]; p.a[offset+i] = v; }
        acc = fmaf(v, v, acc);
    }
    float inv = rsqrtf(block_sum(acc,sums)/p.hidden + p.epsilon);
    for (unsigned i=threadIdx.x; i<dense_pad(p.hidden); i+=256)
        p.c[offset+i] = i < p.hidden ? p.a[offset+i]*inv*load_value<2>(p.b,i) : 0.f;
}

// Qwen2 adds a projection bias. Qwen3 normalizes each Q and K head.
// Keys and values use compact contiguous cache rows. Queries rotate in place.
extern "C" __global__ void dense_heads(DenseStep p) {
    __shared__ float sums[8], data[256];
    unsigned i = threadIdx.x, row = blockIdx.y, h = blockIdx.x;
    unsigned source = row*dense_pad(gridDim.x*p.dim) + h*p.dim + i;
    float x = i < p.dim ? p.a[source] : 0.f;
    if (p.b && i < p.dim) x += load_value<2>(p.b,h*p.dim+i);
    if (p.c) {
        float inv = rsqrtf(block_sum(x*x,sums)/p.dim+p.epsilon);
        if (i < p.dim) x *= inv*load_value<2>(p.c,i);
    }
    data[i] = x;
    __syncthreads();
    if (i >= p.dim) return;
    if (p.d) {
        unsigned halfDim = p.dim/2;
        float angle = (p.position+row)*p.d[i%halfDim];
        x = cosf(angle)*x + sinf(angle)*(i < halfDim ? -data[i+halfDim] : data[i-halfDim]);
    }
    if (p.e) p.e[(Index(p.position+row)*p.kv+h)*p.dim+i] = x;
    else p.a[source] = x;
}

// One 256-thread block per query head. Eight waves compute the score
// vector, then normalize over only the causal prefix for this query.
extern "C" __global__ void dense_attention(DenseStep p) {
    __shared__ float sums[8], peaks[8];
    unsigned row = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    unsigned lane = i & 31, count = p.position+row+1;
    unsigned width = p.kv*p.dim, kv = (h/(p.heads/p.kv))*p.dim;
    unsigned offset = row*dense_pad(p.heads*p.dim)+h*p.dim;
    float* score = p.e + Index(row*p.heads+h)*p.capacity;
    float top = -__builtin_inff();
    for (unsigned j=i/32; j<count; j+=8) {
        float dot = 0;
        for (unsigned d=lane; d<p.dim; d+=32)
            dot = fmaf(p.a[offset+d],p.b[Index(j)*width+kv+d],dot);
        dot = wave_sum(dot) * rsqrtf(float(p.dim));
        if (!lane) {
            score[j] = dot;
            top = fmaxf(top,dot);
        }
    }
    if (!lane) peaks[i/32] = top;
    __syncthreads();
    top = peaks[0];
    for (unsigned j=1; j<8; ++j) top = fmaxf(top,peaks[j]);
    float total = 0;
    for (unsigned j=i; j<count; j+=256) {
        float v = expf(score[j]-top);
        score[j] = v;
        total += v;
    }
    total = block_sum(total,sums);
    if (i<p.dim) {
        float y = 0;
        for (unsigned j=0; j<count; ++j)
            y = fmaf(score[j], p.c[Index(j)*width+kv+i], y);
        p.d[offset+i] = y/total;
    }
    unsigned actual = p.heads*p.dim;
    if (!h && i < dense_pad(actual)-actual)
        p.d[row*dense_pad(actual)+actual+i] = 0.f;
}

extern "C" __global__ void dense_swiglu(DenseStep p) {
    unsigned i = ix();
    if (i < p.rows*dense_pad(p.hidden)) p.a[i] = silu(p.a[i])*p.b[i];
}

extern "C" __global__ void dense_logits(DenseStep p) {
    unsigned token = ix()/32, lane = threadIdx.x & 31;
    if (token >= p.vocabulary) return;
    float acc = 0;
    const float* input = p.a + (p.rows-1)*dense_pad(p.hidden);
    for (unsigned i=lane; i<p.hidden; i+=32)
        acc = fmaf(input[i],load_value<2>(p.b,Index(token)*p.hidden+i),acc);
    acc = wave_sum(acc);
    if (!lane) p.c[token] = acc;
}
