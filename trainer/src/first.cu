// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

// The first layer on an NVIDIA card. `first.rs` says what these kernels are
// for, puts the sizes in front of them and launches them in this order.
//
// A batch has BATCH positions, and a position two rows of UNITS hidden units:
// the side to move's and the other side's. Unit k of a row's first half and
// unit k + HALF make a pair, whose product the layers above read.

// The rows of a batch, and the largest value of a clipped unit in the steps
// of the sums, 1 / (2 * QA).
#define ROWS (2 * BATCH)
#define ONE (2 * QA)
// The part of a packed word that holds a number; its unit has the rest.
#define NUMBER (~0u << UNIT_BITS)

// Whose list a thread goes through: piece squares or threats, of either side.
struct List {
    const int* columns;
    int room, first;
};

static __device__ __forceinline__ List list_of(int which, int position, const int* stm, const int* ntm,
                                               const int* stm_threats, const int* ntm_threats) {
    if (which < 2) {
        return {(which == 0 ? stm : ntm) + (long long)position * SQUARE_ROOM, SQUARE_ROOM, 0};
    }
    return {(which == 2 ? stm_threats : ntm_threats) + (long long)position * THREAT_ROOM, THREAT_ROOM, SQUARES};
}

// ------------------------------------------------------------------ forward

// The piece squares' weights as the engine has them: each column's own and
// the part that the king buckets share, together, in steps of 1 / QA. A
// thread rounds a pair: the first half's unit goes into a word's lower half.
extern "C" __global__ void round_squares(const float* __restrict__ own, const float* __restrict__ shared,
                                         int* __restrict__ pairs) {
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)SQUARES * HALF) return;
    const long long column = at / HALF;
    const int k = at % HALF;
    const float* row = own + column * UNITS + k;
    const float* same = shared + column % SHARED * UNITS + k;
    const int first = (int)roundf((row[0] + same[0]) * QA);
    const int second = (int)roundf((row[HALF] + same[HALF]) * QA);
    pairs[at] = second * 65536 + first;
}

// The threats' weights in steps of 1 / (2 * QA), each a byte, 128 for zero.
// A thread rounds two pairs.
extern "C" __global__ void round_threats(const float* __restrict__ own, unsigned* __restrict__ bytes) {
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)THREATS * (HALF / 2)) return;
    const float* row = own + at / (HALF / 2) * UNITS + at % (HALF / 2) * 2;
    const float four[4] = {row[0], row[HALF], row[1], row[HALF + 1]};
    unsigned word = 0;
    for (int i = 0; i < 4; i++) word |= (unsigned)((int)roundf(four[i] * ONE) + 128) << (8 * i);
    bytes[at] = word;
}

// The sums, the clipped units and the pairs' products. A block stays within
// 32 pairs and takes many positions one after the other, so that the columns
// that many positions have in common are found in the cache of its processor.
// Four pairs a thread, eight threads a row.
extern "C" __global__ void sum_up(const int* __restrict__ stm, const int* __restrict__ ntm,
                                  const int* __restrict__ stm_threats, const int* __restrict__ ntm_threats,
                                  const int4* __restrict__ pairs, const uint2* __restrict__ bytes,
                                  const float* __restrict__ bias, float4* __restrict__ products,
                                  int4* __restrict__ clipped) {
    const int bands = HALF / 32, part = blockIdx.x / bands, side = part % 2;
    const int v = blockIdx.x % bands * 8 + threadIdx.x % 8;
    const int begin = part / 2 * PART, end = min(begin + PART, BATCH);
    const int step = blockDim.x / 8;
    int lower[4], upper[4];
    for (int i = 0; i < 4; i++) {
        lower[i] = 2 * (int)roundf(bias[4 * v + i] * QA);
        upper[i] = 2 * (int)roundf(bias[HALF + 4 * v + i] * QA);
    }
    for (int position = begin + threadIdx.x / 8; position < end; position += step) {
        // Two sums of sixteen bits to a word: the piece squares' with their
        // signs, the threats' without.
        int4 squares = make_int4(0, 0, 0, 0);
        const List near = list_of(side, position, stm, ntm, stm_threats, ntm_threats);
        for (int i = 0; i < near.room; i++) {
            const int column = near.columns[i];
            if (column < 0) break;
            const int4 more = pairs[(long long)column * (HALF / 4) + v];
            squares.x += more.x;
            squares.y += more.y;
            squares.z += more.z;
            squares.w += more.w;
        }
        uint2 first = make_uint2(0, 0), second = make_uint2(0, 0);
        const List far = list_of(2 + side, position, stm, ntm, stm_threats, ntm_threats);
        int count = 0;
        for (; count < far.room; count++) {
            const int column = far.columns[count];
            if (column < 0) break;
            const uint2 more = bytes[(long long)column * (HALF / 4) + v];
            first.x += more.x & 0x00ff00ffu;
            first.y += more.y & 0x00ff00ffu;
            second.x += (more.x >> 8) & 0x00ff00ffu;
            second.y += (more.y >> 8) & 0x00ff00ffu;
        }
        const int four[4] = {squares.x, squares.y, squares.z, squares.w};
        const int ones[4] = {(int)(first.x & 0xffff), (int)(first.x >> 16), (int)(first.y & 0xffff), (int)(first.y >> 16)};
        const int others[4] = {(int)(second.x & 0xffff), (int)(second.x >> 16), (int)(second.y & 0xffff), (int)(second.y >> 16)};
        int units[4];
        float values[4];
        for (int i = 0; i < 4; i++) {
            const int low = (short)(four[i] & 0xffff), high = (four[i] - low) >> 16;
            const int x = min(max(2 * low + ones[i] - 128 * count + lower[i], 0), ONE);
            const int y = min(max(2 * high + others[i] - 128 * count + upper[i], 0), ONE);
            units[i] = y << 16 | x;
            // The engine's product: the nearest multiple of 512 of a unit of
            // up to 2 * QA times one of up to QA, which is 1024 here.
            values[i] = ((x * y + 512) >> 10) * (float)(256.0 / (QA * QA));
        }
        const long long at = (long long)(2 * position + side) * (HALF / 4) + v;
        clipped[at] = make_int4(units[0], units[1], units[2], units[3]);
        products[at] = make_float4(values[0], values[1], values[2], values[3]);
    }
}

// ----------------------------------------------------------------- backward

// Each row's units that have a gradient, one after the other. A product's
// gradient is its first unit's too, times the second, and the other way
// round, where the unit lies strictly between 0 and 1. A word holds a number
// without the last bits of its fraction, and its unit in their place. A warp
// goes through a row.
extern "C" __global__ void pack(const float* __restrict__ gradient, const int* __restrict__ clipped,
                                unsigned* __restrict__ words, int* __restrict__ counts) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= ROWS) return;
    const long long at = (long long)row * HALF;
    unsigned* to = words + 2 * at;
    int count = 0;
    for (int k = lane; k < HALF; k += 32) {
        const int x = clipped[at + k] & 0xffff, y = clipped[at + k] >> 16;
        const float each = gradient[at + k] * (float)(1.0 / ONE);
        const float two[2] = {x > 0 && x < ONE ? each * y : 0.0f, y > 0 && y < ONE ? each * x : 0.0f};
        for (int half = 0; half < 2; half++) {
            const bool some = two[half] != 0.0f;
            const unsigned lanes = __ballot_sync(0xffffffffu, some);
            if (some) {
                const unsigned number = __float_as_uint(two[half]) + (1u << (UNIT_BITS - 1));
                const unsigned unit = k + half * HALF;
                to[count + __popc(lanes & ((1u << lane) - 1u))] = (number & NUMBER) | unit;
            }
            count += __popc(lanes);
        }
    }
    if (lane == 0) counts[row] = count;
}

// The lists turned round: for each column the rows that have it. The columns
// are the piece squares, then the threats, then BIAS, which every row has,
// and a last one that none has. First how many rows have each.
extern "C" __global__ void count_rows(const int* __restrict__ stm, const int* __restrict__ ntm,
                                      const int* __restrict__ stm_threats, const int* __restrict__ ntm_threats,
                                      int* counts) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread == 0) atomicAdd(counts + BIAS, ROWS);
    if (thread >= 4 * BATCH) return;
    const List list = list_of(thread % 4, thread / 4, stm, ntm, stm_threats, ntm_threats);
    // What stands behind the first number below 0 means nothing.
    for (int i = 0; i < list.room; i++) {
        const int column = list.columns[i];
        if (column < 0) break;
        atomicAdd(counts + list.first + column, 1);
    }
}

// Turns `own`, a number of each thread of the block, into the sum of the
// threads' before it, and gives the sum up to this thread's: in steps that
// reach twice as far each time (Hillis and Steele, "Data Parallel
// Algorithms", Communications of the ACM 29, 1986).
template <int THREADS>
static __device__ __forceinline__ int sum_before(int& own, int* sums) {
    const int thread = threadIdx.x;
    sums[thread] = own;
    __syncthreads();
    for (int step = 1; step < THREADS; step *= 2) {
        const int more = thread >= step ? sums[thread - step] : 0;
        __syncthreads();
        sums[thread] += more;
        __syncthreads();
    }
    const int with = sums[thread];
    own = with - own;
    return with;
}

// Where each column's rows begin: within 256 columns, then these blocks' own
// beginnings, one a thread, then both together.
extern "C" __global__ void begin_in_block(const int* __restrict__ counts, int* __restrict__ begins, int* __restrict__ sums) {
    __shared__ int room[256];
    int own = counts[blockIdx.x * 256 + threadIdx.x];
    const int with = sum_before<256>(own, room);
    begins[blockIdx.x * 256 + threadIdx.x] = own;
    if (threadIdx.x == 255) sums[blockIdx.x] = with;
}

extern "C" __global__ void begin_blocks(const int* __restrict__ sums, int* __restrict__ begins) {
    static_assert(COLUMNS / 256 <= 1024, "more blocks of columns than threads");
    __shared__ int room[1024];
    const bool some = threadIdx.x < COLUMNS / 256;
    int own = some ? sums[threadIdx.x] : 0;
    sum_before<1024>(own, room);
    if (some) begins[threadIdx.x] = own;
}

extern "C" __global__ void begin_columns(const int* __restrict__ in_block, const int* __restrict__ blocks, int* __restrict__ begins) {
    const int column = blockIdx.x * 256 + threadIdx.x;
    begins[column] = in_block[column] + blocks[blockIdx.x];
}

// The rows of each column, in any order. `taken` counts those written.
extern "C" __global__ void list_rows(const int* __restrict__ stm, const int* __restrict__ ntm,
                                     const int* __restrict__ stm_threats, const int* __restrict__ ntm_threats,
                                     const int* __restrict__ begins, int* taken, int* rows) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x, which = thread % 4;
    if (thread >= 4 * BATCH) return;
    const int row = thread / 4 * 2 + which % 2;
    if (which < 2) rows[begins[BIAS] + row] = row;
    const List list = list_of(which, thread / 4, stm, ntm, stm_threats, ntm_threats);
    for (int i = 0; i < list.room; i++) {
        const int column = list.columns[i];
        if (column < 0) break;
        const int key = list.first + column;
        rows[begins[key] + atomicAdd(taken + key, 1)] = row;
    }
}

// The gradients of the weights. A warp takes SHARE of the rows listed, adds
// up the packed gradients of those that have one column in memory of its own,
// and then adds the sums to the column's gradient, at once. Of a column with
// few rows it adds each number there right away.
extern "C" __global__ void add_up(const int* __restrict__ begins, const int* __restrict__ rows,
                                  const int* __restrict__ counts, const unsigned* __restrict__ words,
                                  float* squares, float* threats, float* bias) {
    __shared__ float room[WARPS * UNITS];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float* own = room + warp * UNITS;
    const int total = begins[BIAS + 1];
    int at = (blockIdx.x * WARPS + warp) * SHARE;
    const int end = min(at + SHARE, total);
    if (at >= end) return;
    for (int unit = lane; unit < UNITS; unit += 32) own[unit] = 0.0f;
    // The column that has the first of them: the first whose rows end behind it.
    int column = 0;
    for (int last = BIAS; column < last;) {
        const int middle = (column + last) / 2;
        if (begins[middle + 1] > at) last = middle;
        else column = middle + 1;
    }
    __syncwarp();
    for (;;) {
        const int stop = min(begins[column + 1], end);
        float* sums = column < SQUARES ? squares + (long long)column * UNITS
                      : column < BIAS  ? threats + (long long)(column - SQUARES) * UNITS
                                       : bias;
        const bool few = stop - at <= FEW;
        for (; at < stop; at++) {
            const int row = rows[at], count = counts[row];
            const unsigned* from = words + (long long)row * UNITS;
            for (int k = lane; k < count; k += 32) {
                const unsigned word = from[k];
                const float number = __uint_as_float(word & NUMBER);
                if (few) atomicAdd(sums + (word & ~NUMBER), number);
                else own[word & ~NUMBER] += number;
            }
            __syncwarp();
        }
        if (!few) {
            for (int unit = lane; unit < UNITS; unit += 32) {
                if (own[unit] != 0.0f) atomicAdd(sums + unit, own[unit]);
                own[unit] = 0.0f;
            }
            __syncwarp();
        }
        if (at >= end) break;
        do column++;
        while (begins[column + 1] <= at);
    }
}
