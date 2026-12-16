/* vecsearch.h - nearest-neighbour search over embeddings, in one C header.

   Exact search (every vector is compared), which is the right tool up to a few
   hundred thousand vectors: no index to build, no tuning, no wrong answers.

   In ONE source file, before including:
       #define VECSEARCH_IMPLEMENTATION
       #include "vecsearch.h"

   Then:
       vs_index ix;
       vs_load(&ix, "embeddings.f32", 384);          // rows of 384 float32 values
       vs_hit hits[5];
       size_t n = vs_search(&ix, query, 5, VS_COSINE, hits);
       for (size_t i = 0; i < n; i++) printf("%zu %f\n", hits[i].id, hits[i].score);
       vs_free(&ix);

   C99, no dependencies beyond the standard library. MIT licence. */
#ifndef VECSEARCH_H
#define VECSEARCH_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VECSEARCH_VERSION "0.1.0"

typedef enum {
    VS_COSINE,    /* angle between vectors; higher is closer; range -1..1 */
    VS_DOT,       /* dot product; higher is closer */
    VS_EUCLIDEAN  /* straight-line distance; LOWER is closer */
} vs_metric;

typedef enum {
    VS_OK = 0,
    VS_ERR_ARG,     /* a null pointer or a zero dimension */
    VS_ERR_OPEN,    /* the file could not be opened or read */
    VS_ERR_SHAPE,   /* the file size is not a whole number of vectors */
    VS_ERR_MEMORY   /* out of memory */
} vs_status;

typedef struct {
    size_t id;      /* row number of the vector, starting at 0 */
    float score;    /* similarity, or distance for VS_EUCLIDEAN */
} vs_hit;

typedef struct {
    float *data;    /* count * dim values, row after row */
    float *norms;   /* length of each row, kept up to date by vs_add */
    size_t count;
    size_t dim;
    size_t capacity;
} vs_index;

/* Start an empty index for vectors of `dim` values. */
vs_status vs_init(vs_index *ix, size_t dim);

/* Copy one vector in. Its id is its position: the first is 0. */
vs_status vs_add(vs_index *ix, const float *vector);

/* Read a file of raw little-endian float32 values, `dim` per vector, into a new index. */
vs_status vs_load(vs_index *ix, const char *path, size_t dim);

/* Write the vectors to a file in the same format. */
vs_status vs_save(const vs_index *ix, const char *path);

/* Find the k closest vectors to `query`, best first. Returns how many were
   written to `hits` (fewer than k when the index is smaller). Ties go to the
   lower id. A zero vector has cosine similarity 0 with everything. */
size_t vs_search(const vs_index *ix, const float *query, size_t k, vs_metric metric, vs_hit *hits);

/* Release the memory. The index can be initialised again afterwards. */
void vs_free(vs_index *ix);

/* A short description of a status, for error messages. */
const char *vs_strerror(vs_status status);

#ifdef __cplusplus
}
#endif

#endif /* VECSEARCH_H */

#ifdef VECSEARCH_IMPLEMENTATION
#ifndef VECSEARCH_IMPLEMENTATION_DONE
#define VECSEARCH_IMPLEMENTATION_DONE

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float vs__dot(const float *a, const float *b, size_t n) {
    /* Four running sums let the compiler use SIMD without -ffast-math. */
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

static float vs__dist2(const float *a, const float *b, size_t n) {
    float s = 0;
    for (size_t i = 0; i < n; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

vs_status vs_init(vs_index *ix, size_t dim) {
    if (!ix || dim == 0) return VS_ERR_ARG;
    ix->data = NULL;
    ix->norms = NULL;
    ix->count = 0;
    ix->capacity = 0;
    ix->dim = dim;
    return VS_OK;
}

static vs_status vs__reserve(vs_index *ix, size_t capacity) {
    if (capacity <= ix->capacity) return VS_OK;
    if (capacity > SIZE_MAX / sizeof(float) / ix->dim) return VS_ERR_MEMORY;
    float *data = (float *)realloc(ix->data, capacity * ix->dim * sizeof(float));
    if (!data) return VS_ERR_MEMORY;
    ix->data = data;
    float *norms = (float *)realloc(ix->norms, capacity * sizeof(float));
    if (!norms) return VS_ERR_MEMORY;
    ix->norms = norms;
    ix->capacity = capacity;
    return VS_OK;
}

vs_status vs_add(vs_index *ix, const float *vector) {
    if (!ix || !vector || ix->dim == 0) return VS_ERR_ARG;
    if (ix->count == ix->capacity) {
        vs_status status = vs__reserve(ix, ix->capacity ? ix->capacity * 2 : 64);
        if (status != VS_OK) return status;
    }
    memcpy(ix->data + ix->count * ix->dim, vector, ix->dim * sizeof(float));
    ix->norms[ix->count] = sqrtf(vs__dot(vector, vector, ix->dim));
    ix->count++;
    return VS_OK;
}

/* Files are little-endian. On a big-endian machine the bytes are swapped. */
static int vs__big_endian(void) {
    const uint16_t one = 1;
    return *(const unsigned char *)&one == 0;
}

static void vs__swap(float *values, size_t n) {
    unsigned char *p = (unsigned char *)values;
    for (size_t i = 0; i < n; i++, p += 4) {
        unsigned char t = p[0]; p[0] = p[3]; p[3] = t;
        t = p[1]; p[1] = p[2]; p[2] = t;
    }
}

vs_status vs_load(vs_index *ix, const char *path, size_t dim) {
    vs_status status = vs_init(ix, dim);
    if (status != VS_OK) return status;
    if (!path) return VS_ERR_ARG;
    FILE *file = fopen(path, "rb");
    if (!file) return VS_ERR_OPEN;
    float *row = (float *)malloc(dim * sizeof(float));
    if (!row) {
        fclose(file);
        return VS_ERR_MEMORY;
    }
    for (;;) {
        size_t got = fread(row, sizeof(float), dim, file);
        if (got == 0 && feof(file)) {
            /* A file that ends partway through a float is also the wrong shape. */
            break;
        }
        if (got != dim) {
            status = ferror(file) ? VS_ERR_OPEN : VS_ERR_SHAPE;
            break;
        }
        if (vs__big_endian()) vs__swap(row, dim);
        status = vs_add(ix, row);
        if (status != VS_OK) break;
    }
    if (status == VS_OK) {
        long end = ftell(file);
        if (end >= 0 && (size_t)end % (dim * sizeof(float)) != 0) status = VS_ERR_SHAPE;
    }
    free(row);
    fclose(file);
    if (status != VS_OK) vs_free(ix);
    return status;
}

vs_status vs_save(const vs_index *ix, const char *path) {
    if (!ix || !path) return VS_ERR_ARG;
    FILE *file = fopen(path, "wb");
    if (!file) return VS_ERR_OPEN;
    vs_status status = VS_OK;
    if (!vs__big_endian()) {
        size_t total = ix->count * ix->dim;
        if (total && fwrite(ix->data, sizeof(float), total, file) != total) status = VS_ERR_OPEN;
    } else {
        float *row = (float *)malloc(ix->dim * sizeof(float));
        if (!row) status = VS_ERR_MEMORY;
        for (size_t i = 0; status == VS_OK && i < ix->count; i++) {
            memcpy(row, ix->data + i * ix->dim, ix->dim * sizeof(float));
            vs__swap(row, ix->dim);
            if (fwrite(row, sizeof(float), ix->dim, file) != ix->dim) status = VS_ERR_OPEN;
        }
        free(row);
    }
    if (fclose(file) != 0 && status == VS_OK) status = VS_ERR_OPEN;
    return status;
}

/* Is hit a worse result than hit b? Used to keep the worst of the best k on top of a heap. */
static int vs__worse(vs_hit a, vs_hit b, int lower_is_better) {
    if (a.score != b.score) return lower_is_better ? a.score > b.score : a.score < b.score;
    return a.id > b.id;
}

static void vs__sift_down(vs_hit *heap, size_t n, size_t i, int lower) {
    for (;;) {
        size_t worst = i, left = 2 * i + 1, right = left + 1;
        if (left < n && vs__worse(heap[left], heap[worst], lower)) worst = left;
        if (right < n && vs__worse(heap[right], heap[worst], lower)) worst = right;
        if (worst == i) return;
        vs_hit t = heap[i]; heap[i] = heap[worst]; heap[worst] = t;
        i = worst;
    }
}

size_t vs_search(const vs_index *ix, const float *query, size_t k, vs_metric metric, vs_hit *hits) {
    if (!ix || !query || !hits || k == 0 || ix->count == 0) return 0;
    const int lower = metric == VS_EUCLIDEAN;
    const float query_norm = metric == VS_COSINE ? sqrtf(vs__dot(query, query, ix->dim)) : 0.0f;
    size_t n = 0;
    for (size_t i = 0; i < ix->count; i++) {
        const float *row = ix->data + i * ix->dim;
        vs_hit hit;
        hit.id = i;
        if (metric == VS_EUCLIDEAN) {
            hit.score = sqrtf(vs__dist2(query, row, ix->dim));
        } else {
            hit.score = vs__dot(query, row, ix->dim);
            if (metric == VS_COSINE) {
                float scale = query_norm * ix->norms[i];
                hit.score = scale == 0.0f ? 0.0f : hit.score / scale;
            }
        }
        if (hit.score != hit.score) continue; /* skip NaN: it cannot be ranked */
        if (n < k) {
            /* Fill the heap, then order it once it is full. */
            hits[n++] = hit;
            if (n == k) {
                for (size_t j = n / 2; j-- > 0;) vs__sift_down(hits, n, j, lower);
            }
        } else if (vs__worse(hits[0], hit, lower)) {
            hits[0] = hit;
            vs__sift_down(hits, n, 0, lower);
        }
    }
    if (n < k) {
        for (size_t j = n / 2; j-- > 0;) vs__sift_down(hits, n, j, lower);
    }
    /* Heap sort: repeatedly move the worst to the end, leaving best first. */
    for (size_t end = n; end > 1; end--) {
        vs_hit t = hits[0]; hits[0] = hits[end - 1]; hits[end - 1] = t;
        vs__sift_down(hits, end - 1, 0, lower);
    }
    return n;
}

void vs_free(vs_index *ix) {
    if (!ix) return;
    free(ix->data);
    free(ix->norms);
    ix->data = NULL;
    ix->norms = NULL;
    ix->count = 0;
    ix->capacity = 0;
}

const char *vs_strerror(vs_status status) {
    switch (status) {
    case VS_OK: return "ok";
    case VS_ERR_ARG: return "a required argument is missing or the dimension is zero";
    case VS_ERR_OPEN: return "the file could not be opened, read or written";
    case VS_ERR_SHAPE: return "the file size is not a whole number of vectors of this dimension";
    case VS_ERR_MEMORY: return "out of memory";
    }
    return "unknown status";
}

#endif /* VECSEARCH_IMPLEMENTATION_DONE */
#endif /* VECSEARCH_IMPLEMENTATION */
