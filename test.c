/* Tests for vecsearch.h. Build and run with: make test */
#define VECSEARCH_IMPLEMENTATION
#include "vecsearch.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int checks = 0;

#define CHECK(condition)                                                        \
    do {                                                                        \
        checks++;                                                               \
        if (!(condition)) {                                                     \
            failures++;                                                         \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);         \
        }                                                                       \
    } while (0)

#define NEAR(a, b) (fabs((double)(a) - (double)(b)) < 1e-5)

/* A small repeatable random number generator, so failures can be reproduced. */
static unsigned long long seed = 42;
static float rnd(void) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((seed >> 40) & 0xFFFFFF) / (float)0x1000000 * 2.0f - 1.0f;
}

static void test_cosine_ranks_by_direction(void) {
    vs_index ix;
    CHECK(vs_init(&ix, 3) == VS_OK);
    const float rows[5][3] = {
        {1, 0, 0},     /* 0: same direction as the query */
        {10, 0.1f, 0}, /* 1: nearly the same direction, much longer */
        {0, 1, 0},     /* 2: at a right angle */
        {-1, 0, 0},    /* 3: opposite */
        {0, 0, 0},     /* 4: a zero vector */
    };
    for (int i = 0; i < 5; i++) CHECK(vs_add(&ix, rows[i]) == VS_OK);
    CHECK(ix.count == 5);

    const float query[3] = {2, 0, 0};
    vs_hit hits[5];
    CHECK(vs_search(&ix, query, 5, VS_COSINE, hits) == 5);
    CHECK(hits[0].id == 0 && NEAR(hits[0].score, 1.0));
    CHECK(hits[1].id == 1 && hits[1].score > 0.99f && hits[1].score < 1.0f);
    CHECK(hits[2].id == 2 && NEAR(hits[2].score, 0.0));
    CHECK(hits[3].id == 4 && NEAR(hits[3].score, 0.0)); /* zero vector: similarity 0, after id 2 */
    CHECK(hits[4].id == 3 && NEAR(hits[4].score, -1.0));
    vs_free(&ix);
}

static void test_dot_and_euclidean(void) {
    vs_index ix;
    vs_init(&ix, 2);
    const float rows[4][2] = {{1, 1}, {5, 5}, {0, 3}, {-2, -2}};
    for (int i = 0; i < 4; i++) vs_add(&ix, rows[i]);
    const float query[2] = {1, 1};
    vs_hit hits[4];

    CHECK(vs_search(&ix, query, 2, VS_DOT, hits) == 2);
    CHECK(hits[0].id == 1 && NEAR(hits[0].score, 10.0)); /* the long vector wins on dot product */
    CHECK(hits[1].id == 2 && NEAR(hits[1].score, 3.0));

    CHECK(vs_search(&ix, query, 4, VS_EUCLIDEAN, hits) == 4);
    CHECK(hits[0].id == 0 && NEAR(hits[0].score, 0.0)); /* distance: lower is closer */
    CHECK(hits[1].id == 2 && NEAR(hits[1].score, sqrt(5.0)));
    CHECK(hits[2].id == 3 && NEAR(hits[2].score, sqrt(18.0)));
    CHECK(hits[3].id == 1 && NEAR(hits[3].score, sqrt(32.0)));
    vs_free(&ix);
}

static void test_k_larger_than_index_and_empty_cases(void) {
    vs_index ix;
    vs_init(&ix, 2);
    const float a[2] = {1, 0}, b[2] = {0, 1};
    vs_hit hits[8];
    CHECK(vs_search(&ix, a, 3, VS_COSINE, hits) == 0); /* empty index */
    vs_add(&ix, a);
    vs_add(&ix, b);
    CHECK(vs_search(&ix, a, 8, VS_COSINE, hits) == 2);
    CHECK(hits[0].id == 0 && hits[1].id == 1);
    CHECK(vs_search(&ix, a, 0, VS_COSINE, hits) == 0);
    CHECK(vs_search(&ix, NULL, 1, VS_COSINE, hits) == 0);
    CHECK(vs_search(&ix, a, 1, VS_COSINE, NULL) == 0);
    CHECK(vs_search(NULL, a, 1, VS_COSINE, hits) == 0);
    vs_free(&ix);
    vs_free(&ix); /* freeing twice is harmless */
    vs_free(NULL);
}

static void test_ties_go_to_the_lower_id(void) {
    vs_index ix;
    vs_init(&ix, 2);
    const float same[2] = {3, 4};
    for (int i = 0; i < 9; i++) vs_add(&ix, same);
    vs_hit hits[4];
    CHECK(vs_search(&ix, same, 4, VS_COSINE, hits) == 4);
    for (size_t i = 0; i < 4; i++) CHECK(hits[i].id == i);
    CHECK(vs_search(&ix, same, 4, VS_EUCLIDEAN, hits) == 4);
    for (size_t i = 0; i < 4; i++) CHECK(hits[i].id == i);
    vs_free(&ix);
}

static void test_nan_vectors_are_skipped(void) {
    vs_index ix;
    vs_init(&ix, 2);
    const float good[2] = {1, 0}, bad[2] = {NAN, 0};
    vs_add(&ix, bad);
    vs_add(&ix, good);
    vs_hit hits[2];
    CHECK(vs_search(&ix, good, 2, VS_COSINE, hits) == 1);
    CHECK(hits[0].id == 1);
    vs_free(&ix);
}

static int by_score_desc(const void *a, const void *b) {
    const vs_hit *x = (const vs_hit *)a, *y = (const vs_hit *)b;
    if (x->score != y->score) return x->score < y->score ? 1 : -1;
    return x->id < y->id ? -1 : x->id > y->id;
}

/* The heap must agree with the obvious method: score everything, sort, take the top k. */
static void test_matches_a_full_sort_on_random_data(void) {
    enum { N = 2000, DIM = 37 };
    vs_index ix;
    vs_init(&ix, DIM);
    float row[DIM];
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < DIM; j++) row[j] = rnd();
        CHECK(vs_add(&ix, row) == VS_OK);
    }
    CHECK(ix.count == N && ix.capacity >= N);
    vs_hit *all = (vs_hit *)malloc(N * sizeof(vs_hit));
    vs_hit *top = (vs_hit *)malloc(N * sizeof(vs_hit));
    const vs_metric metrics[3] = {VS_COSINE, VS_DOT, VS_EUCLIDEAN};
    const size_t ks[5] = {1, 2, 10, 137, N};
    for (int round = 0; round < 4; round++) {
        float query[DIM];
        for (int j = 0; j < DIM; j++) query[j] = rnd();
        for (int m = 0; m < 3; m++) {
            CHECK(vs_search(&ix, query, N, metrics[m], all) == N); /* every score, in order */
            if (metrics[m] != VS_EUCLIDEAN) {
                vs_hit *sorted = (vs_hit *)malloc(N * sizeof(vs_hit));
                memcpy(sorted, all, N * sizeof(vs_hit));
                qsort(sorted, N, sizeof(vs_hit), by_score_desc);
                CHECK(memcmp(sorted, all, N * sizeof(vs_hit)) == 0);
                free(sorted);
            } else {
                for (int i = 1; i < N; i++) CHECK(all[i - 1].score <= all[i].score);
            }
            for (int q = 0; q < 5; q++) {
                size_t got = vs_search(&ix, query, ks[q], metrics[m], top);
                CHECK(got == ks[q]);
                int same = 1;
                for (size_t i = 0; i < got; i++) same = same && top[i].id == all[i].id && top[i].score == all[i].score;
                CHECK(same);
            }
        }
    }
    free(all);
    free(top);
    vs_free(&ix);
}

static void test_save_and_load_round_trip(void) {
    const char *path = "vecsearch_test.f32";
    vs_index ix, back;
    vs_init(&ix, 5);
    float row[5];
    for (int i = 0; i < 300; i++) {
        for (int j = 0; j < 5; j++) row[j] = rnd();
        vs_add(&ix, row);
    }
    CHECK(vs_save(&ix, path) == VS_OK);
    CHECK(vs_load(&back, path, 5) == VS_OK);
    CHECK(back.count == 300 && back.dim == 5);
    CHECK(memcmp(ix.data, back.data, 300 * 5 * sizeof(float)) == 0);
    CHECK(memcmp(ix.norms, back.norms, 300 * sizeof(float)) == 0);
    vs_free(&back);

    /* The same bytes read with the wrong dimension are refused, not misread. */
    CHECK(vs_load(&back, path, 7) == VS_ERR_SHAPE);
    CHECK(back.data == NULL && back.count == 0);
    /* 1500 values is also 3 vectors of 500. */
    CHECK(vs_load(&back, path, 500) == VS_OK && back.count == 3);
    vs_free(&back);

    /* A file cut off in the middle of a value. */
    FILE *file = fopen(path, "ab");
    fputc(7, file);
    fclose(file);
    CHECK(vs_load(&back, path, 5) == VS_ERR_SHAPE);

    /* An empty file is an empty index. */
    file = fopen(path, "wb");
    fclose(file);
    CHECK(vs_load(&back, path, 5) == VS_OK && back.count == 0);
    vs_free(&back);
    remove(path);
    vs_free(&ix);
}

static void test_errors(void) {
    vs_index ix;
    const float v[1] = {1};
    CHECK(vs_init(NULL, 3) == VS_ERR_ARG);
    CHECK(vs_init(&ix, 0) == VS_ERR_ARG);
    CHECK(vs_init(&ix, 1) == VS_OK);
    CHECK(vs_add(&ix, NULL) == VS_ERR_ARG);
    CHECK(vs_add(NULL, v) == VS_ERR_ARG);
    CHECK(vs_load(&ix, "no/such/file.f32", 4) == VS_ERR_OPEN);
    CHECK(vs_load(&ix, NULL, 4) == VS_ERR_ARG);
    CHECK(vs_load(&ix, "x.f32", 0) == VS_ERR_ARG);
    CHECK(vs_save(&ix, "no/such/dir/out.f32") == VS_ERR_OPEN);
    CHECK(vs_save(NULL, "x.f32") == VS_ERR_ARG);
    for (int s = VS_OK; s <= VS_ERR_MEMORY; s++) CHECK(strlen(vs_strerror((vs_status)s)) > 1);
    CHECK(strcmp(vs_strerror((vs_status)99), "unknown status") == 0);
    CHECK(strcmp(VECSEARCH_VERSION, "0.1.0") == 0);
}

int main(void) {
    test_cosine_ranks_by_direction();
    test_dot_and_euclidean();
    test_k_larger_than_index_and_empty_cases();
    test_ties_go_to_the_lower_id();
    test_nan_vectors_are_skipped();
    test_matches_a_full_sort_on_random_data();
    test_save_and_load_round_trip();
    test_errors();
    printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
