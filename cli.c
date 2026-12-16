/* vecsearch - search a file of embeddings from the command line. */
#define VECSEARCH_IMPLEMENTATION
#include "vecsearch.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *USAGE =
    "usage: vecsearch FILE --dim N (--query FILE | --row I | --stdin) [-k K] [--metric M]\n"
    "       vecsearch FILE --dim N --info\n"
    "\n"
    "FILE holds raw little-endian float32 values, N per vector.\n"
    "\n"
    "  --query FILE   the query vector, in the same raw format\n"
    "  --row I        use row I of FILE as the query (\"more like this one\")\n"
    "  --stdin        read the query as N numbers in text from standard input\n"
    "  -k K           how many results to print (default 10)\n"
    "  --metric M     cosine (default), dot or euclidean\n"
    "  --info         print the number of vectors and stop\n"
    "\n"
    "Prints one result per line: row number, a tab, the score.\n";

static int fail(const char *message, const char *detail) {
    fprintf(stderr, "vecsearch: %s%s%s\n", message, detail ? ": " : "", detail ? detail : "");
    return 1;
}

/* Parse a whole non-negative number; returns 0 if the text is anything else. */
static int parse_size(const char *text, size_t *out) {
    char *end;
    errno = 0;
    if (!text || *text == '\0' || *text == '-') return 0;
    unsigned long long value = strtoull(text, &end, 10);
    if (errno || *end != '\0') return 0;
    *out = (size_t)value;
    return 1;
}

int main(int argc, char **argv) {
    const char *path = NULL, *query_path = NULL;
    size_t dim = 0, k = 10, row = 0;
    int have_row = 0, from_stdin = 0, info = 0;
    vs_metric metric = VS_COSINE;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *value = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            fputs(USAGE, stdout);
            return 0;
        } else if (!strcmp(arg, "--version")) {
            puts("vecsearch " VECSEARCH_VERSION);
            return 0;
        } else if (!strcmp(arg, "--info")) {
            info = 1;
        } else if (!strcmp(arg, "--stdin")) {
            from_stdin = 1;
        } else if (!strcmp(arg, "--dim")) {
            if (!parse_size(value, &dim) || dim == 0) return fail("--dim needs a number above zero", NULL) + 1;
            i++;
        } else if (!strcmp(arg, "-k")) {
            if (!parse_size(value, &k) || k == 0) return fail("-k needs a number above zero", NULL) + 1;
            i++;
        } else if (!strcmp(arg, "--row")) {
            if (!parse_size(value, &row)) return fail("--row needs a row number", NULL) + 1;
            have_row = 1;
            i++;
        } else if (!strcmp(arg, "--query")) {
            if (!value) return fail("--query needs a file", NULL) + 1;
            query_path = value;
            i++;
        } else if (!strcmp(arg, "--metric")) {
            if (value && !strcmp(value, "cosine")) metric = VS_COSINE;
            else if (value && !strcmp(value, "dot")) metric = VS_DOT;
            else if (value && !strcmp(value, "euclidean")) metric = VS_EUCLIDEAN;
            else return fail("--metric must be cosine, dot or euclidean", NULL) + 1;
            i++;
        } else if (arg[0] == '-' && arg[1] != '\0') {
            return fail("unknown option", arg) + 1;
        } else if (!path) {
            path = arg;
        } else {
            return fail("only one FILE can be given, got a second", arg) + 1;
        }
    }
    if (!path || dim == 0) {
        fputs(USAGE, stderr);
        return 2;
    }
    if (!info && (query_path != NULL) + have_row + from_stdin != 1) {
        return fail("give exactly one of --query, --row and --stdin", NULL) + 1;
    }

    vs_index ix;
    vs_status status = vs_load(&ix, path, dim);
    if (status != VS_OK) return fail(path, vs_strerror(status));
    if (info) {
        printf("%zu vectors of %zu values\n", ix.count, ix.dim);
        vs_free(&ix);
        return 0;
    }

    int code = 0;
    float *query = (float *)malloc(dim * sizeof(float));
    vs_hit *hits = (vs_hit *)malloc((k < ix.count ? k : ix.count + 1) * sizeof(vs_hit));
    if (!query || !hits) {
        code = fail("out of memory", NULL);
    } else if (have_row) {
        if (row >= ix.count) code = fail("--row is past the last vector in", path);
        else memcpy(query, ix.data + row * dim, dim * sizeof(float));
    } else if (from_stdin) {
        for (size_t i = 0; i < dim && !code; i++) {
            if (scanf("%f", &query[i]) != 1) code = fail("standard input does not hold --dim numbers", NULL);
        }
    } else {
        vs_index q;
        status = vs_load(&q, query_path, dim);
        if (status != VS_OK) {
            code = fail(query_path, vs_strerror(status));
        } else {
            if (q.count != 1) code = fail("the query file must hold exactly one vector", query_path);
            else memcpy(query, q.data, dim * sizeof(float));
            vs_free(&q);
        }
    }
    if (!code) {
        size_t n = vs_search(&ix, query, k < ix.count ? k : ix.count, metric, hits);
        for (size_t i = 0; i < n; i++) printf("%zu\t%.6f\n", hits[i].id, hits[i].score);
    }
    free(query);
    free(hits);
    vs_free(&ix);
    return code;
}
