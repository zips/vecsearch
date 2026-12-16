# vecsearch

[![CI](https://github.com/zips/vecsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/vecsearch/actions/workflows/ci.yml)

Nearest-neighbour search over embeddings, in one C header.

You have a few thousand to a few hundred thousand embedding vectors and want the closest ones to a query. That does not need a vector database. vecsearch compares the query with every vector and keeps the best k: exact results, no index to build, nothing to tune. One header file, C99, no dependencies. It also builds as a small command-line tool.

```c
#define VECSEARCH_IMPLEMENTATION
#include "vecsearch.h"

vs_index ix;
vs_load(&ix, "embeddings.f32", 384);            /* rows of 384 float32 values */

vs_hit hits[5];
size_t n = vs_search(&ix, query, 5, VS_COSINE, hits);
for (size_t i = 0; i < n; i++)
    printf("%zu  %f\n", hits[i].id, hits[i].score);

vs_free(&ix);
```

## Install

Copy `vecsearch.h` into your project. In exactly one `.c` file, write `#define VECSEARCH_IMPLEMENTATION` before the include; everywhere else include it plainly. Link with `-lm`. It also compiles as C++.

For the command-line tool:

```bash
git clone https://github.com/zips/vecsearch && cd vecsearch
make            # builds ./vecsearch
make test
```

## The library

| Function | What it does |
| --- | --- |
| `vs_init(&ix, dim)` | Start an empty index for vectors of `dim` values |
| `vs_add(&ix, vector)` | Copy one vector in. Its id is its position, starting at 0 |
| `vs_load(&ix, path, dim)` | Read a file of raw float32 values into a new index |
| `vs_save(&ix, path)` | Write the vectors back out in the same format |
| `vs_search(&ix, query, k, metric, hits)` | Fill `hits` with the k closest, best first. Returns how many |
| `vs_free(&ix)` | Release the memory |
| `vs_strerror(status)` | A readable message for an error code |

Metrics: `VS_COSINE` (the usual choice for text embeddings), `VS_DOT`, and `VS_EUCLIDEAN`, where the score is a distance and lower is closer.

Functions that can fail return a `vs_status`. `VS_OK` is zero.

## The file format

Raw little-endian float32 values, one vector after another, no header. That is what NumPy writes:

```python
embeddings.astype("<f4").tofile("embeddings.f32")     # shape (count, dim)
```

A file whose size is not a whole number of vectors is refused, so a wrong `dim` is caught instead of returning nonsense.

## The command

```console
$ vecsearch embeddings.f32 --dim 384 --info
12000 vectors of 384 values

$ vecsearch embeddings.f32 --dim 384 --query question.f32 -k 3
8841    0.812340
112    0.790022
5310    0.771954

$ vecsearch embeddings.f32 --dim 384 --row 112 -k 5          # more like row 112
$ vecsearch embeddings.f32 --dim 384 --stdin --metric dot < query.txt
```

Each line is a row number, a tab and the score, ready for `cut`, `awk` or a join against your documents.

## Good to know

- Results are exact. Ties go to the lower row number, so output is the same on every run.
- A zero vector has cosine similarity 0 with everything. Vectors containing NaN are skipped.
- Vector lengths are computed once when a vector is added, so a cosine search costs one dot product per vector.
- The tests check the top-k selection against a full sort on random data, and run under AddressSanitizer and UndefinedBehaviorSanitizer with both gcc and clang.

## Limits

- It is a full scan: time grows in step with the number of vectors. Past a few hundred thousand vectors, or for many queries a second, use an approximate index such as HNSW.
- Everything is held in memory as float32. A million vectors of 768 values is about 3 GB.
- One query at a time, on one thread.
- Vectors can be added but not removed or changed.

MIT licensed.
