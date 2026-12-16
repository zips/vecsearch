#!/bin/sh
# End-to-end checks of the vecsearch command. Run by: make test
set -u
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
failed=0
tab=$(printf '\t')

expect() { # expect NAME WANT GOT
    if [ "$2" != "$3" ]; then
        printf 'FAIL %s\n  want: %s\n  got:  %s\n' "$1" "$2" "$3"
        failed=1
    fi
}

# Four vectors of two values each: (1,0) (0,1) (-1,0) (2,2). Written byte by byte as little-endian float32.
f() { # float32 bytes for the handful of values used here
    case "$1" in
    0) printf '\000\000\000\000' ;;
    1) printf '\000\000\200\077' ;;
    -1) printf '\000\000\200\277' ;;
    2) printf '\000\000\000\100' ;;
    esac
}
{ f 1; f 0; f 0; f 1; f -1; f 0; f 2; f 2; } > "$dir/index.f32"
{ f 1; f 0; } > "$dir/query.f32"

expect "info" "4 vectors of 2 values" "$(./vecsearch "$dir/index.f32" --dim 2 --info)"
expect "cosine from a file" "0${tab}1.000000
3${tab}0.707107" "$(./vecsearch "$dir/index.f32" --dim 2 --query "$dir/query.f32" -k 2)"
expect "more like row 3, by dot product" "3${tab}8.000000
0${tab}2.000000
1${tab}2.000000
2${tab}-2.000000" "$(./vecsearch "$dir/index.f32" --dim 2 --row 3 --metric dot)"
expect "query on standard input, by distance" "1${tab}0.000000
0${tab}1.414214" "$(echo '0 1' | ./vecsearch "$dir/index.f32" --dim 2 --stdin --metric euclidean -k 2)"
expect "version" "vecsearch 0.1.0" "$(./vecsearch --version)"

code() { "$@" >/dev/null 2>&1; echo $?; }
expect "wrong dimension is an error" 1 "$(code ./vecsearch "$dir/index.f32" --dim 3 --row 0)"
expect "missing file is an error" 1 "$(code ./vecsearch "$dir/none.f32" --dim 2 --row 0)"
expect "row past the end is an error" 1 "$(code ./vecsearch "$dir/index.f32" --dim 2 --row 4)"
expect "query file with two vectors is an error" 1 "$(code ./vecsearch "$dir/index.f32" --dim 1 --query "$dir/query.f32")"
expect "too few numbers on standard input" 1 "$(echo '1' | code ./vecsearch "$dir/index.f32" --dim 2 --stdin)"
expect "no query is a usage error" 2 "$(code ./vecsearch "$dir/index.f32" --dim 2)"
expect "two queries is a usage error" 2 "$(code ./vecsearch "$dir/index.f32" --dim 2 --row 0 --stdin)"
expect "no arguments is a usage error" 2 "$(code ./vecsearch)"
expect "bad metric is a usage error" 2 "$(code ./vecsearch "$dir/index.f32" --dim 2 --row 0 --metric fast)"
expect "bad number is a usage error" 2 "$(code ./vecsearch "$dir/index.f32" --dim two --row 0)"
expect "unknown option is a usage error" 2 "$(code ./vecsearch "$dir/index.f32" --dim 2 --row 0 --fast)"
expect "help succeeds" 0 "$(code ./vecsearch --help)"

if [ "$failed" = 0 ]; then echo "command checks passed"; fi
exit "$failed"
