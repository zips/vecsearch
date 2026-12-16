CC ?= cc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror
SANITIZE ?= -g -fsanitize=address,undefined -fno-sanitize-recover=all

all: vecsearch

vecsearch: cli.c vecsearch.h ; $(CC) $(CFLAGS) -o $@ cli.c -lm

test_bin: test.c vecsearch.h ; $(CC) $(CFLAGS) $(SANITIZE) -o $@ test.c -lm

test: test_bin vecsearch ; ./test_bin && sh cli_test.sh

clean: ; rm -f vecsearch test_bin

.PHONY: all test clean
