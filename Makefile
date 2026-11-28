CC = cc
CFLAGS = -O3 -std=c11 -Wall -Wextra -Wpedantic -Werror
LDLIBS = -lm

.PHONY: all test clean
all: build/slm

build/slm: src/slm.c
	mkdir -p build
	$(CC) $(CFLAGS) src/slm.c -o $@ $(LDLIBS)

test: build/slm
	./build/slm selftest

clean:
	rm -f build/slm
