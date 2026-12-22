CC      := gcc
CFLAGS  := -O3 -mcpu=cortex-a73 -mno-outline-atomics -Wall -Wextra -fopenmp -Ikernels
LDFLAGS := -lm

KERNELS := kernels/q4k_scalar.c kernels/q4k_ggml_ref.c kernels/q4k_neon_v1.c kernels/q4k_neon_v2.c

.PHONY: all bench sweep bw asm plot clean

all: bench/q4k_bench bench/bw_bench

bench/q4k_bench: bench/q4k_bench.c $(KERNELS) kernels/q4k_common.h
	$(CC) $(CFLAGS) bench/q4k_bench.c $(KERNELS) -o $@ $(LDFLAGS)

bench/bw_bench: bench/bw_bench.c
	$(CC) $(CFLAGS) $< -o $@

bench: bench/q4k_bench
	taskset -c 4-7 ./bench/q4k_bench 4 10.19 static 4xA73

sweep: bench/q4k_bench
	taskset -c 4   ./bench/q4k_bench 1 8.59  static  1xA73
	taskset -c 4-7 ./bench/q4k_bench 4 10.19 static  4xA73        --append
	taskset -c 2-7 ./bench/q4k_bench 6 10.19 static  4xA73+2xA53  --append
	taskset -c 2-7 ./bench/q4k_bench 6 10.19 dynamic 4xA73+2xA53  --append
	taskset -c 0-7 ./bench/q4k_bench 8 11.47 static  4xA73+4xA53  --append
	taskset -c 0-7 ./bench/q4k_bench 8 11.47 dynamic 4xA73+4xA53  --append

bw: bench/bw_bench
	taskset -c 4-7 ./bench/bw_bench 4

plot:
	python3 tools/plot_svg.py

asm: $(KERNELS)
	@for f in $(KERNELS); do \
		obj="/tmp/$$(basename $$f .c).o"; \
		$(CC) $(CFLAGS) -c $$f -o $$obj; \
		echo "=== $$f ==="; \
		objdump -d $$obj; \
		rm -f $$obj; \
	done

clean:
	rm -f bench/q4k_bench bench/bw_bench results.csv
