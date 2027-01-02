# Usage: make [test|bench|clean]. Point INCLUDE at another directory to test a different skyjo.h.
INCLUDE ?= ..
BUILD := build
HEADER := $(INCLUDE)/skyjo.h

SLOP_CFLAGS := -std=c17 -Wall -Wextra -Werror -I$(INCLUDE)
SANITIZE := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all

TESTS := $(addprefix $(BUILD)/,test_deck_O2 test_deck_Os test_input test_endgame test_table test_table_wide test_table_O2 test_link)

test: $(TESTS)
	@set -e; for t in $(TESTS); do echo "== $$t"; $$t; done

$(BUILD):
	mkdir -p $@

$(BUILD)/%: %.c test.h $(HEADER) | $(BUILD)
	$(CC) $(SLOP_CFLAGS) $(SANITIZE) $< -o $@

# The same test with bigger hands, to cover non-default limits.
$(BUILD)/test_table_wide: test_table.c test.h $(HEADER) | $(BUILD)
	$(CC) $(SLOP_CFLAGS) $(SANITIZE) -DSKYJO_FINGER_MAX=20 $< -o $@

# Optimized without sanitizers, since undefined behavior can change with optimization.
$(BUILD)/%_O2: %.c test.h $(HEADER) | $(BUILD)
	$(CC) $(SLOP_CFLAGS) -O2 $< -o $@

$(BUILD)/%_Os: %.c test.h $(HEADER) | $(BUILD)
	$(CC) $(SLOP_CFLAGS) -Os $< -o $@

# Two files that both include skyjo.h must link together.
$(BUILD)/test_link: test_link_a.c test_link_b.c $(HEADER) | $(BUILD)
	$(CC) $(SLOP_CFLAGS) test_link_a.c test_link_b.c -o $@

$(BUILD)/bench: bench.c test.h $(HEADER) | $(BUILD)
	$(CC) $(SLOP_CFLAGS) -O2 $< -o $@

bench: $(BUILD)/bench
	$<

clean:
	rm -rf $(BUILD)

.PHONY: test bench clean
