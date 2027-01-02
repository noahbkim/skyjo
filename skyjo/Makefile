CFLAGS := -std=c17 -Wall -Wextra -Werror -Wmissing-prototypes

check:
	$(CC) $(CFLAGS) -fsyntax-only -include skyjo.h -include skyjo.h -x c /dev/null

test: check
	$(MAKE) -C slop

.PHONY: check test
