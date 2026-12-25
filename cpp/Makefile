CXX := clang
CXXFLAGS := -std=c17 -Wall -Wextra -O2 -fPIC
AR := ar
ARFLAGS := rcs
BUILD := build

all: $(BUILD)/libskyjo.a $(BUILD)/libskyjo.o

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: %.c | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

SOURCES = $(wildcard *.c)
OBJECTS = $(SOURCES:%.c=$(BUILD)/%.o)

-include $(OBJECTS:%.o=%.d)

$(BUILD)/libskyjo.a: $(OBJECTS)
	$(AR) $(ARFLAGS) $@ $^

$(BUILD)/libskyjo.o: $(OBJECTS)
	$(CXX) -shared -o $@ $^

clean:
	rm -rf $(BUILD)

.PHONY: all clean
