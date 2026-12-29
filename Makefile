CXX := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Werror -pedantic

.PHONY: all clean

all: cpp/cross_check

cpp/cross_check: cpp/cross_check.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f cpp/cross_check
