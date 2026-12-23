CC = cc
CFLAGS = -Wall -Wextra -fPIC

UNAME := $(shell uname -s)
ifeq ($(UNAME), Darwin)
	LIB = liblinreg.dylib
else
	LIB = liblinreg.so
endif

$(LIB): linreg.c linreg.h
	$(CC) $(CFLAGS) -shared linreg.c -o $(LIB) -lm
	@echo "Built $(LIB)"

clean:
	rm -f $(LIB)
	@echo "Removed $(LIB)"

.PHONY: clean
