/*
 * Counts lines, words and bytes of files named on the command line,
 * or of standard input if there are none, and prints a total.
 *
 * A word is a maximal run of bytes that are not white space.
 */

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

struct counts {
    unsigned long long lines;
    unsigned long long words;
    unsigned long long bytes;
};

static void counts_add(struct counts *total, const struct counts *part)
{
    total->lines += part->lines;
    total->words += part->words;
    total->bytes += part->bytes;
}

/* Reads a stream to its end. Returns 0 on success and -1 on a read error. */
static int count_stream(FILE *stream, struct counts *out)
{
    unsigned char buffer[1 << 16];
    struct counts c = {0, 0, 0};
    int in_word = 0;
    size_t got;

    while ((got = fread(buffer, 1, sizeof buffer, stream)) > 0) {
        c.bytes += got;
        for (size_t i = 0; i < got; i++) {
            unsigned char byte = buffer[i];
            if (byte == '\n') {
                c.lines++;
            }
            if (isspace(byte)) {
                in_word = 0;
            } else if (!in_word) {
                in_word = 1;
                c.words++;
            }
        }
    }
    if (ferror(stream)) {
        return -1;
    }
    *out = c;
    return 0;
}

static void print_counts(const struct counts *c, const char *label)
{
    printf("%8llu %8llu %8llu %s\n", c->lines, c->words, c->bytes, label);
}

int main(int argc, char **argv)
{
    struct counts total = {0, 0, 0};
    int failures = 0;

    if (argc < 2) {
        struct counts c;
        if (count_stream(stdin, &c) != 0) {
            fprintf(stderr, "%s: read error on standard input\n", argv[0]);
            return 1;
        }
        print_counts(&c, "");
        return 0;
    }

    for (int i = 1; i < argc; i++) {
        FILE *file = fopen(argv[i], "rb");
        if (file == NULL) {
            fprintf(stderr, "%s: %s: %s\n", argv[0], argv[i], strerror(errno));
            failures++;
            continue;
        }
        struct counts c;
        if (count_stream(file, &c) != 0) {
            fprintf(stderr, "%s: %s: read error\n", argv[0], argv[i]);
            failures++;
        } else {
            print_counts(&c, argv[i]);
            counts_add(&total, &c);
        }
        fclose(file);
    }

    if (argc > 2) {
        print_counts(&total, "total");
    }
    return failures == 0 ? 0 : 1;
}
