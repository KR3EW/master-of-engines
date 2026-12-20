/*
 * A singly linked list of integers with insertion in sorted order,
 * removal by value and in-place reversal.
 *
 * Every function that allocates reports failure to the caller instead
 * of aborting, and list_free() releases everything.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

struct node {
    int value;
    struct node *next;
};

struct list {
    struct node *head;
    size_t length;
};

void list_init(struct list *list)
{
    list->head = NULL;
    list->length = 0;
}

/* Inserts a value so that the list stays in ascending order. */
bool list_insert_sorted(struct list *list, int value)
{
    struct node *fresh = malloc(sizeof *fresh);
    if (fresh == NULL) {
        return false;
    }
    fresh->value = value;

    /* Walk a pointer to the link that has to change, not to the node. */
    struct node **link = &list->head;
    while (*link != NULL && (*link)->value < value) {
        link = &(*link)->next;
    }
    fresh->next = *link;
    *link = fresh;
    list->length++;
    return true;
}

/* Removes the first node with the given value. Returns false if there is none. */
bool list_remove(struct list *list, int value)
{
    struct node **link = &list->head;
    while (*link != NULL) {
        if ((*link)->value == value) {
            struct node *victim = *link;
            *link = victim->next;
            free(victim);
            list->length--;
            return true;
        }
        link = &(*link)->next;
    }
    return false;
}

void list_reverse(struct list *list)
{
    struct node *previous = NULL;
    struct node *current = list->head;
    while (current != NULL) {
        struct node *next = current->next;
        current->next = previous;
        previous = current;
        current = next;
    }
    list->head = previous;
}

bool list_contains(const struct list *list, int value)
{
    for (const struct node *n = list->head; n != NULL; n = n->next) {
        if (n->value == value) {
            return true;
        }
    }
    return false;
}

void list_print(const struct list *list, FILE *out)
{
    fputc('[', out);
    for (const struct node *n = list->head; n != NULL; n = n->next) {
        fprintf(out, n->next != NULL ? "%d, " : "%d", n->value);
    }
    fprintf(out, "] (%zu)\n", list->length);
}

void list_free(struct list *list)
{
    struct node *current = list->head;
    while (current != NULL) {
        struct node *next = current->next;
        free(current);
        current = next;
    }
    list_init(list);
}

int main(void)
{
    static const int input[] = {42, 7, 19, 7, -3, 100, 0};
    struct list list;
    list_init(&list);

    for (size_t i = 0; i < sizeof input / sizeof input[0]; i++) {
        if (!list_insert_sorted(&list, input[i])) {
            fputs("out of memory\n", stderr);
            list_free(&list);
            return EXIT_FAILURE;
        }
    }
    list_print(&list, stdout);          /* [-3, 0, 7, 7, 19, 42, 100] (7) */

    list_remove(&list, 7);
    list_remove(&list, 5);              /* not present, no effect */
    list_print(&list, stdout);          /* [-3, 0, 7, 19, 42, 100] (6) */

    list_reverse(&list);
    list_print(&list, stdout);          /* [100, 42, 19, 7, 0, -3] (6) */

    printf("contains 19: %s\n", list_contains(&list, 19) ? "yes" : "no");
    list_free(&list);
    return EXIT_SUCCESS;
}
