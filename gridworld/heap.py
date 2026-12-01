"""Part 2: implement a binary min-heap. YOU EDIT THIS FILE.

Store (priority, item) pairs in an array. Compare priorities, not items.
For index i, the children are 2*i + 1 and 2*i + 2, and the parent is
(i - 1) // 2. Each parent's priority must be at most its children's priorities.

Use your own heap; ready-made priority queues are not allowed. The autograder
checks correctness and the number of priority comparisons.
"""
from __future__ import annotations


class BinaryHeap:
    """A min-heap of ``(priority, item)`` pairs.

    TODO (Part 2a). Implement :meth:`push`, :meth:`pop` and :meth:`__len__`,
    keeping the pairs in ``self.data`` with the smallest priority at index 0.

    The autograder reads ``self.data`` directly and checks the invariant after
    every operation on long random sequences. It also counts comparisons and
    expects the amortised count to stay within a small multiple of ``log2 n``,
    so a re-sorted list is correct but will not fit the budget.
    """

    __slots__ = ("data",)

    def __init__(self):
        #: the heap array: a list of ``(priority, item)`` pairs
        self.data: list[tuple] = []

    def __len__(self) -> int:
       return len(self.data)

    def __bool__(self) -> bool:
        return len(self) > 0

    def push(self, priority, item) -> None:
       self.data.append((priority, item))
       i = len(self.data) - 1
       while i > 0:
            parent = (i-1) // 2
            if not self.data[i][0] < self.data[parent][0]:
                break
            self.data[i], self.data[parent] = (self.data[parent], self.data[i])
            i = parent


    def pop(self):
        if not self.data: raise IndexError("pop called on empty heap")
        smallest = self.data[0]
        last = self.data.pop()
        if self.data:
                self.data[0] = last 
                i = 0
                size = len(self.data)

                while True:
                    left = 2*i + 1
                    right = left + 1

                    if left >= size: break

                    smaller = left
                    if right < size:
                        if self.data[right][0] < self.data[left][0]:
                            smaller = right
                    
                    if not self.data[smaller][0] < self.data[i][0]: break

                    self.data[i], self.data[smaller] = (self.data[smaller], self.data[i])
                    i = smaller

        return smallest[1]

    # -- optional --------------------------------------------------------
    def peek(self):
        """The smallest priority without removing it.  Provided."""
        if not self.data:
            raise IndexError("peek from an empty heap")
        return self.data[0][0]
