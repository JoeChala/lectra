"""Questions written before the confidence rule was run on them.

Keep these unchanged when tuning, so they remain a fair test.
"""

from lectra.evaluation.retrieval_cases import RetrievalCase

NEW_RETRIEVAL_CASES: list[RetrievalCase] = [
    RetrievalCase(
        query="Which scheduling policies include round robin and SJF?",
        relevant_chunk_ids=("os-scheduling",),
        topic="cpu_scheduling",
        query_type="exact_terminology",
    ),
    RetrievalCase(
        query="What are mutexes and semaphores used for?",
        relevant_chunk_ids=("os-synchronization",),
        topic="synchronization",
        query_type="exact_terminology",
    ),
    RetrievalCase(
        query="How are FIFO and LRU used in an operating system?",
        relevant_chunk_ids=("os-page-replacement",),
        topic="page_replacement",
        query_type="exact_terminology",
    ),
    RetrievalCase(
        query="What is circular waiting?",
        relevant_chunk_ids=("os-deadlocks",),
        topic="deadlocks",
        query_type="exact_terminology",
    ),
    RetrievalCase(
        query="What metadata does a file system maintain?",
        relevant_chunk_ids=("os-file-system",),
        topic="file_systems",
        query_type="exact_terminology",
    ),
    RetrievalCase(
        query="What is a race condition?",
        relevant_chunk_ids=("os-synchronization",),
        topic="synchronization",
        query_type="exact_terminology",
    ),
    RetrievalCase(
        query="Why is a program sitting on disk not the same thing as a process?",
        relevant_chunk_ids=("os-processes",),
        topic="processes",
        query_type="conceptual",
    ),
    RetrievalCase(
        query="Why do threads in the same process find it easy to share data?",
        relevant_chunk_ids=("os-threads",),
        topic="threads",
        query_type="conceptual",
    ),
    RetrievalCase(
        query=(
            "Why can two programs that each hold something the other "
            "needs get stuck forever?"
        ),
        relevant_chunk_ids=("os-deadlocks",),
        topic="deadlocks",
        query_type="conceptual",
    ),
    RetrievalCase(
        query=(
            "Why does dividing memory into equal-sized pieces make it "
            "easier to place a program in RAM?"
        ),
        relevant_chunk_ids=("os-paging",),
        topic="paging",
        query_type="conceptual",
    ),
    RetrievalCase(
        query="Why does the CPU need a policy for picking what runs next?",
        relevant_chunk_ids=("os-scheduling",),
        topic="cpu_scheduling",
        query_type="conceptual",
    ),
    RetrievalCase(
        query="Why doesn't all of a program have to be in RAM while it runs?",
        relevant_chunk_ids=("os-virtual-memory",),
        topic="virtual_memory",
        query_type="conceptual",
    ),
    RetrievalCase(
        query="What does the OS keep track of for each running program?",
        relevant_chunk_ids=("os-processes",),
        topic="processes",
        query_type="paraphrase",
    ),
    RetrievalCase(
        query="Which part of the OS lets me create, read and delete files?",
        relevant_chunk_ids=("os-file-system",),
        topic="file_systems",
        query_type="paraphrase",
    ),
    RetrievalCase(
        query="How does the OS pause one thread and pick up another where it left off?",
        relevant_chunk_ids=("os-context-switching",),
        topic="context_switching",
        query_type="paraphrase",
    ),
    RetrievalCase(
        query="How do you stop two threads from changing the same variable at once?",
        relevant_chunk_ids=("os-synchronization",),
        topic="synchronization",
        query_type="paraphrase",
    ),
    RetrievalCase(
        query="What happens if there is no free frame left for a new page?",
        relevant_chunk_ids=("os-page-replacement",),
        topic="page_replacement",
        query_type="paraphrase",
    ),
    RetrievalCase(
        query="How is a program's memory split up so that it fits into frames?",
        relevant_chunk_ids=("os-paging",),
        topic="paging",
        query_type="paraphrase",
    ),
    RetrievalCase(
        query="How can my laptop run a game that needs more RAM than it has?",
        relevant_chunk_ids=("os-virtual-memory",),
        topic="virtual_memory",
        query_type="terminology_mismatch",
    ),
    RetrievalCase(
        query=(
            "What is it called when apps freeze because they are all "
            "waiting on each other?"
        ),
        relevant_chunk_ids=("os-deadlocks",),
        topic="deadlocks",
        query_type="terminology_mismatch",
    ),
    RetrievalCase(
        query="How does the computer take turns between apps so they all get a go?",
        relevant_chunk_ids=("os-scheduling",),
        topic="cpu_scheduling",
        query_type="terminology_mismatch",
    ),
    RetrievalCase(
        query=(
            "How does the computer remember where it was when it jumps between tasks?"
        ),
        relevant_chunk_ids=("os-context-switching",),
        topic="context_switching",
        query_type="terminology_mismatch",
    ),
    RetrievalCase(
        query="What are the lightweight workers inside a single app called?",
        relevant_chunk_ids=("os-threads",),
        topic="threads",
        query_type="terminology_mismatch",
    ),
    RetrievalCase(
        query="What gets kicked out when RAM is full?",
        relevant_chunk_ids=("os-page-replacement",),
        topic="page_replacement",
        query_type="terminology_mismatch",
    ),
    RetrievalCase(
        query="Do threads get their own memory like processes do?",
        relevant_chunk_ids=(
            "os-threads",
            "os-processes",
        ),
        topic="threads",
        query_type="confusable",
    ),
    RetrievalCase(
        query="Is a page the same thing as a frame?",
        relevant_chunk_ids=("os-paging",),
        topic="paging",
        query_type="confusable",
    ),
    RetrievalCase(
        query=(
            "Does a context switch choose which process runs next, or "
            "does the scheduler?"
        ),
        relevant_chunk_ids=(
            "os-context-switching",
            "os-scheduling",
        ),
        topic="context_switching",
        query_type="confusable",
    ),
    RetrievalCase(
        query="Can using mutexes to protect shared resources lead to a deadlock?",
        relevant_chunk_ids=(
            "os-synchronization",
            "os-deadlocks",
        ),
        topic="synchronization",
        query_type="confusable",
    ),
    RetrievalCase(
        query="Is LRU a CPU scheduling policy or a page replacement algorithm?",
        relevant_chunk_ids=(
            "os-page-replacement",
            "os-scheduling",
        ),
        topic="page_replacement",
        query_type="confusable",
    ),
    RetrievalCase(
        query=(
            "When virtual memory runs out of physical space, what "
            "decides which page leaves?"
        ),
        relevant_chunk_ids=(
            "os-page-replacement",
            "os-virtual-memory",
        ),
        topic="page_replacement",
        query_type="confusable",
    ),
    RetrievalCase(
        query=("Which scheduling algorithm is most efficient and for which cases?"),
        relevant_chunk_ids=("os-scheduling",),
        topic="cpu_scheduling",
        query_type="paraphrase",
    ),
]
