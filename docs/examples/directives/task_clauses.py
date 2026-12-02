from omp4py import *


@omp
def clauses():
    seen = []
    with omp("parallel num_threads(4)"):
        with omp("single"):
            me = omp_get_thread_num()
            with omp("task if(False)"):                  # not deferred: the creating thread runs it now
                seen.append(("if(false)", omp_get_thread_num() == me))
            with omp("task final(True)"):                # this task and all its descendants are included
                seen.append(("final", omp_in_final()))
                with omp("task"):
                    seen.append(("child of a final task", omp_in_final()))
            omp("taskwait")
    return seen


print(clauses())
