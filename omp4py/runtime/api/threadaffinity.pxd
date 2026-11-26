from omp4py.runtime.icvs cimport PlacePartition
from omp4py.runtime.lowlevel.numeric cimport pyint

ctypedef pyint omp_proc_bind_t
cdef omp_proc_bind_t omp_proc_bind_false
cdef omp_proc_bind_t omp_proc_bind_true
cdef omp_proc_bind_t omp_proc_bind_master
cdef omp_proc_bind_t omp_proc_bind_close
cdef omp_proc_bind_t omp_proc_bind_spread

cdef list _places(PlacePartition partition)

cpdef omp_proc_bind_t omp_get_proc_bind()

cpdef pyint omp_get_num_places()

cpdef pyint omp_get_place_num_procs(pyint place_num)

cpdef void omp_get_place_proc_ids(pyint place_num, object ids)

cpdef pyint omp_get_place_num()

cpdef pyint omp_get_partition_num_places()

cpdef void omp_get_partition_place_nums(object place_nums)
