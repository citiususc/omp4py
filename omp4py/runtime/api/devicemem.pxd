# Device memory routines: not supported yet. They are registered here, commented, with the ones of `devicemem.py`.
#
# cpdef Pointer omp_target_alloc(size_t size, int device_num)  # 3.5.1
#
# cpdef void omp_target_free(Pointer device_ptr, int device_num)  # 3.5.2
#
# cpdef bint omp_target_is_present(Pointer ptr, int device_num)  # 3.5.3
#
# cpdef int omp_target_memcpy(Pointer dst, Pointer src, size_t length, size_t dst_offset, size_t src_offset,
#                             int dst_device_num, int src_device_num)  # 3.5.4
#
# cpdef int omp_target_memcpy_rect(Pointer dst, Pointer src, size_t element_size, int num_dims, object volume,
#                                  object dst_offsets, object src_offsets, object dst_dimensions, object src_dimensions,
#                                  int dst_device_num, int src_device_num)  # 3.5.5
#
# cpdef int omp_target_associate_ptr(Pointer host_ptr, Pointer device_ptr, size_t size, size_t device_offset,
#                                    int device_num)  # 3.5.6
#
# cpdef int omp_target_disassociate_ptr(Pointer ptr, int device_num)  # 3.5.7
