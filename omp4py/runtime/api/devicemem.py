"""Device memory routines of the OpenMP API.

Devices are not supported yet. The routines are written here as comments, so that every routine of the OpenMP 4.5 API
is registered and they are ready when devices are implemented. The same list is in `devicemem.pxd`. The pointers of the
C API have no direct equivalent in Python: how to represent them is still to be decided.

Section 3.5 of the standard:

# def omp_target_alloc(size: int, device_num: int) -> Pointer | None:  # 3.5.1: allocate memory in a device
# def omp_target_free(device_ptr: Pointer, device_num: int) -> None:  # 3.5.2: free memory of a device
# def omp_target_is_present(ptr: Pointer, device_num: int) -> bool:  # 3.5.3: is the host memory in the device?
# def omp_target_memcpy(
#     dst: Pointer, src: Pointer, length: int, dst_offset: int, src_offset: int,
#     dst_device_num: int, src_device_num: int,
# ) -> int:  # 3.5.4: copy memory between devices
# def omp_target_memcpy_rect(
#     dst: Pointer, src: Pointer, element_size: int, num_dims: int, volume: Sequence[int], dst_offsets: Sequence[int],
#     src_offsets: Sequence[int], dst_dimensions: Sequence[int], src_dimensions: Sequence[int], dst_device_num: int,
#     src_device_num: int,
# ) -> int:  # 3.5.5: copy a rectangular subvolume
# def omp_target_associate_ptr(
#     host_ptr: Pointer, device_ptr: Pointer, size: int, device_offset: int, device_num: int
# ) -> int:  # 3.5.6: map host memory to device memory
# def omp_target_disassociate_ptr(ptr: Pointer, device_num: int) -> int:  # 3.5.7: remove that mapping
"""
