"""Device routines of the OpenMP API.

Devices are not supported yet. The routines are written here as comments, so that every routine of the OpenMP 4.5 API
is registered and they are ready when devices are implemented. The same list is in `deviceinf.pxd`.

Section 3.2 of the standard:

# def omp_set_default_device(device_num: pyint) -> None:  # 3.2.29: set the default-device-var ICV
# def omp_get_default_device() -> pyint:  # 3.2.30: get the default-device-var ICV
# def omp_get_num_devices() -> pyint:  # 3.2.31: number of target devices
# def omp_is_initial_device() -> bool:  # 3.2.34: true if the task runs in the host device
# def omp_get_initial_device() -> pyint:  # 3.2.35: device number of the host device
"""
