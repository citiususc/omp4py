"""What every backend of the molecular dynamics shares: the constants and the order of the kernels. Plain Python."""

ND = 3
"""Dimensions of the space."""
BOX = 10.0
"""Side of the box where the particles start."""
MASS = 1.0
DT = 0.01
"""Time step."""


def simulate(state, compute, update):
    """Run the simulation and give the energies of the last state.

    The velocities and accelerations start at zero. Every step moves the particles with the forces of the current
    positions and then computes the forces of the new positions; the kinetic energy of a call to `compute` is the one of
    the velocities that the last `update` left.

    Args:
        state: `n`, `steps` and the arrays `pos`, `vel`, `acc` and `force`.
        compute: `compute(n, nd, pos, vel, mass, force)` fills the forces and returns the potential and kinetic energy.
        update: `update(n, nd, pos, vel, force, acc, mass, dt)` advances positions, velocities and accelerations.

    Returns:
        The potential energy, the kinetic energy and the total energy at the start.
    """
    n = state["n"]
    pos, vel, acc, force = state["pos"], state["vel"], state["acc"], state["force"]
    pot, kin = compute(n, ND, pos, vel, MASS, force)
    start = pot + kin
    for _ in range(state["steps"]):
        update(n, ND, pos, vel, force, acc, MASS, DT)
        pot, kin = compute(n, ND, pos, vel, MASS, force)
    return pot, kin, start
