# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The device numbers the dope code generator needs, taken from the device parameter table of the core package.

``dopeadapter.device_params`` is the one place those numbers are defined: what a tile holds, how many rows a block of
two or more axes may have, how many bytes the device moves at a time, how many programs of a launch share a job. The
table says where each number comes from (the device compiler's source, a board run, or a convention of ours) and the
core package's own tests hold it to what the device layer enforces. Writing a second copy here is how the two drift
apart: a tile grown here but not there reads past a buffer, which the device layer's guard then refuses.

This module is imported only when the active vendor is dope (``codegen_config_utils.get_codegen_config``), so a
FlagGems environment of any other vendor never needs the core package. Without it, the import fails and says so: there
is no default to fall back to, because the numbers are properties of this device.

What stays here is what FlagGems itself decides -- the shape of the code it generates (no block pointers, no 1d tile,
bool as int8, unit axes squeezed) and the warp policy. Those are in ``codegen_config_utils``.
"""

try:
    from dopeadapter import device_params as _dp
except ImportError as error:  # pragma: no cover - the message is the point
    raise ImportError(
        "the dope backend of FlagGems needs the core package (dopeadapter) for its device parameters: "
        "`pip install dopeadapter`, the table is dopeadapter.device_params"
    ) from error

#: The most elements a tile holds. Bounded by the vector buffer (``dp.VB_BYTES``), in which the tile lives as float32
#: and int32 index arrays besides the operands; the device compiler is the judge of what fits.
MAX_TILE_SIZE = _dp.TILE_MAX_ELEMENTS

#: The most rows a tile of two or more axes may have: the device compiler loads and stores a block of rows with a
#: masked tail row by row and takes this many at most.
MAX_BLOCK_ROWS = _dp.MASKED_BLOCK_MAX_ROWS

#: The device moves memory in blocks of this many bytes, and the two cores of a chip must not share one.
BLOCK_BYTES = _dp.DDR_BLOCK_BYTES

#: The device runs this many programs of one launch side by side in one job, one per core.
CORES_PER_JOB = _dp.CORES_PER_JOB

#: The vector buffer of a core, in bytes: the values of one iteration of a loop in a kernel have to fit in it (see the
#: ``fused`` kernels), and the device compiler is the judge of what fits.
VB_BYTES = _dp.VB_BYTES

#: The most programs one axis of a grid may have. The grid parameters reach the kernel as int32 scalars.
MAX_PROGRAMS_PER_AXIS = _dp.GRID_AXIS_MAX

#: How many programs a generated pointwise kernel launches at most: one job (a program per core), each program looping
#: over its share of the tiles. A launch of more programs is split into jobs of two, run one after the other, each
#: with the fixed cost of a job (about 0.44 ms on the board): a pointwise kernel over a prefill chunk of 512 rows
#: was 128 to 256 jobs. The values of an element do not depend on which program computes it.
MAX_GRID_PROGRAMS = CORES_PER_JOB


def codegen_fields() -> dict:
    """The fields of ``CodeGenConfig`` that are device numbers, as keyword arguments.

    The y and z of ``max_grid_size`` are not device numbers: the device has no such limit (every axis is an int32
    scalar), 65535 is what FlagGems carries from CUDA and what its grid balancing is written against, so it stays here
    rather than growing in the table.
    """
    return {
        "max_tile_size": MAX_TILE_SIZE,
        "max_grid_size": (MAX_GRID_PROGRAMS, 65535, 65535),
        "broadcast_source_block_bytes": BLOCK_BYTES,
        "output_block_bytes": BLOCK_BYTES,
        "cores_per_job": CORES_PER_JOB,
        "max_block_rows": MAX_BLOCK_ROWS,
    }
