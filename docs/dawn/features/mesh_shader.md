# Native mesh shaders

`dawn-mesh-shader` exposes native task/mesh stages through `DawnShaderSourceNative`,
`DawnMeshPipelineState`, and `DrawMeshTasks` on render pass and bundle encoders.
Metal requires an Apple7 GPU and macOS 13, iOS 16 or tvOS 16 or newer.

`dawn-mesh-shader-indirect` adds `DrawMeshTasksIndirect` to both encoders. The buffer needs
`Indirect` usage and holds three `u32` task group counts, x, y and z, at a multiple of 4 bytes.
Dawn does not check the counts: each must be at most 65,535 and their product at most what
`DrawMeshTasks` accepts for the bound pipeline, which is 2^22, or less on Metal without an object
stage. A count of zero draws nothing. Metal requires an Apple9 GPU for it.

Native modules carry DXIL, SPIR-V, or MSL. The backend selects its own source.
`mslEntryPoint` defaults to `entryPoint`. Metal uses `workgroupSize` as the exact
object or mesh dispatch size. Metal derives object-to-mesh payload allocation
from the compiled `object_data` type.
Each active MSL buffer binding declares its compiler-assigned `metalIndex`;
`WGPU_LIMIT_U32_UNDEFINED` identifies an optimized-out binding. Indices are local
to each shader stage and do not depend on the pipeline layout's packed indices.
A native stage reads the pipeline layout's immediates from offset 0 of `b0, space8` in DXIL,
of the push constant block in SPIR-V and of `[[buffer(30)]]` in MSL, which no binding may use
then. Dawn does not know which of them a stage reads, so it reports none that were never set.
Dynamic buffer offsets apply at dispatch. Native sources are trusted shader code;
they must enforce their own buffer bounds and matching stage interfaces.

Metal accepts at most 256 threads per object or mesh workgroup. Its compiler
validates the payload allocation against the device's payload memory limit.
Direct mesh grids without an object stage obey the GPU family's mesh-grid limit.
Object shaders must also obey that limit when emitting their mesh grids.

Build `dawn_metal_mesh_shader_tests` with `DAWN_BUILD_TESTS=ON` to exercise native
object/mesh dispatch, payloads, dynamic offsets, pipeline switching, and bundles.

