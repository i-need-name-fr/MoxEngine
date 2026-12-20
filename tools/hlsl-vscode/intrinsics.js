// the global functions of HLSL : the completion of DXC does not list them . one line : the signature | what it does . T : a scalar , a vector or a matrix
"use strict";
const TEXT = `
T abs(T x) | the absolute value
T acos(T x) | the arccosine , x in -1 .. 1
bool all(T x) | are all the components not zero
void AllMemoryBarrier() | a barrier of all the memory , without waiting for the group
void AllMemoryBarrierWithGroupSync() | a barrier of all the memory , the whole group waits here
bool and(bool x, bool y) | the logical AND by components ( HLSL 2021 : && is only for scalars )
bool any(T x) | is any component not zero
double asdouble(uint low, uint high) | two uint as the bits of a double
float asfloat(T x) | the same bits as a float
float16_t asfloat16(T x) | the same bits as a float16_t
T asin(T x) | the arcsine , x in -1 .. 1
int asint(T x) | the same bits as an int
int16_t asint16(T x) | the same bits as an int16_t
uint asuint(T x) | the same bits as a uint
void asuint(double value, out uint low, out uint high) | the bits of a double as two uint
uint16_t asuint16(T x) | the same bits as a uint16_t
T atan(T x) | the arctangent
T atan2(T y, T x) | the arctangent of y / x , in -PI .. PI , the signs give the quadrant
T ceil(T x) | the smallest integer that is not less than x
bool CheckAccessFullyMapped(uint status) | was every texel of a sparse read resident
T clamp(T x, T min, T max) | x limited to min .. max
void clip(T x) | the pixel is discarded when any component is less than 0
T cos(T x) | the cosine , in radians
T cosh(T x) | the hyperbolic cosine
uint countbits(uint x) | the number of the bits that are set
float3 cross(float3 a, float3 b) | the cross product
T ddx(T x) | the derivative along the screen x ( pixel shader )
T ddx_coarse(T x) | the derivative along x , one for a quad
T ddx_fine(T x) | the derivative along x , of its own row
T ddy(T x) | the derivative along the screen y ( pixel shader )
T ddy_coarse(T x) | the derivative along y , one for a quad
T ddy_fine(T x) | the derivative along y , of its own column
T degrees(T x) | radians to degrees
float determinant(floatNxN m) | the determinant of a square matrix
void DeviceMemoryBarrier() | a barrier of the buffers and the images
void DeviceMemoryBarrierWithGroupSync() | a barrier of the buffers and the images , the whole group waits here
float distance(floatN a, floatN b) | the distance between two points
T dot(vector a, vector b) | the dot product
uint dot4add_u8packed(uint a, uint b, uint acc) | the dot product of 4 packed uint8 , added to acc
int dot4add_i8packed(uint a, uint b, int acc) | the dot product of 4 packed int8 , added to acc
T exp(T x) | e to the power of x
T exp2(T x) | 2 to the power of x
float f16tof32(uint x) | the low 16 bits as a half -> float
uint f32tof16(float x) | a float -> the bits of a half in the low 16 bits
floatN faceforward(floatN n, floatN i, floatN ng) | n turned against i : -n * sign(dot(i , ng))
uint firstbithigh(T x) | the index of the highest bit that is set , -1 : there is none
uint firstbitlow(uint x) | the index of the lowest bit that is set , -1 : there is none
T floor(T x) | the biggest integer that is not greater than x
double fma(double a, double b, double c) | a * b + c with one rounding
T fmod(T x, T y) | the rest of x / y , with the sign of x
T frac(T x) | x - floor(x)
T frexp(T x, out T exp) | the mantissa and the exponent
T fwidth(T x) | abs(ddx(x)) + abs(ddy(x))
void GroupMemoryBarrier() | a barrier of groupshared
void GroupMemoryBarrierWithGroupSync() | a barrier of groupshared , the whole group waits here
void InterlockedAdd(inout T dest, T value, out T original) | the atomic dest += value , original is the value before
void InterlockedAnd(inout T dest, T value, out T original) | the atomic dest &= value
void InterlockedCompareExchange(inout T dest, T compare, T value, out T original) | if dest == compare then dest = value
void InterlockedCompareStore(inout T dest, T compare, T value) | the same without the old value
void InterlockedExchange(inout T dest, T value, out T original) | the atomic dest = value
void InterlockedMax(inout T dest, T value, out T original) | the atomic max
void InterlockedMin(inout T dest, T value, out T original) | the atomic min
void InterlockedOr(inout T dest, T value, out T original) | the atomic dest |= value
void InterlockedXor(inout T dest, T value, out T original) | the atomic dest ^= value
bool isfinite(T x) | neither an infinity nor a NaN
bool isinf(T x) | is it an infinity
bool isnan(T x) | is it a NaN
T ldexp(T x, T exp) | x * 2 ^ exp
float length(floatN x) | the length of a vector
T lerp(T a, T b, T t) | a + ( b - a ) * t
T log(T x) | the natural logarithm
T log10(T x) | the logarithm to the base 10
T log2(T x) | the logarithm to the base 2
T mad(T a, T b, T c) | a * b + c
T max(T a, T b) | the bigger one
T min(T a, T b) | the smaller one
T modf(T x, out T integer) | the fraction , the integer part goes to the second parameter
T mul(T a, T b) | the product of matrices and vectors : mul(M , v) takes v as a column
uint NonUniformResourceIndex(uint index) | an index of a descriptor that can differ inside of a wave
floatN normalize(floatN x) | x / length(x)
bool or(bool x, bool y) | the logical OR by components ( HLSL 2021 : || is only for scalars )
uint8_t4_packed pack_u8(uint4 x) | 4 low bytes into one uint
int8_t4_packed pack_s8(int4 x) | 4 low bytes into one uint , signed
uint8_t4_packed pack_clamp_u8(int4 x) | clamped to 0 .. 255 , then packed
int8_t4_packed pack_clamp_s8(int4 x) | clamped to -128 .. 127 , then packed
uint4 unpack_u8u32(uint8_t4_packed x) | 4 bytes into a uint4
int4 unpack_s8s32(int8_t4_packed x) | 4 signed bytes into an int4
T pow(T x, T y) | x to the power of y , x has to be positive
void printf(string format, ...) | the debug print ( Debug Printf of the validation layer )
T QuadReadAcrossDiagonal(T x) | the value of the diagonal pixel of the quad
T QuadReadAcrossX(T x) | the value of the neighbour along x of the quad
T QuadReadAcrossY(T x) | the value of the neighbour along y of the quad
T QuadReadLaneAt(T x, uint lane) | the value of the pixel 0 .. 3 of the quad
bool QuadAny(bool x) | is it true in any pixel of the quad
bool QuadAll(bool x) | is it true in every pixel of the quad
T radians(T x) | degrees to radians
T rcp(T x) | the fast 1 / x
floatN reflect(floatN i, floatN n) | i - 2 * n * dot(i , n)
floatN refract(floatN i, floatN n, float eta) | the refracted ray , 0 : the total internal reflection
uint reversebits(uint x) | the order of the bits reversed
T round(T x) | the nearest integer , a half goes to the even one
T rsqrt(T x) | 1 / sqrt(x)
T saturate(T x) | x limited to 0 .. 1
T select(bool condition, T a, T b) | condition ? a : b by components ( HLSL 2021 )
int sign(T x) | -1 , 0 or 1
T sin(T x) | the sine , in radians
void sincos(T x, out T s, out T c) | the sine and the cosine
T sinh(T x) | the hyperbolic sine
T smoothstep(T min, T max, T x) | 0 .. 1 , the Hermite curve between min and max
T sqrt(T x) | the square root
T step(T edge, T x) | x >= edge ? 1 : 0
T tan(T x) | the tangent
T tanh(T x) | the hyperbolic tangent
matrix transpose(matrix m) | the rows become the columns
T trunc(T x) | the integer part , towards 0
bool WaveActiveAllEqual(T x) | is the value the same in every active lane
bool WaveActiveAllTrue(bool x) | is it true in every active lane
bool WaveActiveAnyTrue(bool x) | is it true in any active lane
uint4 WaveActiveBallot(bool x) | the mask of the active lanes where it is true
T WaveActiveBitAnd(T x) | the AND over the active lanes
T WaveActiveBitOr(T x) | the OR over the active lanes
T WaveActiveBitXor(T x) | the XOR over the active lanes
uint WaveActiveCountBits(bool x) | how many active lanes have true
T WaveActiveMax(T x) | the maximum over the active lanes
T WaveActiveMin(T x) | the minimum over the active lanes
T WaveActiveProduct(T x) | the product over the active lanes
T WaveActiveSum(T x) | the sum over the active lanes
uint WaveGetLaneCount() | the number of the lanes of a wave
uint WaveGetLaneIndex() | the index of this lane
bool WaveIsFirstLane() | is it the first active lane
uint4 WaveMatch(T x) | the mask of the lanes with the same value
uint WaveMultiPrefixCountBits(bool x, uint4 mask) | the prefix count inside of the groups of WaveMatch
T WaveMultiPrefixProduct(T x, uint4 mask) | the prefix product inside of the groups of WaveMatch
T WaveMultiPrefixSum(T x, uint4 mask) | the prefix sum inside of the groups of WaveMatch
uint WavePrefixCountBits(bool x) | how many lanes before this one have true
T WavePrefixProduct(T x) | the product of the lanes before this one
T WavePrefixSum(T x) | the sum of the lanes before this one
T WaveReadLaneAt(T x, uint lane) | the value of a lane
T WaveReadLaneFirst(T x) | the value of the first active lane
bool IsHelperLane() | is the pixel only a helper of the derivatives
void TraceRay(RaytracingAccelerationStructure tlas, uint flags, uint mask, uint hitGroupOffset, uint geometryMultiplier, uint missIndex, RayDesc ray, inout Payload payload) | traces a ray through the shader binding table
bool ReportHit(float t, uint hitKind, Attributes attributes) | a hit of an intersection shader
void IgnoreHit() | any hit : the hit is not accepted , the ray goes on
void AcceptHitAndEndSearch() | any hit : the hit is accepted and the search ends
void CallShader(uint index, inout Parameter parameter) | a callable shader
uint3 DispatchRaysIndex() | the pixel of the ray generation
uint3 DispatchRaysDimensions() | the size of the dispatch of the rays
float3 WorldRayOrigin() | the origin of the ray , world space
float3 WorldRayDirection() | the direction of the ray , world space
float3 ObjectRayOrigin() | the origin of the ray in the space of the instance
float3 ObjectRayDirection() | the direction of the ray in the space of the instance
float RayTMin() | the start of the ray
float RayTCurrent() | the distance to the hit ( closest hit ) or the end of the ray
uint RayFlags() | the flags of the ray
uint InstanceIndex() | the index of the instance in the TLAS
uint InstanceID() | the custom index of the instance
uint GeometryIndex() | the index of the geometry in the BLAS
uint PrimitiveIndex() | the index of the triangle
uint HitKind() | HIT_KIND_TRIANGLE_FRONT_FACE , HIT_KIND_TRIANGLE_BACK_FACE or what ReportHit was given
float3x4 ObjectToWorld3x4() | the matrix of the instance
float4x3 ObjectToWorld4x3() | the matrix of the instance , transposed
float3x4 WorldToObject3x4() | the inverse matrix of the instance
float4x3 WorldToObject4x3() | the inverse matrix of the instance , transposed
void SetMeshOutputCounts(uint vertices, uint primitives) | mesh shader : how much it writes , before any write
void DispatchMesh(uint x, uint y, uint z, groupshared Payload payload) | task shader : how many mesh groups to start
`;

const table = new Map();
for (const l of TEXT.split("\n")) {
    const i = l.lastIndexOf(" | ");
    if (i < 0) continue;
    const sig = l.slice(0, i), open = sig.indexOf("("), space = sig.lastIndexOf(" ", open);
    const name = sig.slice(space + 1, open);
    if (!table.has(name)) table.set(name, { name, type: sig.slice(0, space), sigs: [], doc: l.slice(i + 3) });
    table.get(name).sigs.push(sig.slice(space + 1));
}

const TYPES = [];
for (const t of ["float", "int", "uint", "bool", "half", "double", "float16_t", "int16_t", "uint16_t", "uint64_t", "int64_t"]) {
    TYPES.push(t);
    for (let i = 2; i < 5; i++) TYPES.push(t + i);
}
for (const n of ["2x2", "3x3", "3x4", "4x3", "4x4"]) TYPES.push("float" + n);

const KEYWORDS = ["struct", "cbuffer", "const", "static", "inout", "out", "in", "return", "if", "else", "for", "while", "do", "switch", "case", "default", "break", "continue", "discard", "true", "false", "void",
    "groupshared", "globallycoherent", "nointerpolation", "noperspective", "precise", "namespace", "using", "typedef", "template", "typename", "enum", "sizeof", "row_major", "column_major", "payload", "indices", "vertices", "primitives", "this"];

const SEMANTICS = ["SV_Position", "SV_Target0", "SV_Depth", "SV_VertexID", "SV_InstanceID", "SV_PrimitiveID", "SV_IsFrontFace", "SV_SampleIndex", "SV_Coverage", "SV_Barycentrics", "SV_ClipDistance0", "SV_CullDistance0",
    "SV_DispatchThreadID", "SV_GroupID", "SV_GroupThreadID", "SV_GroupIndex", "SV_RenderTargetArrayIndex", "SV_ViewportArrayIndex", "SV_ViewID", "SV_StartVertexLocation", "SV_StartInstanceLocation", "SV_CullPrimitive", "SV_ShadingRate",
    "SV_IntersectionAttributes", "SV_RayPayload"];

const STAGES = ["raygeneration", "closesthit", "anyhit", "miss", "intersection", "callable", "compute", "vertex", "pixel", "mesh", "amplification", "geometry", "hull", "domain"];

const VK = ["binding(0 , 0)", "image_format(\"rgba16f\")", "push_constant", "location(0)", "constant_id(0)", "combinedImageSampler", "counter_binding(0)", "input_attachment_index(0)", "builtin(\"PointSize\")", "index(1)", "offset(0)",
    "shader_record_ext", "early_and_late_tests", "ext_instruction(0)", "ext_capability(0)", "ext_extension(\"\")", "ext_reference", "ext_literal", "ext_builtin_input(0)"];

// the parameters of "name(a, b<c , d>)"
function params(sig) {
    const a = sig.indexOf("("), r = [];
    let d = 0, from = a + 1;
    for (let i = a + 1; i < sig.length; i++) {
        const c = sig[i];
        if (c === "<" || c === "(") d++;
        else if (c === ">") d--;
        else if ((c === ")" && d === 0) || (c === "," && d === 0)) {
            if (sig.slice(from, i).trim()) r.push([from + (sig[from] === " " ? 1 : 0), i]);
            from = i + 1;
            if (c === ")") break;
        } else if (c === ")") d--;
    }
    return r;
}

module.exports = { table, TYPES, KEYWORDS, SEMANTICS, STAGES, VK, params };
