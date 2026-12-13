#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require

#include "../gpu_types.glsl"

layout (location = 0) in vec3 inWorldPos;
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUV0;
layout (location = 3) in vec2 inUV1;
layout (location = 4) flat in int inInstanceIndex;

layout (location = 0) out vec4 outPosition;
layout (location = 1) out vec4 outNormal;
layout (location = 2) out vec4 outUV0;
layout (location = 3) out vec4 outUV1;
layout (location = 4) out vec4 outColor0;
layout (location = 5) out vec4 outMaterialIndex;

layout(std140, set = 1, binding = 0) readonly buffer CurrentFrameObjInstanceBuffer {
	ObjInstance objInstances[];
} currentFrameObjInstanceBuffer;

// One entry per triangle, resolved through the instance's buffer device address the same way the forward and
// ray tracing OBJ shaders do. A std430 int array has the same layout as the host-side std::vector<int32_t>.
layout(buffer_reference, std430) buffer MaterialIndices {
	int materialIndices[];
};

layout (push_constant) uniform PushConstants {
	int materialOffset;
} pushConstants;

void main() 
{
	const ObjInstance objInstance = currentFrameObjInstanceBuffer.objInstances[inInstanceIndex];
	const int localMaterialIndex = MaterialIndices(objInstance.materialIndices).materialIndices[gl_PrimitiveID];

	// Same G-buffer packing as mrtGeometryBuffer.frag: unused channels carry the screen-space UV derivatives
	// so the deferred pass can use textureGrad and select the same mip levels as the forward path.
	outPosition = vec4(inWorldPos, dFdx(inUV0).x);
	outNormal = vec4(inNormal, dFdx(inUV0).y);
	outUV0 = vec4(inUV0, dFdy(inUV0));
	outUV1 = vec4(inUV1, dFdx(inUV1));
	outColor0 = vec4(1.0); // The forward and ray tracing OBJ paths ignore per-vertex colour
	// .g records gl_FrontFacing so the lighting pass can flip normals for double-sided materials;
	// .ba carry the screen-space derivatives of UV1
	outMaterialIndex = vec4(float(pushConstants.materialOffset + localMaterialIndex), gl_FrontFacing ? 1.0f : 0.0f, dFdy(inUV1));
}
