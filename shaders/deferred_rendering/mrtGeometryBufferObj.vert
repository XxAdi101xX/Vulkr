#version 460

#extension GL_GOOGLE_include_directive : enable

#include "../gpu_types.glsl"

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec3 inNormal;
layout (location = 3) in vec2 inUV;

layout(set = 0, binding = 0) uniform CurrentFrameCameraBuffer {
    mat4 view;
    mat4 proj;
} currentFrameCameraBuffer;

layout(std140, set = 1, binding = 0) readonly buffer CurrentFrameObjInstanceBuffer {
	ObjInstance objInstances[];
} currentFrameObjInstanceBuffer;

layout (location = 0) out vec3 outWorldPos;
layout (location = 1) out vec3 outNormal;
layout (location = 2) out vec2 outUV0;
layout (location = 3) out vec2 outUV1;
layout (location = 4) flat out int outInstanceIndex;

void main() 
{
	const ObjInstance objInstance = currentFrameObjInstanceBuffer.objInstances[gl_BaseInstance];

	const vec4 worldPos = objInstance.transform * vec4(inPos, 1.0);
	outWorldPos = worldPos.xyz / worldPos.w;
	// transformIT is the transpose of the inverse model matrix, so it transforms normals correctly
	outNormal = normalize(mat3(objInstance.transformIT) * inNormal);
	outUV0 = inUV;
	outUV1 = vec2(0.0);
	// gl_BaseInstance is not available in the fragment shader, so it is forwarded here for the material lookup
	outInstanceIndex = gl_BaseInstance;

	gl_Position = currentFrameCameraBuffer.proj * currentFrameCameraBuffer.view * worldPos;
}
